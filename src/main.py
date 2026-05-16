"""
main.py
=======
Novagen v0.6 — Production-grade AI Drug Repurposing Pipeline

Changes from v0.5
-----------------
  - Python t-test DEG fallback REPLACED with NB-GLM (statistically valid)
  - Gene ID mapping step added (ENSG → symbol) before DEG
  - Drug ranking uses weighted connectivity score + permutation p-values
  - Removed unsafe Python fallback from R-failure path — now raises clearly
  - LLM payload builder fixed to use new column names (wcs, n_overlap, etc.)
  - Config file support (--config novagen.yaml)
  - Structured JSON logging (--log-json)
  - Deterministic runs via fixed seeds

Pipeline
--------
  0. Data Ingestion       (--geo / --tcga / --counts+--metadata)
  1. Load data
  1b. Gene ID Mapping     (ENSG → symbols, auto-detected)
  2a. Dataset Diagnostics
  2b. DEG Method Selection
  2c. DEG Analysis        (NB-GLM Python | DESeq2 | edgeR | limma_trend)
  3. Gene Signature Extraction
  4. Drug Ranking         (weighted connectivity score + p-values)
  5. LLM Interpretation   (optional)

Usage
-----
    python novagen.py                              # uses existing data/
    python novagen.py --geo GSE12345
    python novagen.py --tcga BRCA
    python novagen.py --counts c.csv --metadata m.csv
    python novagen.py --auto-deg --llm --provider gemini
    python novagen.py --deg-method deseq2 --no-permutations
    python novagen.py --config novagen.yaml
    python novagen.py --help
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

# ── Robust path bootstrap ────────────────────────────────────────────────────
_SRC_DIR  = Path(__file__).resolve().parent
_ROOT_DIR = _SRC_DIR.parent

if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from data_loader             import load_expression_matrix, load_metadata
from data_loader             import load_drug_signatures as _load_drug_sigs_legacy
from differential_expression import (
    run_differential_expression,
    DEGMethodError,
    InsufficientSamplesError,
)
from signature_extraction    import extract_signature, GeneSignature
from drug_ranking            import rank_drugs
from drug_database           import load_all_databases, UNIFIED_COLS
from dataset_diagnostics     import run_diagnostics, DatasetDiagnostics
from deg_method_selector     import select_method, MethodSelection
from gene_id_mapper          import map_to_symbols, detect_id_type, load_ensembl_map

logger = logging.getLogger("novagen")


# ══════════════════════════════════════════════════════════════════════════════
# Logging setup
# ══════════════════════════════════════════════════════════════════════════════

def _configure_logging(verbose: bool, log_json: bool, log_file: str | None) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    if log_json:
        try:
            import pythonjsonlogger.jsonlogger as jl
            fmt = jl.JsonFormatter("%(asctime)s %(name)s %(levelname)s %(message)s")
            for h in handlers:
                h.setFormatter(fmt)
        except ImportError:
            pass   # fall back to plain text if python-json-logger not installed

    logging.basicConfig(level=level, handlers=handlers, force=True)


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="novagen",
        description="Novagen v0.6: Production-grade AI drug repurposing pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Config file ───────────────────────────────────────────────────────────
    parser.add_argument(
        "--config", metavar="YAML", default=None,
        help="YAML config file; CLI arguments override config values",
    )

    # ── Data ingestion ────────────────────────────────────────────────────────
    ing = parser.add_argument_group(
        "Data Ingestion",
        "Choose ONE source. Omit to use existing data/ files.",
    )
    src = ing.add_mutually_exclusive_group()
    src.add_argument("--geo",  metavar="GSE_ID",      default=None)
    src.add_argument("--tcga", metavar="CANCER_TYPE", default=None)
    ing.add_argument("--counts",   metavar="FILE", default=None,
                     help="User count matrix CSV (requires --metadata)")
    ing.add_argument("--metadata", metavar="FILE", default=None,
                     help="User metadata CSV  (requires --counts)")
    ing.add_argument("--force-ingest", action="store_true", default=False,
                     help="Re-download even if output files already exist")

    # ── Paths ─────────────────────────────────────────────────────────────────
    parser.add_argument("--data-dir",  default=str(_ROOT_DIR / "data"),
                        help="Working directory for data files")
    parser.add_argument("--output",    default=None,
                        help="Path to save ranked drug list CSV")
    parser.add_argument("--deg-output", default=None,
                        help="Path to save R DEG results CSV")
    parser.add_argument("--top-n",  type=int,   default=100)
    parser.add_argument("--fdr",    type=float, default=0.05)
    parser.add_argument("--log2fc-cutoff", type=float, default=0.5,
                        help="Minimum |log2FC| for gene signature (0 = no filter). "
                             "Default 0.5 is a sensible minimum for biological relevance.")

    # ── Gene ID mapping ───────────────────────────────────────────────────────
    parser.add_argument("--ensembl-map", default=None, metavar="TSV",
                        help="Optional ENSG→symbol map TSV (bundled map used if omitted)")
    parser.add_argument("--no-id-mapping", action="store_true", default=False,
                        help="Skip gene ID mapping step")
    parser.add_argument("--biomart-fallback", action="store_true", default=False,
                        help="Query Ensembl BioMart if bundled map coverage < 30%%")

    # ── Diagnostics ───────────────────────────────────────────────────────────
    parser.add_argument("--diagnose-only", action="store_true", default=False)
    parser.add_argument("--no-diagnostics", action="store_true", default=False)

    # ── DEG method ────────────────────────────────────────────────────────────
    deg_g = parser.add_mutually_exclusive_group()
    deg_g.add_argument("--auto-deg", action="store_true", default=False,
                       help="Auto-select DEG method from diagnostics")
    deg_g.add_argument(
        "--deg-method",
        choices=["nb_glm", "deseq2", "edger", "limma_trend"],
        default="nb_glm",
        help=(
            "nb_glm   = Python NB-GLM with TMM normalisation (safe fallback, no R). "
            "deseq2   = DESeq2 via R (gold standard). "
            "edger    = edgeR quasi-likelihood via R. "
            "limma_trend = limma-trend via R (for log-normalised data). "
            "NOTE: the old 'python' t-test option has been removed — it was "
            "scientifically invalid for count data."
        ),
    )
    parser.add_argument("--no-lfc-shrink", dest="lfc_shrink",
                        action="store_false", default=True)
    parser.add_argument("--min-count", type=int, default=10)
    parser.add_argument("--check-r", action="store_true", default=False)

    # ── Drug ranking ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--n-permutations", type=int, default=1000,
        help="Permutations for drug score p-values (0 = skip, faster)",
    )
    parser.add_argument(
        "--min-overlap", type=int, default=3,
        help="Minimum gene overlap to report a drug score",
    )
    parser.add_argument(
        "--drug-db", default=None, metavar="CSV",
        help="Path to a single drug signatures CSV (overrides multi-source loading)",
    )
    parser.add_argument(
        "--drug-db-dir", default=None, metavar="DIR",
        help="Directory containing drug database files (lincs*.csv, drugbank*.csv, etc.) "
             "Default: data/drug_databases/",
    )
    parser.add_argument(
        "--no-drug-apis", dest="use_drug_apis", action="store_false", default=True,
        help="Disable live DGIdb/ChEMBL API queries (use local files only)",
    )

    # ── LLM ───────────────────────────────────────────────────────────────────
    llm_g = parser.add_mutually_exclusive_group()
    llm_g.add_argument("--llm", dest="llm", action="store_true", default=False)
    llm_g.add_argument("--no-llm", dest="llm", action="store_false")
    parser.add_argument("--provider", choices=["gemini", "anthropic", "openai"],
                        default=None)
    parser.add_argument("--llm-retries", type=int, default=3)
    parser.add_argument("--summary-output", default=None)

    # ── Logging & reproducibility ─────────────────────────────────────────────
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--log-json", action="store_true", default=False,
                        help="Emit structured JSON log lines to stderr")
    parser.add_argument("--log-file", default=None, metavar="PATH",
                        help="Append log output to file")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")

    args = parser.parse_args()

    # ── Load YAML config (CLI overrides) ──────────────────────────────────────
    if args.config:
        args = _merge_yaml_config(args)

    # ── Co-required validation ─────────────────────────────────────────────────
    if bool(args.counts) != bool(args.metadata):
        parser.error("--counts and --metadata must both be provided together.")

    return args


def _merge_yaml_config(args: argparse.Namespace) -> argparse.Namespace:
    """Merge YAML config file into args (CLI values take precedence)."""
    try:
        import yaml
    except ImportError:
        logger.warning("PyYAML not installed; --config ignored. pip install pyyaml")
        return args

    path = Path(args.config)
    if not path.exists():
        logger.error("Config file not found: %s", path)
        return args

    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    # Only apply config values that were not explicitly set on the CLI
    # This is a best-effort merge for string/int/float/bool scalars
    defaults = vars(argparse.Namespace(**{k: None for k in vars(args)}))
    for key, value in cfg.items():
        key_under = key.replace("-", "_")
        if key_under in vars(args):
            current = getattr(args, key_under)
            if current is None or current == defaults.get(key_under):
                setattr(args, key_under, value)

    return args


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(args: argparse.Namespace) -> tuple[pd.DataFrame | None, object | None]:
    _configure_logging(args.verbose, args.log_json, args.log_file)

    data_dir = Path(args.data_dir)

    if args.check_r:
        _check_r_and_exit(args.deg_method if not args.auto_deg else "deseq2")

    _banner()
    t0 = time.perf_counter()
    logger.info("Novagen v0.6 pipeline started | data_dir=%s", data_dir)

    # ════════════════════════════════════════════════════════════════════════
    # STEP 0 — Data Ingestion
    # ════════════════════════════════════════════════════════════════════════
    ingest_result = _run_ingestion_step(args, data_dir)
    if ingest_result is not None and not ingest_result.success:
        _fatal("Data ingestion failed.")

    # ════════════════════════════════════════════════════════════════════════
    # STEP 1 — Load data
    # ════════════════════════════════════════════════════════════════════════
    _section("STEP 1  ·  Loading data")
    expression  = load_expression_matrix(data_dir / "expression_matrix.csv")
    metadata    = load_metadata(data_dir / "metadata.csv")
    # NOTE: drug signatures are loaded AFTER signature extraction (Step 3)
    # so we can pass the disease gene universe to restrict API queries.

    # ════════════════════════════════════════════════════════════════════════
    # STEP 1b — Gene ID Mapping
    # ════════════════════════════════════════════════════════════════════════
    if not args.no_id_mapping:
        _section("STEP 1b  ·  Gene ID Mapping")
        ensembl_map = None
        if args.ensembl_map:
            from gene_id_mapper import load_ensembl_map
            ensembl_map = load_ensembl_map(args.ensembl_map)

        id_type = detect_id_type(expression.index)
        if id_type != "symbol":
            report_path = data_dir / "mapping_report.tsv" if args.verbose else None
            expression = map_to_symbols(
                expression,
                cache_dir       = data_dir / "cache",
                use_biomart_r   = args.biomart_fallback,
                use_mygene_api  = True,
                use_ensembl_api = True,
                extra_map_path  = args.ensembl_map if args.ensembl_map else None,
                report_path     = report_path,
            )
        else:
            print(f"  [id_map] IDs already in symbol format — standardising")

    # ════════════════════════════════════════════════════════════════════════
    # STEP 2a — Dataset Diagnostics
    # ════════════════════════════════════════════════════════════════════════
    diagnostics:  DatasetDiagnostics | None = None
    selection:    MethodSelection    | None = None
    final_method: str = args.deg_method

    if not args.no_diagnostics:
        _section("STEP 2a  ·  Dataset Diagnostics")
        diagnostics = run_diagnostics(expression, metadata)
        diagnostics.print_report()

        # ── STEP 2b — DEG Method Selection ───────────────────────────────────
        _section("STEP 2b  ·  DEG Method Selection")
        if args.auto_deg:
            selection    = select_method(diagnostics)
            selection.print_report()
            final_method = selection.selected_method
            # Map "python" recommendation to "nb_glm" (same thing, renamed)
            if final_method == "python":
                final_method = "nb_glm"
            if final_method != "nb_glm":
                final_method = _verify_r_or_fallback(
                    final_method, selection.fallback_method
                )
                if final_method == "python":
                    final_method = "nb_glm"
        else:
            auto_sel  = select_method(diagnostics)
            auto_name = auto_sel.selected_method
            print(f"  [method] User specified : --deg-method {args.deg_method}")
            print(f"  [method] Auto-suggested : {auto_name}")
            if args.deg_method not in (auto_name, "nb_glm"):
                print(
                    "  [method] ⚠  Methods differ — use --auto-deg to apply recommendation."
                )
            selection    = auto_sel
            final_method = args.deg_method
    else:
        print(f"  [method] Diagnostics skipped. Method: {final_method}")

    # ════════════════════════════════════════════════════════════════════════
    # STEP 2c — DEG Analysis
    # ════════════════════════════════════════════════════════════════════════
    _section("STEP 2c  ·  Differential Expression Analysis")
    try:
        deg_table = _run_deg_step(final_method, args, data_dir, expression, metadata)
    except DEGMethodError as exc:
        _fatal(str(exc))
    except InsufficientSamplesError as exc:
        _fatal(str(exc))

    # ════════════════════════════════════════════════════════════════════════
    # STEP 3 — Gene Signature
    # ════════════════════════════════════════════════════════════════════════
    _section("STEP 3  ·  Extracting Disease Gene Signature")
    fdr_threshold = args.fdr if args.fdr < 1.0 else None
    signature = extract_signature(
        deg_table,
        top_n            = args.top_n,
        fdr_threshold    = fdr_threshold,
        log2fc_threshold = args.log2fc_cutoff,
    )

    # Warn if signature has zero genes (likely ID mismatch)
    if len(signature.all_genes) == 0:
        logger.error(
            "Gene signature is empty after filtering. "
            "Check FDR threshold and log2FC cutoff. "
            "If using R DEG, verify output was loaded correctly."
        )

    if args.diagnose_only:
        print("\n  [diagnose-only] Exiting after diagnostics + method selection.")
        return None, None

    # ════════════════════════════════════════════════════════════════════════
    # STEP 3b — Load Drug Database (with gene_universe from signature)
    # ════════════════════════════════════════════════════════════════════════
    # Drug loading is deferred until here so we can pass the disease
    # gene signature as gene_universe — this lets the DGIdb / ChEMBL APIs
    # query only the relevant genes (faster and more targeted).
    _section("STEP 3b  ·  Loading drug database")
    gene_universe = list(signature.all_genes) if signature.all_genes else None
    drug_signatures = _load_drug_signatures(args, data_dir,
                                            gene_universe=gene_universe)

    # ════════════════════════════════════════════════════════════════════════
    # STEP 4 — Drug Ranking
    # ════════════════════════════════════════════════════════════════════════
    _section("STEP 4  ·  Drug Ranking  (Weighted Connectivity Score)")
    # Sync gene IDs between drug DB and expression matrix
    # (both should be HGNC symbols at this point)
    ranked_drugs = rank_drugs(
        drug_signatures = drug_signatures,
        signature       = signature,
        deg_table       = deg_table,
        n_permutations  = args.n_permutations,
        min_overlap     = args.min_overlap,
    )

    if ranked_drugs.empty:
        logger.warning(
            "Drug ranking produced no results. "
            "This usually means the drug database gene IDs do not match "
            "the expression matrix IDs. "
            "Run with --no-id-mapping if IDs already match, or verify "
            "that gene_id_mapper ran correctly."
        )

    elapsed = time.perf_counter() - t0
    print(f"\n✓  Pipeline completed in {elapsed:.2f}s\n")

    _print_results(ranked_drugs, signature)
    logger.info("Pipeline complete | elapsed=%.2fs", elapsed)

    # ---- derive cancer type for output header and LLM prompt -----------
    if getattr(args, 'tcga', None):
        _cancer_type = f"{args.tcga.upper()} (TCGA)"
    elif getattr(args, 'geo', None):
        _cancer_type = f"GEO dataset {args.geo}"
    else:
        _cancer_type = "user-uploaded dataset (cancer type unknown)"

    if args.output and not ranked_drugs.empty:
        # Annotate per-source columns and write CSV with quality header.
        # Falls back to plain CSV if result_formatter is unavailable.
        try:
            from result_formatter import annotate_sources, write_ranked_csv
            ranked_drugs = annotate_sources(ranked_drugs, drug_signatures)
            write_ranked_csv(
                ranked_drugs = ranked_drugs,
                out_path     = args.output,
                diagnostics  = diagnostics,
                deg_table    = deg_table,
                cancer_type  = _cancer_type,
                deg_method   = final_method,
            )
        except Exception as _fmt_exc:
            logger.debug("result_formatter failed (%s): %s",
                         type(_fmt_exc).__name__, _fmt_exc)
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            ranked_drugs.to_csv(out_path, index=False)
            print(f"\n[output] Ranked drugs saved \u2192 {out_path}")

    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═
    # STEP 5 — LLM Interpretation
    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═    # ═

    interpretation = None
    if args.llm and not ranked_drugs.empty:
        interpretation = _run_llm_step(
            signature=signature, ranked_drugs=ranked_drugs,
            provider=args.provider, max_retries=args.llm_retries,
            summary_output=args.summary_output,
            diagnostics=diagnostics, selection=selection,
            cancer_type=_cancer_type,
        )
    elif args.llm and ranked_drugs.empty:
        print("  [llm] Skipped — no drugs were ranked.")
    else:
        _llm_hint()

    return ranked_drugs, interpretation


# ══════════════════════════════════════════════════════════════════════════════
# Step dispatchers
# ══════════════════════════════════════════════════════════════════════════════

def _run_ingestion_step(args: argparse.Namespace, data_dir: Path):
    has_geo  = bool(args.geo)
    has_tcga = bool(args.tcga)
    has_user = bool(args.counts)
    if not (has_geo or has_tcga or has_user):
        print(f"  [ingest] No source specified — using existing files in {data_dir}")
        return None
    _section("STEP 0  ·  Data Ingestion")
    try:
        from data_ingestion import ingest
    except ImportError as exc:
        _fatal(f"Could not import data_ingestion: {exc}")
    if has_geo:
        return ingest("geo",  data_dir, geo_id=args.geo,           force=args.force_ingest)
    if has_tcga:
        return ingest("tcga", data_dir, tcga_project=args.tcga,    force=args.force_ingest)
    return     ingest("user", data_dir, counts_path=args.counts,
                      metadata_path=args.metadata,                 force=args.force_ingest)


def _run_deg_step(
    final_method: str,
    args:         argparse.Namespace,
    data_dir:     Path,
    expression:   pd.DataFrame,
    metadata:     pd.DataFrame,
) -> pd.DataFrame:
    print(f"  [DEG] Method: {final_method.upper()}")

    # ── Python NB-GLM (safe fallback, no R required) ──────────────────────────
    if final_method == "nb_glm":
        return run_differential_expression(
            expression = expression,
            metadata   = metadata,
            method     = "nb_glm",
            min_count  = args.min_count,
            fdr_alpha  = args.fdr,
        )

    # ── R-based methods ───────────────────────────────────────────────────────
    try:
        from r_deg_bridge import (
            run_r_deg, RNotFoundError, RPackageMissingError, RScriptError,
        )
    except ImportError as exc:
        raise DEGMethodError(
            f"r_deg_bridge.py not found — cannot run R method '{final_method}'. "
            f"Import error: {exc}"
        ) from exc

    use_temp = args.deg_output is None
    if use_temp:
        tmp     = tempfile.NamedTemporaryFile(
            suffix="_deg_results.csv", delete=False, dir=data_dir
        )
        deg_out = Path(tmp.name)
        tmp.close()
    else:
        deg_out = Path(args.deg_output)
        deg_out.parent.mkdir(parents=True, exist_ok=True)

    # ── Write mapped expression matrix to a temp CSV for R ───────────────────
    # The original expression_matrix.csv on disk may still contain ENSG IDs.
    # Gene ID mapping (Step 1b) only updates the in-memory `expression`
    # DataFrame. If we pass the disk path to run_r_deg, R reads ENSG IDs
    # and the resulting deg_table["gene"] contains ENSG IDs, which then
    # propagate into the signature and break drug–gene overlap.
    # Fix: write the already-mapped expression to a temp file and pass that.
    counts_for_r   = data_dir / "expression_matrix.csv"   # default (original)
    tmp_counts_path: Path | None = None

    first_gene = str(expression.index[0]) if len(expression) > 0 else ""
    original_is_ensg = first_gene.upper().startswith("ENSG")
    # If the in-memory index no longer looks like ENSG (mapping ran), use it
    if not original_is_ensg:
        try:
            tmp_counts = tempfile.NamedTemporaryFile(
                suffix="_mapped_counts.csv", delete=False, dir=data_dir
            )
            tmp_counts_path = Path(tmp_counts.name)
            tmp_counts.close()
            expression.to_csv(tmp_counts_path)
            counts_for_r = tmp_counts_path
            print(f"  [DEG] Using mapped expression matrix for R "
                  f"({len(expression):,} genes × {len(expression.columns)} samples)")
        except Exception as exc:
            # Non-fatal: fall back to disk file with a warning
            print(f"  [DEG] ⚠  Could not write temp mapped counts: {exc}")
            print(f"  [DEG]    R will use original disk file — gene IDs may be ENSG")
            tmp_counts_path = None
            counts_for_r    = data_dir / "expression_matrix.csv"

    try:
        result = run_r_deg(
            counts_path   = counts_for_r,
            metadata_path = data_dir / "metadata.csv",
            output_path   = deg_out,
            method        = final_method,
            ref           = "normal",
            contrast      = "tumor",
            fdr           = args.fdr,
            min_count     = args.min_count,
            lfc_shrink    = args.lfc_shrink,
        )
        if args.deg_output:
            print(f"  [DEG] Results saved → {deg_out}")
        return result

    except RNotFoundError as exc:
        raise DEGMethodError(
            f"R not found on PATH. Cannot run '{final_method}'. "
            f"Install R (https://cran.r-project.org/) or use --deg-method nb_glm. "
            f"Details: {exc}"
        ) from exc

    except RPackageMissingError as exc:
        raise DEGMethodError(
            f"Required R packages missing for '{final_method}'. "
            f"Run: Rscript r/install_r_packages.R. Details: {exc}"
        ) from exc

    except RScriptError as exc:
        raise DEGMethodError(
            f"R script failed during '{final_method}'. "
            f"Check R output above. Details: {exc}"
        ) from exc

    finally:
        if use_temp and deg_out.exists():
            deg_out.unlink()
        if tmp_counts_path and tmp_counts_path.exists():
            tmp_counts_path.unlink()


def _verify_r_or_fallback(method: str, fallback: str) -> str:
    try:
        from r_deg_bridge import check_r_environment
        s = check_r_environment(method)
        if s["rscript_found"] and s["packages_ok"]:
            return method
        logger.warning(
            "R unavailable for method=%s (%s). Falling back to %s.",
            method, s.get("error", ""), fallback,
        )
        print(f"  [method] ⚠  R unavailable → falling back to {fallback}")
        return fallback
    except ImportError:
        return fallback


# ══════════════════════════════════════════════════════════════════════════════
# LLM step
# ══════════════════════════════════════════════════════════════════════════════

def _run_llm_step(
    signature, ranked_drugs, provider, max_retries, summary_output,
    diagnostics=None, selection=None, cancer_type="the uploaded cancer type",
):
    _section("STEP 5  \u00b7  LLM Interpretation Layer")
    try:
        from llm_interpreter import generate_moa_summary
    except ImportError as exc:
        print(f"  [llm] Import failed: {exc}")
        return None
    try:
        result = generate_moa_summary(
            signature    = signature,
            ranked_drugs = ranked_drugs,
            top_n_drugs  = 5,
            provider     = provider,
            max_retries  = max_retries,
            retry_delay  = 5.0,
            cancer_type  = cancer_type,
        )
        result.pretty_print()
        if summary_output:
            out_path = Path(summary_output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = result.to_dict()
            if diagnostics:
                payload["dataset_diagnostics"] = diagnostics.to_dict()
            if selection:
                payload["deg_method_selection"] = selection.to_dict()
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
            print(f"[llm] Summary saved \u2192 {out_path}")
        return result
    except Exception as exc:
        logger.error("LLM step failed: %s: %s", type(exc).__name__, exc)
        print(f"\n  \u26a0  LLM skipped \u2014 {type(exc).__name__}: {exc}\n")
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _check_r_and_exit(method: str) -> None:
    print("\n" + "─" * 60)
    print("  R Environment Check")
    print("─" * 60)
    try:
        from r_deg_bridge import check_r_environment
        s = check_r_environment(method)
        ok = lambda m: print(f"  ✓  {m}")
        fl = lambda m: print(f"  ✗  {m}")
        (ok if s["rscript_found"]  else fl)("Rscript on PATH")
        if s["r_version"]:
            print(f"     {s['r_version']}")
        (ok if s["r_script_exists"] else fl)("run_deg.R found")
        (ok if s["packages_ok"]     else fl)(f"R packages for {method}")
        if not s["packages_ok"]:
            print("  Fix: Rscript r/install_r_packages.R")
    except ImportError:
        print("  r_deg_bridge.py not found")
    sys.exit(0)



# ══════════════════════════════════════════════════════════════════════════════
# Drug signature loading helper
# ══════════════════════════════════════════════════════════════════════════════

def _load_drug_signatures(
    args:          argparse.Namespace,
    data_dir:      Path,
    gene_universe: list[str] | None = None,
) -> pd.DataFrame:
    """
    Load drug signatures using the multi-source drug_database module.

    Priority:
    1. --drug-db single CSV  (explicit user override)
    2. Multi-source loading  (local files + live APIs)
    3. data/drug_signatures.csv  (legacy single-file fallback)
    4. Curated built-in database (always available, no files needed)

    Parameters
    ----------
    args          : CLI arguments namespace
    data_dir      : project data directory
    gene_universe : disease signature gene list; passed to load_all_databases
                    so API queries are restricted to relevant genes only.
    """
    from drug_database import load_all_databases, _enforce_schema, UNIFIED_COLS
    import numpy as np

    # Override: explicit single CSV
    if args.drug_db:
        p = Path(args.drug_db)
        if not p.exists():
            _fatal(f"Drug DB file not found: {p}")
        print(f"  [drug_db] Single-file override: {p.name}")
        df = pd.read_csv(p)
        df.columns = df.columns.str.lower().str.strip()
        if "source" not in df.columns:
            df["source"] = "user"
        if "confidence" not in df.columns:
            df["confidence"] = "medium"
        if "mechanism" not in df.columns:
            df["mechanism"] = ""
        if "z_score" not in df.columns:
            df["z_score"] = np.nan
        return _enforce_schema(df)

    # Multi-source loading — passes gene_universe for targeted API queries
    try:
        db = load_all_databases(
            data_dir      = data_dir,
            gene_universe = gene_universe,
            use_apis      = getattr(args, "use_drug_apis", True),
        )
        if not db.empty:
            return db
    except Exception as exc:
        logger.warning("[drug_db] Multi-source loading failed: %s", exc)

    # If we reach here, load_all_databases failed completely (should never happen
    # because it always includes the curated fallback). Raise clearly rather than
    # silently returning the legacy GENE_0001-format file, which would produce
    # zero drug-gene overlaps with any real HGNC-symbol dataset.
    raise RuntimeError(
        "[drug_db] Drug database loading failed completely. "
        "Check for import errors in drug_database.py."
    )


def _banner() -> None:
    print("\n" + "═" * 64)
    print("  NOVAGEN  v0.6  ·  AI-powered Drug Repurposing Pipeline")
    print("  NB-GLM DEG  ·  Weighted Connectivity Scoring  ·  LLM MoA")
    print("═" * 64 + "\n")


def _section(title: str) -> None:
    print(f"\n{'─' * 64}")
    print(f"  {title}")
    print(f"{'─' * 64}")


def _print_results(ranked: pd.DataFrame, signature: GeneSignature) -> None:
    print("\n" + "═" * 64)
    print("  TOP CANDIDATE DRUGS FOR DISEASE REVERSAL")
    print("═" * 64)
    print(f"\n  Disease signature: {signature.summary()}\n")

    if ranked.empty:
        print("  ⚠  No drugs passed the minimum overlap threshold.")
        print("  Check that gene IDs in the drug database match the expression matrix.")
        return

    cols = ["rank", "drug_name", "wcs", "p_value", "p_adj", "n_overlap"]
    avail = [c for c in cols if c in ranked.columns]
    display = ranked[avail].copy()
    for col in ("wcs", "p_value", "p_adj"):
        if col in display.columns:
            display[col] = display[col].map("{:.4f}".format)
    print(display.head(10).to_string(index=False))

    top = ranked.iloc[0]
    print("\n" + "═" * 64)
    print(f"  🏆  TOP DRUG   :  {top['drug_name']}")
    if "wcs" in top:
        print(f"      WCS score  :  {top['wcs']:.4f}  "
              f"(weighted connectivity, range [-1, +1])")
    if "p_adj" in top:
        print(f"      FDR adj p  :  {top['p_adj']:.4f}")
    if "n_overlap" in top:
        print(f"      Gene hits  :  {int(top['n_overlap'])} overlapping genes")
    print("═" * 64 + "\n")


def _llm_hint() -> None:
    print("  💡  Run with --llm to generate an AI Mechanism-of-Action Summary.")
    print("      Requires ANTHROPIC_API_KEY, OPENAI_API_KEY, or GOOGLE_API_KEY.\n")


def _fatal(msg: str) -> None:
    logger.critical(msg)
    print(f"\n  ✗  FATAL: {msg}")
    sys.exit(1)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)