"""
main.py
=======
Novagen — AI-powered Drug Repurposing Pipeline  v0.4
Breast Cancer (TCGA-BRCA) gene expression analysis

Usage
-----
    # Auto-select DEG method (recommended)
    python main.py --auto-deg

    # Manual method override
    python main.py --deg-method deseq2
    python main.py --deg-method edger
    python main.py --deg-method limma_trend
    python main.py --deg-method python          # built-in, no R needed

    # Full pipeline with AI interpretation
    python main.py --auto-deg --llm --provider gemini

    # Run diagnostics only and exit
    python main.py --diagnose-only

    python main.py --help

Pipeline steps
--------------
  1. Load expression matrix, metadata, drug signatures
  2a. [NEW] Dataset Diagnostics    — characterises the input data
  2b. [NEW] Auto-select DEG method — or use --deg-method to override
  2c. Differential Expression Analysis
       python      → log2FC + Welch t-test + BH-FDR  (built-in, no R)
       deseq2      → DESeq2  via R subprocess
       edger       → edgeR   via R subprocess
       limma_trend → limma-trend via R subprocess
  3. Extract disease gene signature (top-N up / down genes)
  4. Rank candidate drugs by reversal score
  5. [Optional] LLM Interpretation Layer
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

# ── Robust path bootstrap ────────────────────────────────────────────────────
# Resolve the absolute path of THIS file's directory regardless of:
#   - which directory the user ran `python` from
#   - whether main.py was invoked as `python src/main.py` or `python main.py`
#   - Windows vs macOS vs Linux path separators
#   - symlinks (resolve() follows them)
_SRC_DIR  = Path(__file__).resolve().parent   # always the real src/ folder
_ROOT_DIR = _SRC_DIR.parent                   # project root (novagen/)

# Insert src/ at position 0 so our modules take precedence over any
# same-named packages that might be installed globally.
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from data_loader             import load_expression_matrix, load_metadata, load_drug_signatures
from differential_expression import run_differential_expression
from signature_extraction    import extract_signature, GeneSignature
from drug_ranking            import rank_drugs
from dataset_diagnostics     import run_diagnostics, DatasetDiagnostics
from deg_method_selector     import select_method, MethodSelection


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="novagen",
        description="Novagen: AI-powered drug repurposing for breast cancer (TCGA-BRCA)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Data settings ────────────────────────────────────────────────────────
    parser.add_argument(
        "--data-dir",
        default=str(_ROOT_DIR / "data"),
        help="Directory containing expression_matrix.csv, metadata.csv, drug_signatures.csv",
    )
    parser.add_argument(
        "--top-n", type=int, default=100,
        help="Number of top up- and downregulated genes in the disease signature",
    )
    parser.add_argument(
        "--fdr", type=float, default=0.05,
        help="FDR threshold for DEG filtering (use 1.0 to disable)",
    )
    parser.add_argument(
        "--log2fc-cutoff", type=float, default=0.0,
        help="Minimum |log2FC| for the gene signature (0 = no filter)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Path to save ranked drug list CSV",
    )

    # ── Diagnostics settings ──────────────────────────────────────────────────
    parser.add_argument(
        "--diagnose-only",
        action="store_true", default=False,
        help="Run dataset diagnostics + method selection then exit (no DEG analysis)",
    )
    parser.add_argument(
        "--no-diagnostics",
        action="store_true", default=False,
        help="Skip dataset diagnostics step entirely (faster, less informative)",
    )

    # ── DEG method settings ───────────────────────────────────────────────────
    # --auto-deg and --deg-method are mutually exclusive
    deg_group = parser.add_mutually_exclusive_group()
    deg_group.add_argument(
        "--auto-deg",
        action="store_true", default=False,
        help=(
            "Automatically select the best DEG method based on dataset diagnostics. "
            "Requires R + Bioconductor packages. Falls back to Python if R unavailable."
        ),
    )
    deg_group.add_argument(
        "--deg-method",
        choices=["python", "deseq2", "edger", "limma_trend"],
        default="python",
        help=(
            "Manually specify the DEG engine. "
            "'python' = built-in (no R). "
            "'deseq2' / 'edger' / 'limma_trend' require R + Bioconductor."
        ),
    )
    parser.add_argument(
        "--deg-output", default=None,
        help="Path to save DEG results CSV from R (temp file if not set)",
    )
    parser.add_argument(
        "--no-lfc-shrink",
        dest="lfc_shrink", action="store_false", default=True,
        help="Disable lfcShrink for DESeq2",
    )
    parser.add_argument(
        "--min-count", type=int, default=10,
        help="Minimum total count for gene pre-filtering in R",
    )
    parser.add_argument(
        "--check-r", action="store_true", default=False,
        help="Check R environment and packages then exit",
    )

    # ── LLM settings ─────────────────────────────────────────────────────────
    llm_group = parser.add_mutually_exclusive_group()
    llm_group.add_argument(
        "--llm", dest="llm", action="store_true", default=False,
        help="Enable the LLM interpretation layer (Step 5)",
    )
    llm_group.add_argument(
        "--no-llm", dest="llm", action="store_false",
        help="Skip the LLM interpretation layer (default)",
    )
    parser.add_argument(
        "--provider", choices=["gemini", "anthropic", "openai"], default=None,
        help="LLM provider (auto-detected from API keys if not set)",
    )
    parser.add_argument(
        "--llm-retries", type=int, default=3,
        help="Retry attempts for transient LLM API errors",
    )
    parser.add_argument(
        "--summary-output", default=None,
        help="Path to save the LLM summary as JSON",
    )

    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame | None, object | None]:
    """
    Run the full Novagen pipeline.

    Returns
    -------
    (ranked_drugs DataFrame | None, InterpretationResult | None)
    """
    data_dir = Path(args.data_dir)

    # ── --check-r shortcut ────────────────────────────────────────────────────
    if args.check_r:
        _check_r_and_exit(
            args.deg_method if not args.auto_deg else "deseq2"
        )

    _banner()
    t0 = time.perf_counter()

    # ── Step 1: Load data ─────────────────────────────────────────────────────
    _section("STEP 1 / 5  ·  Loading data")
    expression      = load_expression_matrix(data_dir / "expression_matrix.csv")
    metadata        = load_metadata(data_dir / "metadata.csv")
    drug_signatures = load_drug_signatures(data_dir / "drug_signatures.csv")

    # ── Step 2a: Dataset diagnostics ─────────────────────────────────────────
    diagnostics:  DatasetDiagnostics | None = None
    selection:    MethodSelection    | None = None
    final_method: str                       = args.deg_method

    if not args.no_diagnostics:
        _section("STEP 2a / 5  ·  Dataset Diagnostics")
        diagnostics = run_diagnostics(expression, metadata)
        diagnostics.print_report()

        # ── Step 2b: Auto or manual method resolution ─────────────────────────
        _section("STEP 2b / 5  ·  DEG Method Selection")

        if args.auto_deg:
            # Automatic: use the selector
            selection    = select_method(diagnostics)
            selection.print_report()
            final_method = selection.selected_method

            # If the selected method requires R, verify it is available
            if final_method != "python":
                final_method = _verify_r_or_fallback(
                    final_method, selection.fallback_method
                )
        else:
            # Manual override: still show what auto would have chosen
            auto_selection = select_method(diagnostics)
            print(f"  [method] User override  : --deg-method {args.deg_method}")
            print(f"  [method] Auto-suggested : {auto_selection.selected_method}")
            if args.deg_method != auto_selection.selected_method:
                print(
                    f"  [method] ⚠  The auto-selected method differs from your "
                    f"choice. Run with --auto-deg to use the recommended method."
                )
            selection    = auto_selection
            final_method = args.deg_method

    else:
        # Diagnostics skipped — use whatever was specified
        final_method = args.deg_method
        print(f"  [method] Diagnostics skipped. Using: {final_method}")

    # ── Step 2c: Run DEG analysis ─────────────────────────────────────────────
    _section("STEP 2c / 5  ·  Differential Expression Analysis")
    deg_table = _run_deg_step(
        final_method = final_method,
        args         = args,
        data_dir     = data_dir,
        expression   = expression,
        metadata     = metadata,
    )

    # ── Step 3: Gene signature ────────────────────────────────────────────────
    _section("STEP 3 / 5  ·  Extracting Disease Gene Signature")
    fdr_threshold = args.fdr if args.fdr < 1.0 else None
    signature = extract_signature(
        deg_table,
        top_n            = args.top_n,
        fdr_threshold    = fdr_threshold,
        log2fc_threshold = args.log2fc_cutoff,
    )

    # ── --diagnose-only exit ──────────────────────────────────────────────────
    if args.diagnose_only:
        print("\n  [diagnose-only] Exiting after diagnostics + method selection.")
        print(f"  Selected method: {final_method}")
        print("  Re-run without --diagnose-only to execute the full pipeline.\n")
        return None, None

    # ── Step 4: Drug ranking ──────────────────────────────────────────────────
    _section("STEP 4 / 5  ·  Ranking Candidate Drugs")
    ranked_drugs = rank_drugs(drug_signatures, signature)

    elapsed = time.perf_counter() - t0
    print(f"\n✓  Statistical pipeline completed in {elapsed:.2f}s\n")

    _print_results(ranked_drugs, signature)

    # ── Optional CSV export ───────────────────────────────────────────────────
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ranked_drugs.to_csv(out_path, index=False)
        print(f"\n[output] Ranked drug list saved → {out_path}")

    # ── Step 5: LLM Interpretation (optional) ─────────────────────────────────
    interpretation = None
    if args.llm:
        interpretation = _run_llm_step(
            signature      = signature,
            ranked_drugs   = ranked_drugs,
            provider       = args.provider,
            max_retries    = args.llm_retries,
            summary_output = args.summary_output,
            diagnostics    = diagnostics,
            selection      = selection,
        )
    else:
        _llm_hint()

    return ranked_drugs, interpretation


# ══════════════════════════════════════════════════════════════════════════════
# DEG step dispatcher
# ══════════════════════════════════════════════════════════════════════════════

def _run_deg_step(
    final_method: str,
    args:         argparse.Namespace,
    data_dir:     Path,
    expression:   pd.DataFrame,
    metadata:     pd.DataFrame,
) -> pd.DataFrame:
    """
    Route to the correct DEG engine based on resolved final_method.
    Always returns a DataFrame in the standard Novagen DEG schema.
    """
    print(f"  [DEG] Executing : {final_method.upper()}")

    if final_method == "python":
        return run_differential_expression(expression, metadata)

    # ── R-based methods ───────────────────────────────────────────────────────
    try:
        from r_deg_bridge import (
            run_r_deg,
            RNotFoundError,
            RPackageMissingError,
            RScriptError,
        )
    except ImportError as exc:
        _fatal(f"Could not import r_deg_bridge: {exc}")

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

    try:
        deg_table = run_r_deg(
            counts_path   = data_dir / "expression_matrix.csv",
            metadata_path = data_dir / "metadata.csv",
            output_path   = deg_out,
            method        = final_method,
            ref           = "normal",
            contrast      = "tumor",
            fdr           = args.fdr,
            min_count     = args.min_count,
            lfc_shrink    = args.lfc_shrink,
        )
    except RNotFoundError as exc:
        _r_method_error("R not found", exc, "Install R: https://cran.r-project.org/")
        return run_differential_expression(expression, metadata)
    except RPackageMissingError as exc:
        _r_method_error("R packages missing", exc, "Run: Rscript r/install_r_packages.R")
        return run_differential_expression(expression, metadata)
    except RScriptError as exc:
        _r_method_error("R script failed", exc, "Check R output above for details.")
        return run_differential_expression(expression, metadata)
    finally:
        if use_temp and deg_out.exists():
            deg_out.unlink()

    if args.deg_output:
        print(f"  [DEG] Results saved → {deg_out}")

    return deg_table


def _verify_r_or_fallback(method: str, fallback: str) -> str:
    """
    Check R is available for the selected method.
    Returns method if R is ready, or fallback otherwise.
    """
    try:
        from r_deg_bridge import check_r_environment
        status = check_r_environment(method)
        if status["rscript_found"] and status["packages_ok"]:
            return method
        reason = status.get("error", "R or packages not available")
        print(f"  [method] ⚠  R check failed ({reason})")
        print(f"  [method] ↩  Falling back to: {fallback}")
        return fallback
    except ImportError:
        print(f"  [method] ↩  r_deg_bridge not found; using: {fallback}")
        return fallback


# ══════════════════════════════════════════════════════════════════════════════
# Helper steps
# ══════════════════════════════════════════════════════════════════════════════

def _check_r_and_exit(method: str) -> None:
    print("\n" + "─" * 60)
    print("  R Environment Check")
    print("─" * 60)
    try:
        from r_deg_bridge import check_r_environment
        s = check_r_environment(method)
        p = lambda ok, msg: print(f"  {'✓' if ok else '✗'}  {msg}")
        p(s["rscript_found"], "Rscript found on PATH")
        if s["r_version"]:
            print(f"     {s['r_version']}")
        p(s["r_script_exists"], "run_deg.R script found")
        p(s["packages_ok"],     f"Required R packages for method={method}")
        if not s["packages_ok"]:
            print(f"\n  Fix: Rscript r/install_r_packages.R\n")
    except ImportError:
        print("  r_deg_bridge.py not found in src/")
    sys.exit(0)


def _run_llm_step(
    signature:      GeneSignature,
    ranked_drugs:   pd.DataFrame,
    provider:       str | None,
    max_retries:    int,
    summary_output: str | None,
    diagnostics:    DatasetDiagnostics | None = None,
    selection:      MethodSelection    | None = None,
) -> object | None:
    _section("STEP 5 / 5  ·  LLM Interpretation Layer")
    try:
        from llm_interpreter import (
            generate_moa_summary,
            LLMConfigError,
            LLMTimeoutError,
            LLMResponseError,
        )
    except ImportError as exc:
        print(f"  [llm] Could not import llm_interpreter: {exc}")
        return None

    try:
        result = generate_moa_summary(
            signature    = signature,
            ranked_drugs = ranked_drugs,
            top_n_drugs  = 5,
            provider     = provider,
            max_retries  = max_retries,
            retry_delay  = 5.0,
        )
        result.pretty_print()

        if summary_output:
            out_path = Path(summary_output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = result.to_dict()
            # Embed diagnostics metadata into the JSON export if available
            if diagnostics is not None:
                payload["dataset_diagnostics"] = diagnostics.to_dict()
            if selection is not None:
                payload["deg_method_selection"] = selection.to_dict()
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
            print(f"[llm] Summary saved → {out_path}")

        return result

    except Exception as exc:
        print(f"\n  ⚠  LLM step skipped — {type(exc).__name__}: {exc}")
        print("     Statistical results above are unaffected.\n")
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Terminal formatting
# ══════════════════════════════════════════════════════════════════════════════

def _banner() -> None:
    print("\n" + "═" * 60)
    print("  NOVAGEN  ·  Drug Repurposing Pipeline  ·  v0.4")
    print("  Target indication: Breast Cancer (TCGA-BRCA)")
    print("═" * 60 + "\n")


def _section(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def _print_results(ranked: pd.DataFrame, signature: GeneSignature) -> None:
    print("\n" + "═" * 60)
    print("  TOP CANDIDATE DRUGS FOR DISEASE REVERSAL")
    print("═" * 60)
    print(f"\n  Disease signature: {signature.summary()}\n")

    cols = ["rank", "drug_name", "reversal_score",
            "n_hits_up", "n_hits_down", "n_associations"]
    display = ranked[cols].copy()
    display["reversal_score"] = display["reversal_score"].map("{:.4f}".format)
    print(display.to_string(index=False))

    top = ranked.iloc[0]
    print("\n" + "═" * 60)
    print(f"  🏆  TOP DRUG:  {top['drug_name']}")
    print(f"      Reversal score : {top['reversal_score']:.4f}")
    print(f"      Hits (up genes): {int(top['n_hits_up'])}")
    print(f"      Hits (dn genes): {int(top['n_hits_down'])}")
    print(f"      Total assoc.   : {int(top['n_associations'])}")
    print("═" * 60 + "\n")


def _llm_hint() -> None:
    print("  💡  Run with --llm to generate an AI Scientific Executive Summary.")
    print("      Requires ANTHROPIC_API_KEY, OPENAI_API_KEY, or GOOGLE_API_KEY.\n")


def _r_method_error(kind: str, exc: Exception, hint: str = "") -> None:
    print(f"\n  ⚠  R DEG step failed — {kind}:")
    print(f"     {exc}")
    if hint:
        print(f"  ℹ  {hint}")
    print("  ↩  Falling back to Python DEG engine …\n")


def _fatal(msg: str) -> None:
    print(f"\n  ✗  FATAL: {msg}")
    sys.exit(1)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)