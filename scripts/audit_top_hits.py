"""
audit_top_hits.py
=================
Forensic ranking audit for Novagen top-ranked drug candidates.

Explains WHY specific drugs rank high by decomposing each result into its
numerical components: overlap size, source contribution, NES magnitudes,
and wCS.  No new scoring logic is introduced.

Usage
-----
    # Recommended: reuse the DEG CSV written by the real pipeline
    python scripts/audit_top_hits.py --deg-csv results/deg_results.csv

    # Explicit paths
    python scripts/audit_top_hits.py \
        --deg-csv  results/deg_results.csv \
        --data-dir data \
        --audit-top-n 20 \
        --sig-top-n   200 \
        --min-overlap 5

    # If you have not yet generated a DEG CSV, run:
    #   python novagen.py --deg-output results/deg_results.csv ...
    # then re-run this script with --deg-csv results/deg_results.csv.

Fixed bugs (2025-05)
--------------------
1. data_dir double-append: load_all_databases() appends drug_databases/
   internally, so this script must pass the project DATA ROOT, not
   data/drug_databases.
2. Missing --deg-csv no longer silently reruns NB-GLM (which skips
   ENSG→HGNC mapping and produces biologically inconsistent results).
   Instead it exits with a clear instruction.
3. --top-n split into --audit-top-n (drugs to print) and --sig-top-n
   (signature size passed to extract_signature).
4. Source ablations now cover merged / LINCS-only / DGIdb-only /
   curated-only correctly using actual source column values.
5. use_apis=False enforced throughout.
"""
from __future__ import annotations

import argparse
import sys
from io import StringIO
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import pandas as pd

# ── Locate src/ ───────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_SRC  = _ROOT / "src"
sys.path.insert(0, str(_SRC))

from drug_database import load_all_databases
from drug_ranking import rank_drugs
from signature_extraction import extract_signature


# ==============================================================================
# Helpers
# ==============================================================================

@contextmanager
def _quiet():
    old = sys.stdout
    sys.stdout = StringIO()
    try:
        yield
    finally:
        sys.stdout = old


def _bar(width: int = 70, char: str = "=") -> str:
    return char * width


def _hdr(title: str) -> None:
    print(f"\n{_bar()}")
    print(f"  {title}")
    print(_bar())


# ==============================================================================
# Source breakdown per drug
# ==============================================================================

def _source_counts(drug_name: str, db: pd.DataFrame) -> dict[str, int]:
    """Return {source_value: n_unique_genes} for one drug."""
    sub = db[db["drug_name"] == drug_name]
    if sub.empty or "source" not in sub.columns:
        return {}
    return sub.groupby("source")["gene"].nunique().to_dict()


def _src_n(src_counts: dict[str, int], keyword: str) -> int:
    """Sum gene counts for sources whose name contains keyword (case-insensitive)."""
    return sum(v for k, v in src_counts.items() if keyword in k.lower())


# ==============================================================================
# Cause-of-ranking classification
# ==============================================================================

def _classify(
    n_overlap:    int,
    src_counts:   dict[str, int],
    lincs_thresh: float = 0.70,
    dgidb_thresh: float = 0.70,
) -> str:
    if n_overlap < 5:
        return "LOW_OVERLAP_ARTIFACT"

    total   = sum(src_counts.values()) if src_counts else 0
    lincs_n = _src_n(src_counts, "lincs")
    dgidb_n = _src_n(src_counts, "dgidb")

    if total > 0:
        if lincs_n / total >= lincs_thresh:
            return "LINCS_DOMINATED"
        if dgidb_n / total >= dgidb_thresh:
            return "DGIDB_DOMINATED"
        if lincs_n > 0 and dgidb_n > 0:
            return "MIXED_SIGNAL"

    return "WEAK_SIGNAL"


def _classify_reason(drug_name: str, n_overlap: int,
                     src_counts: dict[str, int], rev_score: float) -> str:
    label   = _classify(n_overlap, src_counts)
    total   = sum(src_counts.values()) if src_counts else 1
    lincs_n = _src_n(src_counts, "lincs")
    dgidb_n = _src_n(src_counts, "dgidb")
    other_n = total - lincs_n - dgidb_n

    if label == "LOW_OVERLAP_ARTIFACT":
        return f"LOW_OVERLAP_ARTIFACT  (n_overlap={n_overlap})"

    pcts = []
    if lincs_n: pcts.append(f"LINCS={lincs_n/total:.0%}")
    if dgidb_n: pcts.append(f"DGIdb={dgidb_n/total:.0%}")
    if other_n: pcts.append(f"other={other_n/total:.0%}")
    pct_str = ", ".join(pcts) if pcts else "no source breakdown"

    if label == "LINCS_DOMINATED":
        return f"LINCS_DOMINATED  ({pct_str}, n_overlap={n_overlap})"
    if label == "DGIDB_DOMINATED":
        return f"DGIDB_DOMINATED  ({pct_str}, n_overlap={n_overlap})"
    if label == "MIXED_SIGNAL":
        return f"MIXED_SIGNAL  ({pct_str}, n_overlap={n_overlap})"
    return f"WEAK_SIGNAL  (rev={rev_score:.3f}, n_overlap={n_overlap})"


# ==============================================================================
# DEG loading — must match the real pipeline
# ==============================================================================

def _load_deg(deg_csv: Path | None) -> pd.DataFrame:
    """
    Load the DEG table produced by the REAL Novagen pipeline.

    Why we do NOT fall back to re-running NB-GLM
    ---------------------------------------------
    The real pipeline runs ENSG→HGNC gene ID mapping BEFORE DEG
    (main.py Step 1b).  A bare call to run_differential_expression()
    skips that mapping step, so the gene column contains Ensembl IDs
    (ENSG00000...) instead of HGNC symbols (ERBB2, MKI67, ...).
    Ensembl IDs never match the drug database gene column, producing
    zero overlap and a meaningless audit.

    The only safe input is the CSV written by novagen.py --deg-output.
    """
    if deg_csv is None:
        print(
            "\n  ERROR: --deg-csv is required.\n"
            "\n"
            "  This audit must use the DEG results from the REAL Novagen run\n"
            "  (with ENSG→HGNC mapping applied) to match the actual pipeline.\n"
            "\n"
            "  Generate the DEG CSV by running:\n"
            "\n"
            "      python novagen.py \\\n"
            "          --expression data/expression_matrix.csv \\\n"
            "          --metadata   data/metadata.csv \\\n"
            "          --deg-output results/deg_results.csv \\\n"
            "          [other flags]\n"
            "\n"
            "  Then re-run this audit:\n"
            "\n"
            "      python scripts/audit_top_hits.py \\\n"
            "          --deg-csv results/deg_results.csv\n"
        )
        sys.exit(1)

    if not deg_csv.exists():
        print(
            f"\n  ERROR: DEG CSV not found: {deg_csv}\n"
            f"\n"
            f"  Run the Novagen pipeline with --deg-output to generate it.\n"
        )
        sys.exit(1)

    deg = pd.read_csv(deg_csv)

    # Normalise column names to the schema expected by extract_signature()
    # and rank_drugs(): gene, log2fc, p_adj
    rename = {}
    for col in deg.columns:
        cl = col.lower().strip()
        if cl in ("gene", "gene_symbol", "symbol", "hgnc_symbol") \
                and "gene" not in rename.values():
            rename[col] = "gene"
        elif cl in ("log2fc", "log2foldchange", "logfc", "lfc") \
                and "log2fc" not in rename.values():
            rename[col] = "log2fc"
        elif cl in ("p_adj", "padj", "fdr", "adj.p.val", "bh") \
                and "p_adj" not in rename.values():
            rename[col] = "p_adj"
        elif cl in ("p_value", "pvalue", "pval", "p") \
                and "p_value" not in rename.values():
            rename[col] = "p_value"
    if rename:
        deg = deg.rename(columns=rename)

    # If gene is the index rather than a column, move it
    if "gene" not in deg.columns and deg.index.name:
        deg = deg.reset_index().rename(columns={deg.index.name: "gene"})

    missing = {"gene", "log2fc", "p_adj"} - set(deg.columns)
    if missing:
        print(
            f"\n  ERROR: DEG CSV is missing required columns: {missing}\n"
            f"  Found columns: {list(deg.columns)}\n"
            f"  The CSV must have at minimum: gene, log2fc, p_adj\n"
        )
        sys.exit(1)

    # Warn if gene column looks like Ensembl IDs — audit will be useless
    sample_genes = deg["gene"].dropna().head(10).tolist()
    n_ensg = sum(1 for g in sample_genes if str(g).upper().startswith("ENSG"))
    if n_ensg >= 5:
        print(
            f"\n  WARNING: gene column appears to contain Ensembl IDs "
            f"({n_ensg}/10 sample genes start with 'ENSG').\n"
            f"  The drug database uses HGNC symbols. Overlap will be near zero.\n"
            f"  Use the DEG CSV from a full Novagen run with ENSG→HGNC mapping.\n"
        )

    return deg


# ==============================================================================
# Main audit function
# ==============================================================================

def run_audit(
    data_dir:    Path,
    deg_csv:     Path | None,
    audit_top_n: int,
    sig_top_n:   int,
    min_overlap: int,
) -> None:
    """
    Parameters
    ----------
    data_dir    : project DATA ROOT (e.g. data/).
                  load_all_databases() will look in data_dir/drug_databases/.
                  Do NOT pass data/drug_databases here.
    deg_csv     : path to DEG CSV from the real Novagen pipeline run.
    audit_top_n : number of top-ranked drugs to print in the forensic table.
    sig_top_n   : top_n passed to extract_signature() — controls signature size.
    min_overlap : minimum gene overlap to include a drug in ranking.
    """

    # ── Step 1: DEG ──────────────────────────────────────────────────────────
    _hdr("STEP 1 — Disease Signature (DEG)")

    deg = _load_deg(deg_csv)

    n_sig = int((deg["p_adj"] < 0.05).sum()) if "p_adj" in deg.columns else 0
    print(f"  Source       : {deg_csv}")
    print(f"  DEG table    : {len(deg)} genes,  {n_sig} significant (FDR<0.05)")
    if "log2fc" in deg.columns:
        print(f"  log2FC range : {deg['log2fc'].min():.2f}  to  {deg['log2fc'].max():.2f}")

    with _quiet():
        sig = extract_signature(
            deg,
            top_n            = sig_top_n,
            fdr_threshold    = None,      # apply FDR filter upstream if needed
            log2fc_threshold = 0.5,
        )
    print(f"  sig_top_n    : {sig_top_n} genes per direction requested")
    print(f"  Signature    : {len(sig.upregulated)} up-regulated, "
          f"{len(sig.downregulated)} down-regulated")
    print(f"  Up (top 10)  : {', '.join(sig.upregulated[:10])}")
    print(f"  Down (top 10): {', '.join(sig.downregulated[:10])}")

    # ── Step 2: Drug database ─────────────────────────────────────────────────
    _hdr("STEP 2 — Drug Database")

    # IMPORTANT: pass data_dir (the project data root), NOT data_dir/drug_databases.
    # load_all_databases() appends /drug_databases internally (line 28 of
    # drug_database.py: db_dir = data_dir / "drug_databases").
    # Passing data/drug_databases would produce data/drug_databases/drug_databases/
    # which doesn't exist → zero drugs loaded.
    with _quiet():
        db_merged = load_all_databases(
            data_dir      = data_dir,
            gene_universe = list(sig.upregulated) + list(sig.downregulated),
            use_apis      = False,
        )

    n_drugs  = db_merged["drug_name"].nunique()
    n_genes  = db_merged["gene"].nunique()
    sources  = (db_merged["source"].value_counts().to_dict()
                if "source" in db_merged.columns else {})
    print(f"  data_dir     : {data_dir}  (drug_databases/ scanned inside)")
    print(f"  Drugs        : {n_drugs}")
    print(f"  Genes        : {n_genes}")
    print(f"  Source breakdown: "
          + "  ".join(f"{s}={c}" for s, c in sources.items()))

    sig_set  = set(sig.upregulated) | set(sig.downregulated)
    db_genes = set(db_merged["gene"])
    overlap  = sig_set & db_genes
    print(f"  Signature genes  : {len(sig_set)}")
    print(f"  DB genes total   : {n_genes}")
    print(f"  DB ∩ Signature   : {len(overlap)} genes")
    if overlap:
        print(f"  Overlapping genes: {', '.join(sorted(overlap))}")

    if len(overlap) < 10:
        print()
        print("  *** WARNING: fewer than 10 signature genes have drug associations.")
        print("  *** Ranking will be dominated by whichever drugs cover these few genes.")
        print("  *** Consider using a broader drug database (LINCS full, DGIdb, ChEMBL).")

    # ── Step 3: Ranking ───────────────────────────────────────────────────────
    _hdr("STEP 3 — Drug Ranking (merged database, n_permutations=0)")
    with _quiet():
        ranked_merged = rank_drugs(
            db_merged, sig, deg,
            n_permutations = 0,
            min_overlap    = min_overlap,
            use_gsea       = True,
            min_gene_set   = 3,
        )
    print(f"  Ranked {len(ranked_merged)} drugs.  (min_overlap={min_overlap})")

    # ── Step 4: Forensic table ────────────────────────────────────────────────
    _hdr(f"STEP 4 — FORENSIC TABLE (top {audit_top_n} drugs)")

    show_cols = [c for c in [
        "rank", "drug_name", "reversal_score", "nes_up", "nes_down",
        "wcs", "n_overlap", "confidence_tier",
    ] if c in ranked_merged.columns]

    top_df = ranked_merged.head(audit_top_n).copy()

    if "source" in db_merged.columns:
        for drug in top_df["drug_name"]:
            sc = _source_counts(drug, db_merged)
            top_df.loc[top_df["drug_name"] == drug, "n_lincs"] = _src_n(sc, "lincs")
            top_df.loc[top_df["drug_name"] == drug, "n_dgidb"] = _src_n(sc, "dgidb")
            top_df.loc[top_df["drug_name"] == drug, "n_other"] = (
                sum(sc.values()) - _src_n(sc, "lincs") - _src_n(sc, "dgidb")
            )
        for col in ("n_lincs", "n_dgidb", "n_other"):
            top_df[col] = top_df[col].fillna(0).astype(int)
            show_cols.append(col)

    pd.set_option("display.max_colwidth", 24)
    pd.set_option("display.width", 180)
    print(top_df[show_cols].to_string(index=False))

    # ── Step 5: Cause-of-ranking ──────────────────────────────────────────────
    _hdr("STEP 5 — CAUSE-OF-RANKING LABELS")

    causes: dict[str, str] = {}
    print(f"\n  {'Rank':<5} {'Drug':<26} {'Cause'}")
    print(f"  {'-'*5} {'-'*26} {'-'*50}")
    for _, row in top_df.iterrows():
        drug   = row["drug_name"]
        n_ov   = int(row.get("n_overlap", 0))
        rev    = float(row.get("reversal_score", float("nan")))
        sc     = _source_counts(drug, db_merged)
        reason = _classify_reason(drug, n_ov, sc, rev)
        causes[drug] = reason
        print(f"  {int(row['rank']):<5} {drug:<26} {reason}")

    # ── Step 6: Source ablation ───────────────────────────────────────────────
    _hdr("STEP 6 — SOURCE ABLATION (merged / LINCS-only / DGIdb-only / curated-only)")

    # Build per-source slices using actual source column values.
    # "curated-only"  = rows whose source == "curated" exactly
    # "DGIdb-only"    = rows whose source contains "dgidb" (case-insensitive)
    # "LINCS-only"    = rows whose source contains "lincs" (case-insensitive)
    # This is correct regardless of how many source values the DB has.
    # The old code used "non-LINCS" as a proxy for "curated", which is wrong
    # when DGIdb or DrugBank are also present.
    if "source" in db_merged.columns:
        src_lower      = db_merged["source"].str.lower()
        db_lincs       = db_merged[src_lower.str.contains("lincs", na=False)]
        db_dgidb       = db_merged[src_lower.str.contains("dgidb", na=False)]
        db_curated     = db_merged[db_merged["source"] == "curated"]
    else:
        db_lincs = db_dgidb = db_curated = db_merged.iloc[0:0]

    ablation_modes = [
        ("merged",       db_merged),
        ("LINCS-only",   db_lincs),
        ("DGIdb-only",   db_dgidb),
        ("curated-only", db_curated),
    ]

    print(f"\n  {'Mode':<16} {'#drugs':>6}  {'Drug':<26} {'rev_score':>10} "
          f"{'n_overlap':>9}  {'tier'}")
    print(f"  {'-'*16} {'-'*6}  {'-'*26} {'-'*10} {'-'*9}  {'-'*10}")

    for mode_label, mode_db in ablation_modes:
        if mode_db.empty:
            n_drugs_mode = 0
            print(f"  {mode_label:<16} {n_drugs_mode:>6}  (no data for this source)")
            continue
        n_drugs_mode = mode_db["drug_name"].nunique()
        with _quiet():
            r = rank_drugs(
                mode_db, sig, deg,
                n_permutations = 0,
                min_overlap    = min_overlap,
                use_gsea       = True,
                min_gene_set   = 3,
            )
        n_show    = min(5, len(r))
        first_row = True
        for _, row in r.head(n_show).iterrows():
            rev  = (f"{row.get('reversal_score', float('nan')):+.4f}"
                    if pd.notna(row.get("reversal_score")) else "     NaN")
            tier = row.get("confidence_tier", "?")
            label_col = mode_label if first_row else ""
            ndm_col   = n_drugs_mode if first_row else ""
            print(f"  {label_col:<16} {ndm_col!s:>6}  {row['drug_name']:<26} "
                  f"{rev:>10} {int(row['n_overlap']):>9}  {tier}")
            first_row = False
        if n_show == 0:
            print(f"  {mode_label:<16} {n_drugs_mode:>6}  (no drugs pass min_overlap={min_overlap})")
        print()

    # ── Step 7: Summary ───────────────────────────────────────────────────────
    _hdr("STEP 7 — SUMMARY AND DIAGNOSIS")

    label_counts: dict[str, int] = {}
    for reason in causes.values():
        key = reason.split("(")[0].strip()
        label_counts[key] = label_counts.get(key, 0) + 1

    total_top = len(causes)
    print(f"\n  Cause-of-ranking distribution (top {total_top} drugs):")
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        pct = count / total_top * 100 if total_top else 0
        print(f"    {label:<32} {count:>3} / {total_top}  ({pct:.0f}%)")

    if not top_df.empty:
        top_drug     = top_df.iloc[0]
        top_rev      = float(top_drug.get("reversal_score", float("nan")))
        top_ov       = int(top_drug.get("n_overlap", 0))
        top_nes_up   = float(top_drug.get("nes_up",   float("nan")))
        top_nes_down = float(top_drug.get("nes_down", float("nan")))

        print(f"\n  Top-ranked drug  : {top_drug['drug_name']}")
        print(f"    reversal_score = {top_rev:+.4f}")
        if pd.notna(top_nes_up):
            print(f"    NES_up         = {top_nes_up:+.4f}")
        else:
            print(f"    NES_up         = NaN (gene set too small for GSEA)")
        if pd.notna(top_nes_down):
            print(f"    NES_down       = {top_nes_down:+.4f}")
        else:
            print(f"    NES_down       = NaN (gene set too small for GSEA)")
        print(f"    n_overlap      = {top_ov}")
        print(f"    confidence_tier= {top_drug.get('confidence_tier', '?')}")

    n_low_ov = label_counts.get("LOW_OVERLAP_ARTIFACT", 0)
    n_lincs  = label_counts.get("LINCS_DOMINATED", 0)
    max_rev  = (float(ranked_merged["reversal_score"].max())
                if "reversal_score" in ranked_merged.columns else float("nan"))

    print(f"\n  DIAGNOSTIC QUESTIONS:")
    q1 = total_top > 0 and n_low_ov / total_top > 0.3
    print(f"  Q1. Are top drugs driven by low overlap?   "
          f"{'YES — ' + str(n_low_ov) + '/' + str(total_top) if q1 else 'NO'}  "
          f"({n_low_ov}/{total_top} have n_overlap<5)")

    q2 = total_top > 0 and n_lincs / total_top > 0.5
    print(f"  Q2. Dominated by LINCS cell-line signals?  "
          f"{'YES — ' + str(n_lincs) + '/' + str(total_top) if q2 else 'NO'}  "
          f"({n_lincs}/{total_top} LINCS_DOMINATED)")

    q3 = pd.notna(max_rev) and max_rev < 0.5
    print(f"  Q3. Weak signal overall (max rev < 0.5)?   "
          f"{'YES' if q3 else 'NO'}  "
          f"(max reversal_score = {max_rev:.4f})")

    q4 = len(overlap) < 15
    print(f"  Q4. Gene universe too narrow?              "
          f"{'YES' if q4 else 'NO'}  "
          f"({len(overlap)} sig genes have drug coverage)")

    print()
    print("  ROOT CAUSE (based on numbers above):")
    if q4:
        print(f"  *** PRIMARY:  Narrow gene overlap ({len(overlap)} genes covered).")
        print("  ***           A drug with 3/3 correct genes outscores 15/30.")
        print("  ***           Expand DB with: python scripts/download_drug_databases.py --dgidb")
    if q3:
        print("  *** SECONDARY: Max reversal_score is low — no drug clearly reverses")
        print("  ***           the signature. DB and disease signature are misaligned.")
    if q1:
        print("  *** TERTIARY: Low-overlap artifacts dominate top ranks.")
        print(f"  ***           Re-run with --min-overlap 5 to filter them.")
    if q2:
        print("  *** LINCS-dominated: ensure LINCS cell lines match your cancer subtype.")

    print()
    print("  RECOMMENDED ACTIONS:")
    if q4:
        print("  1. Expand drug database → python scripts/download_drug_databases.py --dgidb")
    if q1:
        print(f"  2. Filter artifacts    → add --min-overlap 5 to this command")
    if q3:
        print("  3. Check DEG quality   → are ERBB2/MKI67/CDK4/ESR1 in top DEGs?")
    print()
    print(_bar())


# ==============================================================================
# CLI
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forensic audit of Novagen top-ranked drug candidates.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir", type=Path,
        default=_ROOT / "data",
        help=(
            "Project DATA ROOT (e.g. data/).  "
            "load_all_databases() scans data_dir/drug_databases/ internally.  "
            "Do NOT pass data/drug_databases here."
        ),
    )
    parser.add_argument(
        "--deg-csv", type=Path, default=None,
        help=(
            "DEG results CSV from the real Novagen pipeline "
            "(produced by novagen.py --deg-output).  "
            "Required — the audit will not silently re-run NB-GLM."
        ),
    )
    parser.add_argument(
        "--audit-top-n", type=int, default=20,
        metavar="N",
        help="Number of top-ranked drugs to include in the forensic table.",
    )
    parser.add_argument(
        "--sig-top-n", type=int, default=200,
        metavar="N",
        help=(
            "Signature size: top_n genes per direction passed to "
            "extract_signature().  Use the same value as your Novagen run."
        ),
    )
    parser.add_argument(
        "--min-overlap", type=int, default=1,
        help=(
            "Minimum gene overlap to score a drug.  "
            "Set to 5 to filter low-overlap artifacts."
        ),
    )
    args = parser.parse_args()

    # data_dir must be the project data root so load_all_databases finds
    # data_dir/drug_databases/ internally.
    data_dir = args.data_dir
    if data_dir.name == "drug_databases":
        # User accidentally passed the subdirectory — correct silently
        data_dir = data_dir.parent
        print(f"  NOTE: --data-dir adjusted to {data_dir} "
              f"(load_all_databases appends drug_databases/ itself)")

    run_audit(
        data_dir    = data_dir,
        deg_csv     = args.deg_csv,
        audit_top_n = args.audit_top_n,
        sig_top_n   = args.sig_top_n,
        min_overlap = args.min_overlap,
    )


if __name__ == "__main__":
    main()