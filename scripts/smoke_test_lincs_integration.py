"""
smoke_test_lincs_integration.py
================================
Lightweight smoke test for LINCS integration in the Novagen pipeline.

Verifies — without running the full pipeline:
  1. lincs_signatures.csv loads correctly via load_lincs()
  2. load_all_databases() merges LINCS with DGIdb and curated sources
  3. rank_drugs() runs without error on a synthetic DEG built from LINCS genes
  4. At least one drug receives a valid (non-NaN) score

Runtime: < 5 seconds.
No external APIs, no downloads, no pipeline invocation.

Usage:
    python scripts/smoke_test_lincs_integration.py
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

# ── Locate src/ ───────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "src"))

from drug_database import load_lincs, load_all_databases
from drug_ranking import rank_drugs
from signature_extraction import GeneSignature

# ── Paths ─────────────────────────────────────────────────────────────────────
LINCS_FILE = _ROOT / "data" / "drug_databases" / "lincs_signatures.csv"
DATA_DIR   = _ROOT / "data"


# ── Helpers ───────────────────────────────────────────────────────────────────

@contextmanager
def _quiet():
    """Suppress noisy internal logging during calls we only check for errors."""
    old = sys.stdout
    sys.stdout = StringIO()
    try:
        yield
    finally:
        sys.stdout = old


def _ok(label: str, detail: str = "") -> None:
    suffix = f"  ({detail})" if detail else ""
    print(f"  [OK]   {label}{suffix}")


def _fail(label: str, reason: str = "") -> None:
    suffix = f"  — {reason}" if reason else ""
    print(f"  [FAIL] {label}{suffix}")


# ══════════════════════════════════════════════════════════════════════════════
# CHECK 1 — load_lincs
# ══════════════════════════════════════════════════════════════════════════════

def check_lincs_load() -> "pd.DataFrame | None":
    """
    Load lincs_signatures.csv via load_lincs() and validate basic structure.
    Returns the loaded DataFrame on success, None on failure.
    """
    if not LINCS_FILE.exists():
        _fail("LINCS file exists", f"not found: {LINCS_FILE}")
        return None

    try:
        with _quiet():
            df = load_lincs(LINCS_FILE)
    except Exception as exc:
        _fail("LINCS loaded", str(exc))
        return None

    if df.empty:
        _fail("LINCS loaded", "DataFrame is empty")
        return None

    # Required unified-schema columns
    required = {"drug_name", "gene", "effect", "z_score", "source"}
    missing  = required - set(df.columns)
    if missing:
        _fail("LINCS schema", f"missing columns: {missing}")
        return None

    # z_score must be numeric
    n_bad = pd.to_numeric(df["z_score"], errors="coerce").isna().sum()
    if n_bad > 0:
        _fail("z_score numeric", f"{n_bad} non-numeric values")
        return None

    # effect must only be "up" / "down"
    bad_effects = set(df["effect"].unique()) - {"up", "down"}
    if bad_effects:
        _fail("effect values", f"unexpected: {bad_effects}")
        return None

    n_drugs = df["drug_name"].nunique()
    n_genes = df["gene"].nunique()
    n_up    = (df["effect"] == "up").sum()
    n_down  = (df["effect"] == "down").sum()

    _ok("LINCS file exists and is readable")
    _ok("LINCS loaded", f"{len(df):,} rows")
    _ok("z_score is numeric")
    _ok("effect values are valid",  f"{n_up:,} up / {n_down:,} down")

    print()
    print("  ── LINCS stats ──────────────────────────────────────")
    print(f"     Total rows      : {len(df):,}")
    print(f"     Unique drugs    : {n_drugs:,}")
    print(f"     Unique genes    : {n_genes:,}")
    print(f"     Effect counts   : up={n_up:,}  down={n_down:,}")
    print(f"     z_score range   : "
          f"{df['z_score'].min():.2f} ... {df['z_score'].max():.2f}")
    print(f"     Source value    : {df['source'].iloc[0]!r}")
    print()

    return df


# ══════════════════════════════════════════════════════════════════════════════
# CHECK 2 — load_all_databases merge
# ══════════════════════════════════════════════════════════════════════════════

def check_db_merge() -> "pd.DataFrame | None":
    """
    Call load_all_databases(use_apis=False) and verify that 'lincs' appears
    in the merged source column alongside 'curated'.
    """
    try:
        with _quiet():
            merged = load_all_databases(data_dir=DATA_DIR, use_apis=False)
    except Exception as exc:
        _fail("DB merge ran", str(exc))
        return None

    sources = set(merged["source"].unique())

    if "lincs" not in sources:
        _fail("merged DB includes lincs",
              f"sources present: {sorted(sources)}")
        return None

    if "curated" not in sources:
        _fail("merged DB includes curated",
              f"sources present: {sorted(sources)}")
        return None

    _ok("DB merge ran without error")
    _ok("merged DB includes 'lincs'")
    _ok("merged DB includes 'curated'")

    print()
    print("  ── Merged DB stats ──────────────────────────────────")
    print(f"     Total rows   : {len(merged):,}")
    print(f"     Unique drugs : {merged['drug_name'].nunique():,}")
    print(f"     Unique genes : {merged['gene'].nunique():,}")
    print(f"     Sources      : {sorted(sources)}")
    print()

    if "dgidb" in sources:
        _ok("merged DB includes 'dgidb'")
    else:
        print("  [INFO] 'dgidb' not in merged sources "
              "(place dgidb_interactions.tsv in data/drug_databases/ to enable)")

    return merged


# ══════════════════════════════════════════════════════════════════════════════
# CHECK 3 — rank_drugs smoke test
# ══════════════════════════════════════════════════════════════════════════════

def check_ranking(lincs_df: pd.DataFrame) -> bool:
    """
    Build a synthetic DEG table and signature whose genes are sampled directly
    from the LINCS data (guaranteeing overlap), then run rank_drugs with
    n_permutations=0 on a small drug subset.

    Returns True on success, False on failure.
    """
    # ── Sample genes from LINCS to guarantee overlap ──────────────────────────
    # Use genes that appear across the most drugs for maximum overlap coverage.
    gene_counts = lincs_df.groupby("gene")["drug_name"].nunique()
    gene_counts = gene_counts.sort_values(ascending=False)

    top_genes = gene_counts.head(20).index.tolist()

    if len(top_genes) < 4:
        _fail("enough LINCS genes for synthetic DEG",
              f"only {len(top_genes)} genes with multi-drug coverage")
        return False

    # Split: first half upregulated, second half downregulated
    mid      = len(top_genes) // 2
    up_genes = top_genes[:mid]
    dn_genes = top_genes[mid:]

    rng           = np.random.default_rng(42)
    all_sig_genes = up_genes + dn_genes
    log2fc_values = np.concatenate([
        rng.uniform( 1.5,  4.0, len(up_genes)),
        rng.uniform(-4.0, -1.5, len(dn_genes)),
    ])

    deg_table = pd.DataFrame({
        "gene":    all_sig_genes,
        "log2fc":  log2fc_values,
        "p_adj":   np.full(len(all_sig_genes), 0.001),
        "p_value": np.full(len(all_sig_genes), 0.001),
    })

    signature = GeneSignature(
        upregulated   = up_genes,
        downregulated = dn_genes,
    )

    # ── Select LINCS drugs that cover signature genes ─────────────────────────
    sig_gene_set = set(all_sig_genes)
    hits_sig     = lincs_df[lincs_df["gene"].isin(sig_gene_set)]

    if hits_sig.empty:
        _fail("LINCS drugs overlap signature genes",
              "no LINCS rows match sampled signature genes")
        return False

    # Top 8 drugs by signature-gene coverage
    drug_coverage  = (
        hits_sig.groupby("drug_name")["gene"].nunique()
                .sort_values(ascending=False)
                .head(8)
    )
    selected_drugs = drug_coverage.index.tolist()
    drug_subset    = lincs_df[lincs_df["drug_name"].isin(selected_drugs)].copy()

    print()
    print("  ── Synthetic DEG ────────────────────────────────────")
    print(f"     Signature genes  : {len(all_sig_genes)}"
          f"  ({len(up_genes)} up, {len(dn_genes)} down)")
    print(f"     Sample up genes  : {up_genes[:3]}")
    print(f"     Sample dn genes  : {dn_genes[:3]}")
    print(f"     LINCS drugs used : {len(selected_drugs)}")
    print(f"     Drug rows passed : {len(drug_subset):,}")
    print()

    # ── Run rank_drugs ────────────────────────────────────────────────────────
    try:
        with _quiet():
            result = rank_drugs(
                drug_signatures = drug_subset,
                signature       = signature,
                deg_table       = deg_table,
                n_permutations  = 0,
                min_overlap     = 1,
                use_gsea        = True,
                min_gene_set    = 2,
            )
    except Exception as exc:
        _fail("rank_drugs ran without error", str(exc))
        return False

    if result is None or result.empty:
        _fail("rank_drugs returned results", "result is empty")
        return False

    has_wcs = result["wcs"].notna().any()
    has_rev = (
        "reversal_score" in result.columns
        and result["reversal_score"].notna().any()
    )

    if not (has_wcs or has_rev):
        _fail("at least one drug has a valid score",
              "all wcs and reversal_score values are NaN")
        return False

    _ok("rank_drugs ran without error")
    _ok("result DataFrame is non-empty", f"{len(result)} drug(s) ranked")
    _ok("at least one drug has a valid score")

    # Print top results
    show_cols = ["rank", "drug_name", "wcs", "n_overlap"]
    if "reversal_score" in result.columns:
        show_cols.insert(3, "reversal_score")

    print()
    print("  ── Top-ranked drugs (smoke test subset) ─────────────")
    for _, row in result[show_cols].head(5).iterrows():
        parts = [
            f"rank={int(row['rank'])}",
            f"drug={row['drug_name']}",
            f"wcs={row['wcs']:+.3f}",
            f"overlap={int(row['n_overlap'])}",
        ]
        if "reversal_score" in row and pd.notna(row["reversal_score"]):
            parts.append(f"rev={row['reversal_score']:+.3f}")
        print(f"     {' | '.join(parts)}")
    print()

    return True


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print()
    print("=" * 52)
    print("  LINCS SMOKE TEST")
    print("=" * 52)

    failures: list[str] = []

    print("\n  [1/3] LINCS file load")
    print("  " + "-" * 48)
    lincs_df = check_lincs_load()
    if lincs_df is None:
        failures.append("LINCS load")

    print("  [2/3] Database merge")
    print("  " + "-" * 48)
    merged = check_db_merge()
    if merged is None:
        failures.append("DB merge")

    print("  [3/3] Ranking smoke test")
    print("  " + "-" * 48)
    if lincs_df is not None:
        ranking_ok = check_ranking(lincs_df)
        if not ranking_ok:
            failures.append("Ranking")
    else:
        print("  [SKIP] Ranking skipped (LINCS load failed)")
        failures.append("Ranking")

    print("=" * 52)
    if not failures:
        print("  [OK]   LINCS loaded")
        print("  [OK]   DB merge includes lincs")
        print("  [OK]   Ranking produced results")
        print()
        print("  [PASS] Integration successful")
    else:
        for f in failures:
            print(f"  [FAIL] {f}")
        print()
        print("  [FAIL] Integration check failed")
        print(f"         {len(failures)} check(s) did not pass — see above")
    print("=" * 52)
    print()

    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()