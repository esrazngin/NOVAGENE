"""
result_formatter.py
===================
Phase 1 output trustworthiness helpers for Novagen.

Provides two functions called from main.py after ranking:

  annotate_sources(ranked_drugs, drug_signatures)
      Adds per-source boolean columns (source_lincs, source_dgidb, ...) and
      gene-count columns (n_genes_lincs, n_genes_dgidb, ...) to the ranked
      DataFrame so users can see which databases drove each drug's score.

  write_ranked_csv(ranked_drugs, out_path, diagnostics, deg_table, cancer_type,
                   deg_method)
      Writes the ranked CSV with a machine-readable comment header that
      documents dataset quality.  Parseable with pd.read_csv(comment="#").

Neither function modifies the pipeline or scoring logic.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from dataset_diagnostics import DatasetDiagnostics


# ==============================================================================
# Source breakdown annotation
# ==============================================================================

# All known source names (lower-case, partial match)
_KNOWN_SOURCES = {
    "lincs":    ("source_lincs",   "n_genes_lincs"),
    "dgidb":    ("source_dgidb",   "n_genes_dgidb"),
    "chembl":   ("source_chembl",  "n_genes_chembl"),
    "drugbank": ("source_drugbank","n_genes_drugbank"),
    "pharmgkb": ("source_pharmgkb","n_genes_pharmgkb"),
    "curated":  ("source_curated", "n_genes_curated"),
}


def annotate_sources(
    ranked_drugs:    pd.DataFrame,
    drug_signatures: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add per-source boolean and gene-count columns to the ranked drugs DataFrame.

    For each known source (lincs, dgidb, chembl, drugbank, pharmgkb, curated):
      source_<name>  : True/False — does this source cover the drug at all?
      n_genes_<name> : int — how many unique genes from this source contributed?

    The drug_signatures DataFrame must have columns [drug_name, gene, source].
    These are the unified-schema columns already present after load_all_databases().

    This lets a user immediately see:
      "Tamoxifen has source_lincs=True (n=47), source_dgidb=True (n=12),
       source_chembl=False — LINCS is driving this result."
    """
    if "source" not in drug_signatures.columns:
        return ranked_drugs  # nothing to annotate

    ranked = ranked_drugs.copy()
    drug_names = set(ranked["drug_name"])

    # Pre-group: drug_name → list of (gene, source)
    sub = drug_signatures[drug_signatures["drug_name"].isin(drug_names)][
        ["drug_name", "gene", "source"]
    ].copy()
    sub["source_lower"] = sub["source"].str.lower().fillna("")

    for src_key, (bool_col, count_col) in _KNOWN_SOURCES.items():
        # Match rows belonging to this source (partial match handles lincs_api etc.)
        src_mask  = sub["source_lower"].str.contains(src_key, regex=False)
        src_sub   = sub[src_mask]

        if src_sub.empty:
            ranked[bool_col]  = False
            ranked[count_col] = 0
            continue

        # Aggregate per drug
        present = src_sub.groupby("drug_name")["gene"].nunique().reset_index()
        present.columns = ["drug_name", count_col]
        present[bool_col] = True

        ranked = ranked.merge(present, on="drug_name", how="left")
        ranked[bool_col]  = ranked[bool_col].fillna(False).astype(bool)
        ranked[count_col] = ranked[count_col].fillna(0).astype(int)

    return ranked


# ==============================================================================
# CSV writer with quality header
# ==============================================================================

def write_ranked_csv(
    ranked_drugs: pd.DataFrame,
    out_path:     str | Path,
    diagnostics:  "DatasetDiagnostics | None" = None,
    deg_table:    pd.DataFrame | None = None,
    cancer_type:  str = "unknown",
    deg_method:   str = "unknown",
) -> None:
    """
    Write the ranked drug list to CSV with a machine-readable comment header.

    The header documents dataset quality so any reader of the file — human or
    tool — immediately knows the reliability context.  Comment lines begin with
    '#' so pd.read_csv(path, comment='#') loads cleanly without the header.

    Format example:
        # NOVAGEN RESULT FILE
        # cancer_type: BRCA (TCGA)
        # deg_method: edger
        # signal_tier: MEDIUM
        # n_tumor: 45
        # n_normal: 12
        # n_sig_genes: 234
        # dataset_warnings: 0
        # WARNING: n_tumor < 20 — results may be underpowered
        # confidence_summary: STRONG=3  MODERATE=12  WEAK=41  FLAG=7
        rank,drug_name,reversal_score,...
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Compute n_sig_genes from DEG table ────────────────────────────────────
    n_sig_genes = 0
    if deg_table is not None and "p_adj" in deg_table.columns:
        n_sig_genes = int((deg_table["p_adj"] < 0.05).sum())

    # ── Signal tier ────────────────────────────────────────────────────────────
    signal_tier = _compute_signal_tier(diagnostics, n_sig_genes)

    # ── Header lines ──────────────────────────────────────────────────────────
    n_tumor  = getattr(diagnostics, "tumor_samples",  "unknown") if diagnostics else "unknown"
    n_normal = getattr(diagnostics, "normal_samples", "unknown") if diagnostics else "unknown"
    n_warns  = len(getattr(diagnostics, "warnings", [])) if diagnostics else 0

    tier_counts = ranked_drugs.get("confidence_tier", pd.Series(dtype=str)).value_counts()
    tier_str    = "  ".join(
        f"{t}={tier_counts.get(t, 0)}"
        for t in ("STRONG", "MODERATE", "WEAK", "FLAG")
    )

    header_lines = [
        "# NOVAGEN RESULT FILE",
        f"# cancer_type: {cancer_type}",
        f"# deg_method: {deg_method}",
        f"# signal_tier: {signal_tier}",
        f"# n_tumor: {n_tumor}",
        f"# n_normal: {n_normal}",
        f"# n_sig_genes: {n_sig_genes}",
        f"# dataset_warnings: {n_warns}",
        f"# confidence_summary: {tier_str}",
    ]

    # ── Inline warnings for underpowered datasets ─────────────────────────────
    if isinstance(n_tumor, int) and n_tumor < 10:
        header_lines.append(
            f"# WARNING: n_tumor={n_tumor} — UNDERPOWERED (recommend >= 10). "
            "Treat all results as exploratory."
        )
    if isinstance(n_normal, int) and n_normal < 5:
        header_lines.append(
            f"# WARNING: n_normal={n_normal} — UNDERPOWERED (recommend >= 5). "
            "Treat all results as exploratory."
        )
    if n_sig_genes < 30 and n_sig_genes > 0:
        header_lines.append(
            f"# WARNING: only {n_sig_genes} significant DEGs — weak disease signal. "
            "Rankings may not reflect true biology."
        )
    if signal_tier == "MINIMAL":
        header_lines.append(
            "# WARNING: MINIMAL SIGNAL — dataset does not meet minimum quality "
            "thresholds. Results are unreliable and should not be acted upon."
        )

    if diagnostics and diagnostics.warnings:
        for w in diagnostics.warnings:
            header_lines.append(f"# DIAG_WARNING: {w}")

    # ── Write ─────────────────────────────────────────────────────────────────
    with open(out_path, "w", encoding="utf-8") as fh:
        for line in header_lines:
            fh.write(line + "\n")

    ranked_drugs.to_csv(out_path, mode="a", index=False)

    print(f"\n[output] Ranked drugs saved → {out_path}")
    print(f"[output] Signal tier: {signal_tier}  |  "
          f"n_tumor={n_tumor}  n_normal={n_normal}  "
          f"n_sig_genes={n_sig_genes}")
    print(f"[output] Confidence: {tier_str}")
    if signal_tier in ("LOW", "MINIMAL"):
        print(f"[output] ⚠  {signal_tier} SIGNAL — results require careful interpretation.")


def _compute_signal_tier(
    diagnostics:  "DatasetDiagnostics | None",
    n_sig_genes:  int,
) -> str:
    """
    Classify the dataset quality into one of four signal tiers.

      HIGH    : n_tumor >= 20, n_normal >= 10, n_sig_genes >= 100
      MEDIUM  : n_tumor >= 10, n_normal >= 5,  n_sig_genes >= 30
      LOW     : n_tumor >= 5,  n_normal >= 3,  n_sig_genes >= 10
      MINIMAL : below LOW thresholds

    If diagnostics is unavailable, returns "UNKNOWN".
    """
    if diagnostics is None:
        return "UNKNOWN"

    n_t = getattr(diagnostics, "tumor_samples",  0)
    n_n = getattr(diagnostics, "normal_samples", 0)

    if n_t >= 20 and n_n >= 10 and n_sig_genes >= 100:
        return "HIGH"
    if n_t >= 10 and n_n >= 5  and n_sig_genes >= 30:
        return "MEDIUM"
    if n_t >= 5  and n_n >= 3  and n_sig_genes >= 10:
        return "LOW"
    return "MINIMAL"