"""
signature_extraction.py
=======================
Extracts the disease gene signature from DGE results:
  - Top N upregulated genes   (highest positive log2FC, optionally filtered by FDR)
  - Top N downregulated genes (most negative log2FC, optionally filtered by FDR)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


# ── Data container ─────────────────────────────────────────────────────────────

@dataclass
class GeneSignature:
    """Holds the extracted disease gene signature."""
    upregulated:   list[str] = field(default_factory=list)
    downregulated: list[str] = field(default_factory=list)

    # ── Convenience ───────────────────────────────────────────────────────────

    @property
    def all_genes(self) -> set[str]:
        return set(self.upregulated) | set(self.downregulated)

    def summary(self) -> str:
        return (
            f"Gene signature: "
            f"{len(self.upregulated)} upregulated, "
            f"{len(self.downregulated)} downregulated "
            f"({len(self.all_genes)} unique genes total)"
        )


# ── Public API ────────────────────────────────────────────────────────────────

def extract_signature(
    deg_table: pd.DataFrame,
    top_n: int = 100,
    fdr_threshold: float | None = 0.05,
    log2fc_threshold: float = 0.0,
) -> GeneSignature:
    """
    Extract the top upregulated and downregulated genes.

    Parameters
    ----------
    deg_table       : output of differential_expression.run_differential_expression()
    top_n           : number of genes to select in each direction
    fdr_threshold   : if set, only consider genes with p_adj < threshold;
                      pass None to skip FDR filtering (useful for small datasets)
    log2fc_threshold: minimum |log2fc| to be considered; default 0 (no cutoff)

    Returns
    -------
    GeneSignature
    """
    _validate_deg_table(deg_table)

    df = deg_table.copy()

    # Optional FDR filter
    if fdr_threshold is not None:
        before = len(df)
        df = df[df["p_adj"] < fdr_threshold]
        after  = len(df)
        print(f"[sig_extract] FDR filter (< {fdr_threshold}): "
              f"{before} → {after} genes retained")

    # Absolute log2FC filter
    if log2fc_threshold > 0:
        df = df[df["log2fc"].abs() >= log2fc_threshold]

    up_df   = df[df["log2fc"] > 0].nlargest(top_n,  "log2fc")
    down_df = df[df["log2fc"] < 0].nsmallest(top_n, "log2fc")

    sig = GeneSignature(
        upregulated   = up_df["gene"].tolist(),
        downregulated = down_df["gene"].tolist(),
    )

    print(f"[sig_extract] {sig.summary()}")
    return sig


# ── Helpers ───────────────────────────────────────────────────────────────────

def _validate_deg_table(df: pd.DataFrame) -> None:
    required = {"gene", "log2fc", "p_adj"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(
            f"DEG table is missing required column(s): {missing}. "
            f"Found: {list(df.columns)}"
        )
    if df.empty:
        raise ValueError("DEG table is empty — nothing to extract from.")