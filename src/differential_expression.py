"""
differential_expression.py
===========================
Performs differential gene expression (DGE) analysis between tumor and
normal samples using:
  - Log2 Fold Change  (tumor mean / normal mean, pseudocount-stabilised)
  - Welch's independent t-test (unequal variance)
  - Benjamini–Hochberg FDR correction
"""
from __future__ import annotations
class DEGMethodError(Exception):
    """Raised when DEG method fails"""
    pass


class InsufficientSamplesError(Exception):
    """Raised when sample size is too small"""
    pass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import false_discovery_control   # scipy >= 1.11


# ── Public API ────────────────────────────────────────────────────────────────

def run_differential_expression(
    expression: pd.DataFrame,
    metadata: pd.DataFrame,
    pseudocount: float = 1.0,
    log2_base: bool = True,
) -> pd.DataFrame:
    """
    Compute DGE statistics for every gene.

    Parameters
    ----------
    expression  : genes × samples DataFrame (raw or normalised counts)
    metadata    : sample-indexed DataFrame with column 'sample_type'
    pseudocount : added before log-transformation to avoid log(0)
    log2_base   : if True apply log2(x + pseudocount) before fold-change

    Returns
    -------
    pd.DataFrame with columns:
        gene, log2fc, mean_tumor, mean_normal,
        t_stat, p_value, p_adj (BH-FDR), neg_log10_p
    sorted by log2fc descending.
    """
    tumor_ids, normal_ids = _split_samples(expression, metadata)

    tumor_expr  = expression[tumor_ids]
    normal_expr = expression[normal_ids]

    print(f"[diff_expr] Running DGE: "
          f"{len(tumor_ids)} tumor vs {len(normal_ids)} normal samples, "
          f"{len(expression)} genes …")

    if log2_base:
        tumor_expr  = np.log2(tumor_expr  + pseudocount)
        normal_expr = np.log2(normal_expr + pseudocount)

    mean_tumor  = tumor_expr.mean(axis=1)
    mean_normal = normal_expr.mean(axis=1)

    log2fc = _compute_log2fc(mean_tumor, mean_normal, log2_base=log2_base)

    t_stats, p_values = _compute_ttest(tumor_expr, normal_expr)

    p_adj = _bh_correction(p_values)

    results = pd.DataFrame({
        "gene":        expression.index,
        "log2fc":      log2fc.values,
        "mean_tumor":  mean_tumor.values,
        "mean_normal": mean_normal.values,
        "t_stat":      t_stats,
        "p_value":     p_values,
        "p_adj":       p_adj,
    })
    results["neg_log10_p"] = -np.log10(results["p_value"].clip(lower=1e-300))
    results = results.sort_values("log2fc", ascending=False).reset_index(drop=True)

    sig = (results["p_adj"] < 0.05).sum()
    print(f"[diff_expr] Done. {sig} genes pass FDR < 0.05.")
    return results


# ── Internal helpers ──────────────────────────────────────────────────────────

def _split_samples(
    expression: pd.DataFrame,
    metadata: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Return (tumor_sample_ids, normal_sample_ids) present in expression."""
    common = expression.columns.intersection(metadata.index)
    if len(common) == 0:
        raise ValueError(
            "No overlap between expression matrix columns and metadata index. "
            "Check that sample IDs match."
        )

    meta_common = metadata.loc[common]
    tumor_ids  = meta_common[meta_common["sample_type"] == "tumor"].index.tolist()
    normal_ids = meta_common[meta_common["sample_type"] == "normal"].index.tolist()

    if not tumor_ids:
        raise ValueError("No tumor samples found after matching with expression matrix.")
    if not normal_ids:
        raise ValueError("No normal samples found after matching with expression matrix.")

    return tumor_ids, normal_ids


def _compute_log2fc(
    mean_tumor: pd.Series,
    mean_normal: pd.Series,
    log2_base: bool,
) -> pd.Series:
    """
    If data is already log2-transformed: log2fc = mean_tumor - mean_normal.
    Otherwise:                           log2fc = log2(mean_tumor / mean_normal).
    """
    if log2_base:
        return mean_tumor - mean_normal
    else:
        return np.log2((mean_tumor + 1) / (mean_normal + 1))


def _compute_ttest(
    tumor: pd.DataFrame,
    normal: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Welch's t-test (gene-wise)."""
    t_stats  = np.empty(len(tumor))
    p_values = np.empty(len(tumor))

    for i, gene in enumerate(tumor.index):
        t, p = stats.ttest_ind(
            tumor.loc[gene].values,
            normal.loc[gene].values,
            equal_var=False,   # Welch
            nan_policy="omit",
        )
        t_stats[i]  = t  if np.isfinite(t) else 0.0
        p_values[i] = p  if np.isfinite(p) else 1.0

    return t_stats, p_values


def _bh_correction(p_values: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg FDR correction."""
    try:
        # scipy >= 1.11
        return false_discovery_control(p_values, method="bh")
    except AttributeError:
        # Manual BH for older scipy
        n = len(p_values)
        order  = np.argsort(p_values)
        ranked = np.empty(n)
        ranked[order] = np.arange(1, n + 1)
        adjusted = p_values * n / ranked
        # Make monotone
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
        return np.clip(adjusted, 0, 1)