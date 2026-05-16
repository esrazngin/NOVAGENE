"""
dataset_diagnostics.py
======================
Novagen — Dataset Diagnostics Engine

Analyses an expression matrix and metadata file *before* DEG analysis to
characterise the dataset and inform automatic method selection.

What it detects
---------------
  - Sample group sizes (tumor vs normal)
  - Total sample count
  - Data type: raw_counts | log_normalized | normalized_nonneg | ambiguous
  - Whether all values are integers (key for DESeq2 / edgeR eligibility)
  - Presence and extent of missing / NaN values
  - Per-gene and global summary statistics
  - Library size distribution (for count-based data)
  - Dynamic range (useful for detecting log-scale data)
  - Negative-value presence (rules out raw counts entirely)

Public API
----------
  run_diagnostics(expression, metadata)  →  DatasetDiagnostics
  DatasetDiagnostics.to_dict()           →  dict  (JSON-serialisable)
  DatasetDiagnostics.print_report()      →  terminal report

Returns a typed dataclass rather than a bare dict so callers get IDE
auto-complete and the dict output is still available via .to_dict().
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
import pandas as pd


# ══════════════════════════════════════════════════════════════════════════════
# Types & constants
# ══════════════════════════════════════════════════════════════════════════════

DataType = Literal["raw_counts", "log_normalized", "normalized_nonneg", "ambiguous"]

# Heuristic thresholds — tuned against real TCGA and GEO datasets
_MAX_LOG_SCALE_VALUE      = 25.0   # log2(CPM) rarely exceeds ~20; raw counts do
_MIN_INTEGER_FRACTION     = 0.95   # ≥95 % integer values → treat as counts
_MAX_LOG_MEAN_FOR_LOG     = 15.0   # mean > 15 on apparent floats → likely raw
_LARGE_SAMPLE_THRESHOLD   = 50     # total N where edgeR is preferred for speed
_SMALL_SAMPLE_THRESHOLD   = 6      # per-group N below which edgeR is preferred


# ══════════════════════════════════════════════════════════════════════════════
# Result container
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class DatasetDiagnostics:
    """
    Structured result of the dataset diagnostics pass.

    All numeric fields are plain Python floats / ints so the object
    is fully JSON-serialisable via .to_dict().
    """

    # ── Sample composition ────────────────────────────────────────────────────
    n_samples:       int   = 0
    tumor_samples:   int   = 0
    normal_samples:  int   = 0
    n_genes:         int   = 0

    # ── Data-type classification ──────────────────────────────────────────────
    data_type:          DataType = "ambiguous"
    all_integers:       bool     = False
    has_negative_values: bool    = False
    integer_fraction:   float   = 0.0   # fraction of cells that are whole numbers

    # ── Missing data ──────────────────────────────────────────────────────────
    has_missing_values:  bool  = False
    missing_value_count: int   = 0
    missing_value_pct:   float = 0.0    # percentage of total cells

    # ── Global expression statistics ──────────────────────────────────────────
    mean_expression:     float = 0.0
    median_expression:   float = 0.0
    variance:            float = 0.0
    std_expression:      float = 0.0
    min_expression:      float = 0.0
    max_expression:      float = 0.0
    dynamic_range:       float = 0.0    # max - min (on original scale)

    # ── Library size (relevant for count data) ────────────────────────────────
    mean_library_size:   float = 0.0
    min_library_size:    float = 0.0
    max_library_size:    float = 0.0
    library_size_cv:     float = 0.0    # coefficient of variation

    # ── Per-group mean expression ─────────────────────────────────────────────
    mean_expression_tumor:  float = 0.0
    mean_expression_normal: float = 0.0

    # ── Zero-inflation (common in scRNA-seq; low in bulk) ─────────────────────
    zero_fraction: float = 0.0          # fraction of matrix that is exactly 0

    # ── Warnings generated during diagnostics ─────────────────────────────────
    warnings: list[str] = field(default_factory=list)

    # ─────────────────────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        """Return a plain JSON-serialisable dict."""
        return asdict(self)

    def print_report(self) -> None:
        """Pretty-print the full diagnostics report to stdout."""
        _print_report(self)


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

def run_diagnostics(
    expression: pd.DataFrame,
    metadata:   pd.DataFrame,
) -> DatasetDiagnostics:
    """
    Analyse the expression matrix and metadata and return a DatasetDiagnostics.

    Parameters
    ----------
    expression : genes × samples DataFrame (output of load_expression_matrix)
    metadata   : sample-indexed DataFrame with column 'sample_type'
                 (output of load_metadata)

    Returns
    -------
    DatasetDiagnostics
    """
    diag   = DatasetDiagnostics()
    warns: list[str] = []

    # ── 1. Sample composition ─────────────────────────────────────────────────
    common = expression.columns.intersection(metadata.index)
    meta   = metadata.loc[common]

    tumor_ids  = meta[meta["sample_type"] == "tumor"].index.tolist()
    normal_ids = meta[meta["sample_type"] == "normal"].index.tolist()

    diag.n_samples      = len(common)
    diag.tumor_samples  = len(tumor_ids)
    diag.normal_samples = len(normal_ids)
    diag.n_genes        = len(expression)

    if diag.tumor_samples == 0:
        warns.append("No tumor samples found in metadata.")
    if diag.normal_samples == 0:
        warns.append("No normal samples found in metadata.")
    if diag.tumor_samples != diag.normal_samples:
        warns.append(
            f"Unequal group sizes: {diag.tumor_samples} tumor vs "
            f"{diag.normal_samples} normal. Some methods assume balanced designs."
        )
    if min(diag.tumor_samples, diag.normal_samples) < _SMALL_SAMPLE_THRESHOLD:
        warns.append(
            f"Small group size detected (min = "
            f"{min(diag.tumor_samples, diag.normal_samples)} samples). "
            "DESeq2 dispersion estimates may be less reliable; edgeR may perform better."
        )

    # ── 2. Flatten values for global statistics ───────────────────────────────
    expr_common = expression[list(common)]
    flat = expr_common.values.flatten().astype(float)

    # ── 3. Missing values ─────────────────────────────────────────────────────
    n_missing = int(np.isnan(flat).sum())
    diag.has_missing_values  = n_missing > 0
    diag.missing_value_count = n_missing
    diag.missing_value_pct   = round(n_missing / len(flat) * 100, 4)

    if diag.has_missing_values:
        warns.append(
            f"{n_missing} missing values ({diag.missing_value_pct:.2f}% of cells). "
            "DESeq2 and edgeR require complete count matrices."
        )

    # Work with non-NaN values for stats
    valid = flat[~np.isnan(flat)]

    # ── 4. Negative values ────────────────────────────────────────────────────
    diag.has_negative_values = bool((valid < 0).any())
    if diag.has_negative_values:
        warns.append(
            "Negative values detected — this dataset cannot be raw counts. "
            "limma-trend will be used regardless of other heuristics."
        )

    # ── 5. Integer fraction ───────────────────────────────────────────────────
    int_fraction = float(np.mean(valid == np.floor(valid)))
    diag.integer_fraction = round(int_fraction, 4)
    diag.all_integers     = int_fraction >= _MIN_INTEGER_FRACTION

    # ── 6. Global summary statistics ─────────────────────────────────────────
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diag.mean_expression   = round(float(np.mean(valid)),   4)
        diag.median_expression = round(float(np.median(valid)), 4)
        diag.variance          = round(float(np.var(valid)),    4)
        diag.std_expression    = round(float(np.std(valid)),    4)
        diag.min_expression    = round(float(np.min(valid)),    4)
        diag.max_expression    = round(float(np.max(valid)),    4)
        diag.dynamic_range     = round(float(diag.max_expression - diag.min_expression), 4)

    # ── 7. Zero fraction ──────────────────────────────────────────────────────
    diag.zero_fraction = round(float(np.mean(valid == 0)), 4)
    if diag.zero_fraction > 0.5:
        warns.append(
            f"High zero fraction ({diag.zero_fraction*100:.1f}%) detected. "
            "Consider filtering low-count genes before DEG analysis."
        )

    # ── 8. Library sizes (column sums — meaningful for count data) ────────────
    lib_sizes = expr_common.sum(axis=0).values.astype(float)
    diag.mean_library_size = round(float(np.mean(lib_sizes)),   2)
    diag.min_library_size  = round(float(np.min(lib_sizes)),    2)
    diag.max_library_size  = round(float(np.max(lib_sizes)),    2)
    lib_cv = float(np.std(lib_sizes) / np.mean(lib_sizes)) if np.mean(lib_sizes) > 0 else 0.0
    diag.library_size_cv   = round(lib_cv, 4)

    if diag.library_size_cv > 0.5:
        warns.append(
            f"High library size variation (CV = {lib_cv:.2f}). "
            "Normalisation is critical; ensure DESeq2 or TMM is applied."
        )

    # ── 9. Per-group mean expression ──────────────────────────────────────────
    if tumor_ids:
        diag.mean_expression_tumor  = round(
            float(expr_common[tumor_ids].values.mean()), 4)
    if normal_ids:
        diag.mean_expression_normal = round(
            float(expr_common[normal_ids].values.mean()), 4)

    # ── 10. Data-type classification ──────────────────────────────────────────
    diag.data_type = _classify_data_type(diag, valid, warns)

    diag.warnings = warns
    return diag


# ══════════════════════════════════════════════════════════════════════════════
# Data-type classifier
# ══════════════════════════════════════════════════════════════════════════════

def _classify_data_type(
    diag:  DatasetDiagnostics,
    valid: np.ndarray,
    warns: list[str],
) -> DataType:
    """
    Classify the expression values into one of four categories.

    Decision tree
    -------------
    1. Any negatives                       → log_normalized  (could be log2 z-scores)
    2. All integers + max > _MAX_LOG_SCALE → raw_counts
    3. All integers + max ≤ _MAX_LOG_SCALE → ambiguous       (warn: looks quantised)
    4. Non-integer + max ≤ _MAX_LOG_SCALE  → log_normalized  (e.g. log2 CPM)
    5. Non-integer + max >  _MAX_LOG_SCALE → normalized_nonneg (TPM/RPKM/FPKM)
    6. Otherwise                           → ambiguous
    """
    max_val  = diag.max_expression
    is_int   = diag.all_integers
    has_neg  = diag.has_negative_values

    if has_neg:
        return "log_normalized"

    if is_int:
        if max_val > _MAX_LOG_SCALE_VALUE:
            return "raw_counts"
        else:
            # Integer values all ≤ 25 — unusually small for raw counts
            warns.append(
                f"All values are integers but max = {max_val:.1f} which is atypically "
                "low for raw RNA-seq counts. Verify that data is not pre-normalised."
            )
            return "ambiguous"

    # Non-integer values
    if max_val <= _MAX_LOG_SCALE_VALUE:
        return "log_normalized"

    if max_val > _MAX_LOG_SCALE_VALUE:
        # Large non-integer values → TPM / FPKM / CPM (not log-scale)
        return "normalized_nonneg"

    return "ambiguous"


# ══════════════════════════════════════════════════════════════════════════════
# Terminal report renderer
# ══════════════════════════════════════════════════════════════════════════════

def _print_report(d: DatasetDiagnostics) -> None:
    w    = 64
    bar  = "═" * w
    thin = "─" * w
    ok   = lambda s: f"  ✓  {s}"
    warn = lambda s: f"  ⚠  {s}"
    info = lambda s: f"  ·  {s}"

    # ── Data type badge ───────────────────────────────────────────────────────
    type_badge = {
        "raw_counts":        "RAW COUNTS       ✓ suitable for DESeq2 / edgeR",
        "log_normalized":    "LOG-NORMALIZED   → use limma-trend",
        "normalized_nonneg": "NORMALIZED       → consider limma-trend or log-transform",
        "ambiguous":         "AMBIGUOUS        ⚠ manual inspection recommended",
    }.get(d.data_type, d.data_type.upper())

    print(f"\n{bar}")
    print(f"  NOVAGEN — DATASET DIAGNOSTICS REPORT")
    print(bar)

    # ── Sample composition ────────────────────────────────────────────────────
    print(f"\n  SAMPLE COMPOSITION")
    print(thin)
    print(info(f"Total samples         : {d.n_samples}"))
    print(info(f"  Tumor               : {d.tumor_samples}"))
    print(info(f"  Normal              : {d.normal_samples}"))
    print(info(f"Genes in matrix       : {d.n_genes:,}"))

    # ── Data type ─────────────────────────────────────────────────────────────
    print(f"\n  DATA TYPE CLASSIFICATION")
    print(thin)
    print(info(f"Detected type         : {type_badge}"))
    print(info(f"All-integer values    : {d.all_integers}  "
               f"(integer fraction = {d.integer_fraction*100:.1f}%)"))
    print(info(f"Has negative values   : {d.has_negative_values}"))

    # ── Missing data ──────────────────────────────────────────────────────────
    print(f"\n  MISSING DATA")
    print(thin)
    if d.has_missing_values:
        print(warn(f"Missing values        : {d.missing_value_count:,} "
                   f"({d.missing_value_pct:.2f}% of cells)"))
    else:
        print(ok("No missing values"))

    # ── Summary statistics ────────────────────────────────────────────────────
    print(f"\n  EXPRESSION STATISTICS  (all samples, all genes)")
    print(thin)
    print(info(f"Mean                  : {d.mean_expression:,.4f}"))
    print(info(f"Median                : {d.median_expression:,.4f}"))
    print(info(f"Std deviation         : {d.std_expression:,.4f}"))
    print(info(f"Variance              : {d.variance:,.2f}"))
    print(info(f"Min / Max             : {d.min_expression:,.4f} / {d.max_expression:,.4f}"))
    print(info(f"Dynamic range         : {d.dynamic_range:,.2f}"))
    print(info(f"Zero fraction         : {d.zero_fraction*100:.1f}%"))

    # ── Per-group means ───────────────────────────────────────────────────────
    print(f"\n  PER-GROUP MEAN EXPRESSION")
    print(thin)
    print(info(f"Tumor mean            : {d.mean_expression_tumor:,.4f}"))
    print(info(f"Normal mean           : {d.mean_expression_normal:,.4f}"))

    # ── Library sizes ─────────────────────────────────────────────────────────
    print(f"\n  LIBRARY SIZE  (column sums)")
    print(thin)
    print(info(f"Mean library size     : {d.mean_library_size:,.1f}"))
    print(info(f"Min / Max             : {d.min_library_size:,.1f} / {d.max_library_size:,.1f}"))
    print(info(f"Coeff. of variation   : {d.library_size_cv:.3f}  "
               f"({'high — normalise carefully' if d.library_size_cv > 0.3 else 'acceptable'})"))

    # ── Warnings ─────────────────────────────────────────────────────────────
    if d.warnings:
        print(f"\n  WARNINGS  ({len(d.warnings)})")
        print(thin)
        for w_msg in d.warnings:
            import textwrap
            wrapped = textwrap.fill(
                w_msg, width=w - 6,
                initial_indent="  ⚠  ",
                subsequent_indent="     "
            )
            print(wrapped)
    else:
        print(f"\n{ok('No diagnostic warnings.')}")

    print(f"\n{bar}\n")