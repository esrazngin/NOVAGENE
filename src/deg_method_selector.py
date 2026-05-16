"""
deg_method_selector.py
======================
Novagen — Automatic DEG Method Selection Engine

Uses the output of dataset_diagnostics.DatasetDiagnostics to choose the
most appropriate differential expression method.

Scientific rationale
--------------------
The decision follows the published recommendations from the DESeq2, edgeR, and
limma papers, as well as systematic benchmark studies (Soneson & Delorenzi 2013;
Schurch et al. 2016; Costa-Silva et al. 2017):

  DESeq2      Best overall for raw RNA-seq counts with moderate sample sizes
              (N ≥ 6 per group). Uses a negative binomial model with
              empirical Bayes shrinkage of dispersion estimates.

  edgeR       Preferred for very small sample sizes (N < 6 per group) because
              its tagwise dispersion estimation is more stable with few
              replicates. Also preferred for very large datasets (N > 50 per
              group) due to faster computation.

  limma-trend Appropriate when data is already normalised (log-CPM, TPM,
              RPKM, microarray intensities) or contains non-integer/negative
              values. Uses a linear model with an empirical Bayes moderated
              t-statistic and a mean-variance trend correction.

  python      Built-in fallback (log2FC + Welch t-test + BH-FDR). No R
              required. Lower statistical power than the R methods;
              recommended only for quick prototyping.

Rule priority (highest → lowest)
---------------------------------
  1. Negative values           → limma_trend  (cannot be counts)
  2. Non-integer / normalized  → limma_trend
  3. Raw counts + N < 6        → edgeR        (small-sample robustness)
  4. Raw counts + N > 50       → edgeR        (computational speed)
  5. Raw counts + moderate N   → deseq2       (gold standard)
  6. Ambiguous data type       → deseq2       (conservative default)

Public API
----------
  select_method(diagnostics)  →  MethodSelection
  MethodSelection.to_dict()   →  dict
  MethodSelection.print_report()
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from dataset_diagnostics import DatasetDiagnostics

# ── Types ─────────────────────────────────────────────────────────────────────
SupportedMethod = Literal["deseq2", "edger", "limma_trend", "python"]

# Mirrors the thresholds defined in dataset_diagnostics for clarity
_SMALL_N_THRESHOLD = 6    # per-group N below which edgeR is preferred
_LARGE_N_THRESHOLD = 50   # total N above which edgeR is preferred for speed


# ══════════════════════════════════════════════════════════════════════════════
# Result container
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class MethodSelection:
    """
    Result of the automatic DEG method selection.

    Attributes
    ----------
    selected_method : the recommended DEG engine
    reason          : plain-English justification (for logging / LLM context)
    confidence      : "high" | "medium" | "low"
    rules_applied   : ordered list of rule names that fired
    caveats         : list of any caveats the user should know
    fallback_method : alternative if primary is unavailable (e.g. R not installed)
    """
    selected_method: SupportedMethod
    reason:          str
    confidence:      Literal["high", "medium", "low"]
    rules_applied:   list[str]
    caveats:         list[str]
    fallback_method: SupportedMethod = "python"

    def to_dict(self) -> dict:
        return asdict(self)

    def print_report(self) -> None:
        _print_selection_report(self)


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

def select_method(diagnostics: DatasetDiagnostics) -> MethodSelection:
    """
    Apply the scientific decision rules and return a MethodSelection.

    Parameters
    ----------
    diagnostics : DatasetDiagnostics from dataset_diagnostics.run_diagnostics()

    Returns
    -------
    MethodSelection
    """
    d              = diagnostics
    rules_applied: list[str] = []
    caveats:       list[str] = []

    min_group_n = min(d.tumor_samples, d.normal_samples)
    total_n     = d.n_samples

    # ── Rule 1: Negative values → cannot be raw counts ────────────────────────
    if d.has_negative_values:
        rules_applied.append("negative_values_detected")
        caveats.append(
            "Negative expression values detected. Raw count methods (DESeq2, edgeR) "
            "require non-negative integers. limma-trend handles arbitrary real values."
        )
        return MethodSelection(
            selected_method = "limma_trend",
            reason          = (
                "Negative expression values are present in the dataset. "
                "Raw count-based methods (DESeq2, edgeR) require non-negative "
                "integers and cannot be applied. limma-trend operates on arbitrary "
                "real-valued expression data and is therefore the only valid choice."
            ),
            confidence      = "high",
            rules_applied   = rules_applied,
            caveats         = caveats,
            fallback_method = "python",
        )

    # ── Rule 2: Non-integer or known normalised data → limma-trend ─────────────
    if d.data_type in ("log_normalized", "normalized_nonneg") or not d.all_integers:
        rules_applied.append("non_integer_or_normalized_data")
        if d.data_type == "normalized_nonneg":
            caveats.append(
                "Data appears to be non-log-normalised (e.g. TPM/FPKM). "
                "Consider log2-transforming before limma-trend for better "
                "mean-variance stabilisation."
            )
        return MethodSelection(
            selected_method = "limma_trend",
            reason          = (
                f"Data type detected as '{d.data_type}' with "
                f"{(1 - d.integer_fraction)*100:.1f}% non-integer values "
                f"(max = {d.max_expression:.2f}). "
                "DESeq2 and edgeR require raw integer counts. limma-trend is designed "
                "for log-normalised or continuous expression data and applies a "
                "mean-variance trend correction via eBayes."
            ),
            confidence      = "high",
            rules_applied   = rules_applied,
            caveats         = caveats,
            fallback_method = "python",
        )

    # ── From here, data is raw integer counts ─────────────────────────────────
    rules_applied.append("raw_integer_counts_confirmed")

    # ── Rule 3: Very small sample size → edgeR ────────────────────────────────
    if min_group_n < _SMALL_N_THRESHOLD:
        rules_applied.append(f"small_sample_size_n={min_group_n}")
        caveats.append(
            f"Only {min_group_n} sample(s) in the smallest group. "
            "With very few replicates DESeq2's empirical Bayes dispersion "
            "shrinkage is less effective. edgeR's tagwise dispersion with "
            "robust estimation handles this better."
        )
        if min_group_n < 3:
            caveats.append(
                f"WARNING: {min_group_n} replicate(s) is critically low. "
                "Statistical power will be very limited regardless of method. "
                "Results should be treated as exploratory only."
            )
        return MethodSelection(
            selected_method = "edger",
            reason          = (
                f"Raw RNA-seq counts confirmed (integer fraction = "
                f"{d.integer_fraction*100:.1f}%). "
                f"Minimum group size is {min_group_n} (< {_SMALL_N_THRESHOLD}). "
                "edgeR is recommended for small sample sizes because its tagwise "
                "dispersion estimation with robust priors is more stable than "
                "DESeq2's when replicates are very few."
            ),
            confidence      = "high" if min_group_n >= 3 else "medium",
            rules_applied   = rules_applied,
            caveats         = caveats,
            fallback_method = "python",
        )

    # ── Rule 4: Very large dataset → edgeR for speed ──────────────────────────
    if total_n > _LARGE_N_THRESHOLD:
        rules_applied.append(f"large_dataset_n={total_n}")
        caveats.append(
            f"DESeq2 would also be statistically valid here (N = {total_n}), "
            "but edgeR's quasi-likelihood F-test is substantially faster at scale."
        )
        return MethodSelection(
            selected_method = "edger",
            reason          = (
                f"Raw RNA-seq counts confirmed. Total sample size is {total_n} "
                f"(> {_LARGE_N_THRESHOLD} threshold). "
                "edgeR's quasi-likelihood F-test provides equivalent statistical "
                "rigor to DESeq2 while being significantly faster for large "
                "datasets. TMM normalisation is applied automatically."
            ),
            confidence      = "high",
            rules_applied   = rules_applied,
            caveats         = caveats,
            fallback_method = "python",
        )

    # ── Rule 5: Raw counts + moderate sample size → DESeq2 (gold standard) ────
    rules_applied.append(f"moderate_sample_size_n={min_group_n}")

    # Enrich reason with dataset-specific context
    size_context = (
        f"{min_group_n} samples per group"
        if d.tumor_samples == d.normal_samples
        else f"{d.tumor_samples} tumor / {d.normal_samples} normal samples"
    )

    return MethodSelection(
        selected_method = "deseq2",
        reason          = (
            f"Raw RNA-seq counts confirmed (integer fraction = "
            f"{d.integer_fraction*100:.1f}%, max value = {d.max_expression:,.0f}). "
            f"Dataset has {size_context}, which is in the optimal range for DESeq2. "
            "DESeq2 uses a negative binomial model with empirical Bayes shrinkage "
            "of gene-wise dispersion estimates, making it the most statistically "
            "robust method for bulk RNA-seq count data at this sample size. "
            "lfcShrink (ashr) will be applied to stabilise log2 fold-change estimates."
        ),
        confidence      = "high",
        rules_applied   = rules_applied,
        caveats         = caveats,
        fallback_method = "python",
    )


# ══════════════════════════════════════════════════════════════════════════════
# Terminal report renderer
# ══════════════════════════════════════════════════════════════════════════════

def _print_selection_report(s: MethodSelection) -> None:
    import textwrap

    w    = 64
    bar  = "═" * w
    thin = "─" * w

    method_display = {
        "deseq2":      "DESeq2         (negative binomial, lfcShrink)",
        "edger":       "edgeR          (quasi-likelihood F-test, TMM norm.)",
        "limma_trend": "limma-trend    (linear model, eBayes, trend correction)",
        "python":      "Python built-in (log2FC + Welch t-test + BH-FDR)",
    }.get(s.selected_method, s.selected_method)

    confidence_badge = {
        "high":   "HIGH   ✓",
        "medium": "MEDIUM ·",
        "low":    "LOW    ⚠",
    }.get(s.confidence, s.confidence)

    print(f"\n{bar}")
    print(f"  NOVAGEN — AUTOMATIC DEG METHOD SELECTION")
    print(bar)

    print(f"\n  SELECTED METHOD")
    print(thin)
    print(f"  ▶  {method_display}")
    print(f"  ·  Confidence    : {confidence_badge}")
    print(f"  ·  Fallback      : {s.fallback_method}  (if R unavailable)")

    print(f"\n  SCIENTIFIC RATIONALE")
    print(thin)
    wrapped = textwrap.fill(
        s.reason, width=w - 4,
        initial_indent="  ",
        subsequent_indent="  "
    )
    print(wrapped)

    if s.rules_applied:
        print(f"\n  RULES APPLIED")
        print(thin)
        for rule in s.rules_applied:
            print(f"  ·  {rule}")

    if s.caveats:
        print(f"\n  CAVEATS")
        print(thin)
        for caveat in s.caveats:
            wrapped_c = textwrap.fill(
                caveat, width=w - 6,
                initial_indent="  ⚠  ",
                subsequent_indent="     "
            )
            print(wrapped_c)

    print(f"\n{bar}\n")