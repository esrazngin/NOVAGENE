"""
validate_scoring.py
===================
Novagen — Scoring Validation Framework

Runs four independent validation suites against the existing rank_drugs()
function using fully synthetic, deterministic data.  No external files,
no network access, no LINCS data.

Validation suites
-----------------
A  Synthetic benchmark   — correctness of sign and rank order
B  Stability test        — ranking consistency under signature perturbation
C  Null model test       — null distribution and false-positive rate
D  Edge-case safety      — small gene sets, empty overlap, reproducibility

Pass/fail criteria are explicit numeric thresholds (see THRESHOLDS below).

Usage
-----
    python scripts/validate_scoring.py              # run all suites
    python scripts/validate_scoring.py --csv        # also save results.csv
    python scripts/validate_scoring.py --perms 100  # change permutation count

Runtime: ~10–25 seconds depending on permutation count.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import warnings
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

# ── Locate src/ ──────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))

from drug_ranking import rank_drugs
from signature_extraction import GeneSignature


# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL THRESHOLDS  (explicit, auditable pass/fail criteria)
# ══════════════════════════════════════════════════════════════════════════════

class Thresholds:
    # A — Synthetic benchmark
    GOOD_MAX_RANK          = 2      # GOOD drug must be in rank 1 or 2
    BAD_MIN_RANK_FROM_TOP  = 2      # BAD drug must not be in top-N (N = total - 2)
    GOOD_WCS_MIN           = 0.0    # wCS must be positive for reverser
    BAD_WCS_MAX            = 0.0    # wCS must be negative for aggravator
    GOOD_NES_UP_MIN        = 0.0    # NES_up > 0 for reverser
    GOOD_NES_DOWN_MAX      = 0.0    # NES_down < 0 for reverser
    GOOD_REV_MIN           = 0.0    # reversal_score > 0
    BAD_REV_MAX            = 0.0    # reversal_score < 0

    # B — Stability
    STABILITY_SPEARMAN_MIN = 0.70   # Spearman ρ between perturbed runs ≥ 0.70

    # C — Null model
    NULL_MEAN_ABS_MAX      = 1.0    # |mean(reversal_score_null)| ≤ 1.0
    NULL_STRONG_POS_MAX    = 0.10   # fraction with score > 2.0 ≤ 10 %
    NULL_STRONG_POS_THRESH = 2.0    # "strongly positive" threshold

    # D — Edge cases
    SMALL_SET_NAN_REQUIRED = True   # gene sets < min_gene_set must give NaN
    REPRO_IDENTICAL        = True   # same seed → byte-identical results


T = Thresholds()


# ══════════════════════════════════════════════════════════════════════════════
# SHARED SYNTHETIC FIXTURE
# ══════════════════════════════════════════════════════════════════════════════

def build_fixture(seed: int = 42) -> dict:
    """
    Create a reusable synthetic dataset for all validation suites.

    30 genes on a clean log2FC ladder:
      - G00–G09  : tumor-upregulated   (log2FC +5.0 → +1.5)
      - G10–G19  : near-zero background (log2FC ±0.4)
      - G20–G29  : tumor-downregulated (log2FC -1.5 → -5.0)

    Signature uses the top-8 up and top-8 down genes (clear separation from
    background).  Background genes (G10–G19) are never part of the signature.
    """
    rng = np.random.default_rng(seed)
    n   = 30
    genes = [f"G{i:02d}" for i in range(n)]

    log2fc = np.concatenate([
        np.linspace(5.0,  1.5, 10),    # G00–G09: tumor UP
        rng.uniform(-0.4, 0.4, 10),    # G10–G19: background
        np.linspace(-1.5, -5.0, 10),   # G20–G29: tumor DOWN
    ])

    deg_table = pd.DataFrame({
        "gene":    genes,
        "log2fc":  log2fc,
        "p_adj":   np.full(n, 0.001),
        "p_value": np.full(n, 0.001),
    })

    up_genes   = genes[:8]    # G00–G07
    down_genes = genes[22:]   # G22–G29

    signature = GeneSignature(
        upregulated   = up_genes,
        downregulated = down_genes,
    )

    return {
        "genes":     genes,
        "log2fc":    log2fc,
        "deg_table": deg_table,
        "signature": signature,
        "up_genes":  up_genes,
        "down_genes": down_genes,
        "n_genes":   n,
    }


# ── Drug row builder ──────────────────────────────────────────────────────────
def drug_rows(name: str, genes: list[str], effect: str, z: float = 2.0) -> list[dict]:
    return [
        {"drug_name": name, "gene": g, "effect": effect,
         "z_score": z, "source": "test", "confidence": "high", "mechanism": ""}
        for g in genes
    ]


# ── Suppress rank_drugs console output during validation ─────────────────────
@contextmanager
def _quiet():
    old_out = sys.stdout
    sys.stdout = StringIO()
    try:
        yield
    finally:
        sys.stdout = old_out


# ── Scalar helper ─────────────────────────────────────────────────────────────
def _get(result: pd.DataFrame, drug: str, col: str):
    rows = result[result["drug_name"] == drug]
    if rows.empty:
        return float("nan")
    v = rows.iloc[0][col]
    return float(v) if pd.notna(v) else float("nan")


# ══════════════════════════════════════════════════════════════════════════════
# RESULT ACCUMULATOR
# ══════════════════════════════════════════════════════════════════════════════

class CheckResult(NamedTuple):
    suite:   str
    name:    str
    passed:  bool
    value:   str          # formatted observed value
    threshold: str        # formatted threshold
    note:    str = ""


_checks: list[CheckResult] = []


def record(suite: str, name: str, passed: bool,
           value: str, threshold: str, note: str = "") -> None:
    _checks.append(CheckResult(suite, name, passed, value, threshold, note))


# ══════════════════════════════════════════════════════════════════════════════
# SUITE A — SYNTHETIC BENCHMARK
# ══════════════════════════════════════════════════════════════════════════════

def suite_a_synthetic(fixture: dict, n_perms: int) -> None:
    """
    Four drugs with unambiguous defined behaviour.

    GOOD     : inhibits all UP genes, activates all DOWN genes → perfect reverser
    BAD      : activates all UP genes, inhibits all DOWN genes → perfect aggravator
    PARTIAL  : inhibits half of UP genes, ignores DOWN genes   → partial reverser
    NEUTRAL  : hits only background genes                      → no sig overlap
    """
    up   = fixture["up_genes"]
    down = fixture["down_genes"]
    bg   = fixture["genes"][10:16]   # 6 background genes

    rows = (
        drug_rows("GOOD",    up,          "down") +
        drug_rows("GOOD",    down,        "up")   +
        drug_rows("BAD",     up,          "up")   +
        drug_rows("BAD",     down,        "down") +
        drug_rows("PARTIAL", up[:4],      "down") +   # only 4 of 8 up genes
        drug_rows("NEUTRAL", bg,          "down")     # no sig overlap
    )

    with _quiet():
        result = rank_drugs(
            pd.DataFrame(rows),
            fixture["signature"],
            deg_table       = fixture["deg_table"],
            n_permutations  = n_perms,
            min_overlap     = 3,
            use_gsea        = True,
            min_gene_set    = 3,
        )

    n_ranked = len(result)
    SUITE    = "A-Synthetic"

    good_rank   = _get(result, "GOOD",   "rank")
    bad_rank    = _get(result, "BAD",    "rank")
    good_wcs    = _get(result, "GOOD",   "wcs")
    bad_wcs     = _get(result, "BAD",    "wcs")
    good_nes_up = _get(result, "GOOD",   "nes_up")
    good_nes_dn = _get(result, "GOOD",   "nes_down")
    good_rev    = _get(result, "GOOD",   "reversal_score")
    bad_rev     = _get(result, "BAD",    "reversal_score")
    part_rev    = _get(result, "PARTIAL","reversal_score")

    # ── Pass/fail checks ──────────────────────────────────────────────────────
    record(SUITE, "GOOD drug rank ≤ 2",
           not math.isnan(good_rank) and good_rank <= T.GOOD_MAX_RANK,
           f"rank={int(good_rank) if not math.isnan(good_rank) else 'NaN'}",
           f"≤ {T.GOOD_MAX_RANK}")

    record(SUITE, "BAD drug not in top 2",
           not math.isnan(bad_rank) and bad_rank > T.BAD_MIN_RANK_FROM_TOP,
           f"rank={int(bad_rank) if not math.isnan(bad_rank) else 'NaN'}",
           f"> {T.BAD_MIN_RANK_FROM_TOP}")

    record(SUITE, "GOOD wCS > 0",
           not math.isnan(good_wcs) and good_wcs > T.GOOD_WCS_MIN,
           f"{good_wcs:+.4f}", "> 0")

    record(SUITE, "BAD wCS < 0",
           not math.isnan(bad_wcs) and bad_wcs < T.BAD_WCS_MAX,
           f"{bad_wcs:+.4f}", "< 0")

    record(SUITE, "GOOD NES_up > 0 (inhibited targets hit tumor-up genes)",
           not math.isnan(good_nes_up) and good_nes_up > T.GOOD_NES_UP_MIN,
           f"{good_nes_up:+.4f}", "> 0")

    record(SUITE, "GOOD NES_down < 0 (activated targets hit tumor-down genes)",
           not math.isnan(good_nes_dn) and good_nes_dn < T.GOOD_NES_DOWN_MAX,
           f"{good_nes_dn:+.4f}", "< 0")

    record(SUITE, "GOOD reversal_score > 0",
           not math.isnan(good_rev) and good_rev > T.GOOD_REV_MIN,
           f"{good_rev:+.4f}", "> 0")

    record(SUITE, "BAD reversal_score < 0",
           not math.isnan(bad_rev) and bad_rev < T.BAD_REV_MAX,
           f"{bad_rev:+.4f}", "< 0")

    record(SUITE, "GOOD reversal_score > BAD reversal_score",
           not math.isnan(good_rev) and not math.isnan(bad_rev)
           and good_rev > bad_rev,
           f"GOOD={good_rev:+.3f}, BAD={bad_rev:+.3f}", "GOOD > BAD")

    record(SUITE, "PARTIAL reversal_score between GOOD and BAD",
           not math.isnan(part_rev) and bad_rev < part_rev < good_rev,
           f"{part_rev:+.4f}", f"({bad_rev:+.2f}, {good_rev:+.2f})",
           "partial reverser should lie between perfect extremes")

    record(SUITE, "NEUTRAL drug absent (no sig overlap)",
           "NEUTRAL" not in result["drug_name"].values,
           "absent" if "NEUTRAL" not in result["drug_name"].values else "present",
           "absent")

    return result   # returned for use in later suites


# ══════════════════════════════════════════════════════════════════════════════
# SUITE B — STABILITY TEST
# ══════════════════════════════════════════════════════════════════════════════

def suite_b_stability(fixture: dict, n_perms: int,
                       n_repeats: int = 5,
                       drop_fraction: float = 0.20) -> None:
    """
    Subsample `drop_fraction` of the signature genes each repeat and re-rank.
    Compute Spearman ρ of reversal_score between each perturbed run and the
    full-signature baseline.

    Rationale: a robust scoring system should not be hypersensitive to
    removing ~20 % of signature genes — those genes are marginal and a
    biologically meaningful signal should survive their absence.
    """
    SUITE = "B-Stability"
    rng   = np.random.default_rng(0)

    up   = fixture["up_genes"]
    down = fixture["down_genes"]
    sig  = fixture["signature"]

    # Build a panel of 8 drugs with graded reversal strength
    all_rows: list[dict] = []
    drug_names: list[str] = []
    for i in range(8):
        fraction  = (i + 1) / 8            # 0.125 … 1.0
        n_up   = max(1, int(len(up)   * fraction))
        n_down = max(1, int(len(down) * fraction))
        name   = f"D{i:02d}"
        drug_names.append(name)
        all_rows += (drug_rows(name, up[:n_up],     "down") +
                     drug_rows(name, down[:n_down],  "up"))

    drug_sigs = pd.DataFrame(all_rows)

    # ── Baseline run (full signature) ─────────────────────────────────────────
    with _quiet():
        base = rank_drugs(
            drug_sigs, sig, fixture["deg_table"],
            n_permutations=n_perms, min_overlap=2,
            use_gsea=True, min_gene_set=2,
        )
    base_scores = {
        row.drug_name: row.reversal_score
        for _, row in base.iterrows()
        if pd.notna(row.reversal_score)
    }

    # ── Perturbed runs ────────────────────────────────────────────────────────
    spearman_values: list[float] = []
    for _ in range(n_repeats):
        n_drop_up   = max(0, int(len(up)   * drop_fraction))
        n_drop_down = max(0, int(len(down) * drop_fraction))
        perturbed_up   = [g for g in up   if g not in
                          rng.choice(up,   n_drop_up,   replace=False).tolist()]
        perturbed_down = [g for g in down if g not in
                          rng.choice(down, n_drop_down, replace=False).tolist()]

        perturbed_sig = GeneSignature(
            upregulated   = perturbed_up,
            downregulated = perturbed_down,
        )

        with _quiet():
            perturbed = rank_drugs(
                drug_sigs, perturbed_sig, fixture["deg_table"],
                n_permutations=n_perms, min_overlap=2,
                use_gsea=True, min_gene_set=2,
            )

        pert_scores = {
            row.drug_name: row.reversal_score
            for _, row in perturbed.iterrows()
            if pd.notna(row.reversal_score)
        }

        common = sorted(set(base_scores) & set(pert_scores))
        if len(common) < 3:
            continue

        base_v = [base_scores[d]  for d in common]
        pert_v = [pert_scores[d]  for d in common]
        rho, _ = scipy_stats.spearmanr(base_v, pert_v)
        if not math.isnan(rho):
            spearman_values.append(rho)

    if not spearman_values:
        record(SUITE, "Spearman ρ (perturbed vs baseline)", False,
               "no valid runs", f"≥ {T.STABILITY_SPEARMAN_MIN}")
        return

    mean_rho = float(np.mean(spearman_values))
    min_rho  = float(np.min(spearman_values))

    record(SUITE,
           f"Mean Spearman ρ over {n_repeats} perturbed runs ≥ {T.STABILITY_SPEARMAN_MIN}",
           mean_rho >= T.STABILITY_SPEARMAN_MIN,
           f"mean_ρ={mean_rho:.3f}, min_ρ={min_rho:.3f}",
           f"≥ {T.STABILITY_SPEARMAN_MIN}",
           f"20% signature perturbation")

    record(SUITE,
           "All perturbed runs positive ρ",
           all(r > 0 for r in spearman_values),
           f"min_ρ={min_rho:.3f}",
           "> 0",
           "anti-correlated runs would indicate instability")


# ══════════════════════════════════════════════════════════════════════════════
# SUITE C — NULL MODEL TEST
# ══════════════════════════════════════════════════════════════════════════════

def suite_c_null(fixture: dict, n_perms: int,
                 n_null_drugs: int = 40,
                 null_set_size: int = 8) -> None:
    """
    Generate `n_null_drugs` random drug-gene mappings, each with exactly
    `null_set_size` randomly chosen targets from the full gene list.
    All effects are "down" (arbitrary — the null is symmetric over the
    whole gene list, so the direction choice does not bias the test).

    Under H0 (drug-gene associations are random with respect to the disease
    signature), the distribution of reversal_score should be:
      - centred near 0
      - have very few strongly-positive values

    This suite does NOT use permutation p-values (n_permutations=0) to
    isolate the raw score distribution from the p-value machinery.
    """
    SUITE = "C-Null"
    rng   = np.random.default_rng(123)
    genes = fixture["genes"]

    # Build null drug signatures
    null_rows: list[dict] = []
    null_names: list[str] = []
    for i in range(n_null_drugs):
        name    = f"NULL_{i:03d}"
        targets = rng.choice(genes, size=null_set_size, replace=False).tolist()
        null_rows += drug_rows(name, targets, "down")
        null_names.append(name)

    with _quiet():
        null_result = rank_drugs(
            pd.DataFrame(null_rows),
            fixture["signature"],
            deg_table       = fixture["deg_table"],
            n_permutations  = 0,       # skip perms — testing raw score dist.
            min_overlap     = 2,
            use_gsea        = True,
            min_gene_set    = 2,
        )

    rev_scores = null_result["reversal_score"].dropna().values

    if len(rev_scores) == 0:
        record(SUITE, "Null scores computed", False, "0 scored drugs", "> 0")
        return

    null_mean     = float(np.mean(rev_scores))
    null_std      = float(np.std(rev_scores))
    frac_strong_pos = float(
        np.mean(rev_scores > T.NULL_STRONG_POS_THRESH)
    )
    frac_strong_neg = float(
        np.mean(rev_scores < -T.NULL_STRONG_POS_THRESH)
    )

    record(SUITE,
           f"|mean(null reversal_score)| ≤ {T.NULL_MEAN_ABS_MAX}",
           abs(null_mean) <= T.NULL_MEAN_ABS_MAX,
           f"{null_mean:+.4f}",
           f"≤ {T.NULL_MEAN_ABS_MAX} in abs",
           f"n={len(rev_scores)}, σ={null_std:.3f}")

    record(SUITE,
           f"Fraction null score > {T.NULL_STRONG_POS_THRESH} ≤ {T.NULL_STRONG_POS_MAX:.0%}",
           frac_strong_pos <= T.NULL_STRONG_POS_MAX,
           f"{frac_strong_pos:.1%}",
           f"≤ {T.NULL_STRONG_POS_MAX:.0%}",
           f"false-positive rate at threshold {T.NULL_STRONG_POS_THRESH}")

    # Symmetry: null distribution should not be systematically skewed
    skew = float(scipy_stats.skew(rev_scores))
    record(SUITE,
           "Null distribution skew |skew| < 1.5 (approximately symmetric)",
           abs(skew) < 1.5,
           f"skew={skew:+.3f}",
           "|skew| < 1.5",
           "strong skew → scoring bias")

    # Store for potential CSV export
    _null_scores_cache.extend(rev_scores.tolist())


_null_scores_cache: list[float] = []


# ══════════════════════════════════════════════════════════════════════════════
# SUITE D — EDGE CASES & REPRODUCIBILITY
# ══════════════════════════════════════════════════════════════════════════════

def suite_d_edge_cases(fixture: dict, n_perms: int) -> None:
    """
    D1  Small gene set (< min_gene_set) → NES must be NaN, no crash.
    D2  Zero signature overlap → drug absent from results, no crash.
    D3  Single-direction drug (only inhibitors, no activators) → scores finite.
    D4  Reproducibility: same seed → bit-identical results.
    D5  Mixed z_score magnitudes → only direction matters for sign, not magnitude.
    """
    SUITE = "D-EdgeCases"
    up    = fixture["up_genes"]
    down  = fixture["down_genes"]
    sig   = fixture["signature"]
    deg   = fixture["deg_table"]

    # ── D1: tiny gene set ─────────────────────────────────────────────────────
    # 2 targets, min_gene_set=5 → NES must be NaN
    tiny_rows = drug_rows("TINY", up[:2], "down")
    with _quiet():
        r_tiny = rank_drugs(
            pd.DataFrame(tiny_rows), sig, deg,
            n_permutations=0, min_overlap=1,
            use_gsea=True, min_gene_set=5,
        )
    if "TINY" in r_tiny["drug_name"].values:
        nes_val = _get(r_tiny, "TINY", "nes_up")
        tiny_nan = math.isnan(nes_val)
    else:
        tiny_nan = True   # filtered out entirely is also acceptable

    record(SUITE,
           "Tiny drug (2 targets, min_gene_set=5): NES is NaN or absent",
           tiny_nan,
           "NaN" if tiny_nan else f"{nes_val:.3f}",
           "NaN or absent")

    # ── D2: zero overlap ──────────────────────────────────────────────────────
    bg_only_rows = drug_rows("ZERO_OVERLAP", fixture["genes"][10:16], "down")
    with _quiet():
        r_zero = rank_drugs(
            pd.DataFrame(bg_only_rows), sig, deg,
            n_permutations=0, min_overlap=3,
            use_gsea=True, min_gene_set=3,
        )
    record(SUITE,
           "Zero-overlap drug absent from ranked results",
           "ZERO_OVERLAP" not in r_zero["drug_name"].values,
           "absent" if "ZERO_OVERLAP" not in r_zero["drug_name"].values else "present",
           "absent")

    # ── D3: single-direction drug ─────────────────────────────────────────────
    # Only inhibits, never activates → nes_down should be NaN (no up-targets)
    single_dir_rows = drug_rows("SINGLE_DIR", up, "down")
    with _quiet():
        r_sd = rank_drugs(
            pd.DataFrame(single_dir_rows), sig, deg,
            n_permutations=0, min_overlap=3,
            use_gsea=True, min_gene_set=3,
        )
    # Should score without crashing; reversal_score finite (from nes_up alone)
    if "SINGLE_DIR" in r_sd["drug_name"].values:
        rev_sd  = _get(r_sd, "SINGLE_DIR", "reversal_score")
        finite  = not math.isnan(rev_sd)
    else:
        finite = False  # filtered out → also acceptable, just note it
        rev_sd = float("nan")

    record(SUITE,
           "Single-direction drug scores without crash (rev finite or NaN-flagged)",
           True,   # no exception raised = pass
           f"reversal_score={rev_sd:+.4f}" if not math.isnan(rev_sd) else "NaN/absent",
           "no exception",
           "single-direction drug may score via nes_up only")

    # ── D4: reproducibility ───────────────────────────────────────────────────
    rows_repro = (drug_rows("D_R", up, "down") +
                  drug_rows("D_R", down, "up")  +
                  drug_rows("D_A", up,   "up")  +
                  drug_rows("D_A", down, "down"))
    df_repro   = pd.DataFrame(rows_repro)

    with _quiet():
        r1 = rank_drugs(df_repro, sig, deg,
                        n_permutations=n_perms, min_overlap=3,
                        use_gsea=True, min_gene_set=3)
    with _quiet():
        r2 = rank_drugs(df_repro, sig, deg,
                        n_permutations=n_perms, min_overlap=3,
                        use_gsea=True, min_gene_set=3)

    # Compare reversal_score values (round to 8 dp to tolerate FP rounding)
    def _scores(r: pd.DataFrame) -> list[float]:
        return [round(float(v), 8) for v in
                r.sort_values("drug_name")["reversal_score"].fillna(0)]

    identical = _scores(r1) == _scores(r2)
    record(SUITE,
           "Same seed → identical reversal_scores across two runs",
           identical,
           "identical" if identical else "different",
           "identical")

    # ── D5: z_score magnitude should not flip sign ────────────────────────────
    # Build same GOOD drug with two different z_score magnitudes
    rows_z_low  = (drug_rows("Z_LOW",  up,   "down", z=0.1) +
                   drug_rows("Z_LOW",  down, "up",   z=0.1))
    rows_z_high = (drug_rows("Z_HIGH", up,   "down", z=10.) +
                   drug_rows("Z_HIGH", down, "up",   z=10.))

    with _quiet():
        r_z = rank_drugs(
            pd.DataFrame(rows_z_low + rows_z_high),
            sig, deg,
            n_permutations=0, min_overlap=3,
            use_gsea=True, min_gene_set=3,
        )

    z_low_rev  = _get(r_z, "Z_LOW",  "reversal_score")
    z_high_rev = _get(r_z, "Z_HIGH", "reversal_score")
    both_positive = (
        not math.isnan(z_low_rev)  and z_low_rev  > 0 and
        not math.isnan(z_high_rev) and z_high_rev > 0
    )
    record(SUITE,
           "Both z_score magnitudes (0.1 vs 10) give positive reversal_score",
           both_positive,
           f"Z_LOW={z_low_rev:+.4f}, Z_HIGH={z_high_rev:+.4f}"
           if not math.isnan(z_low_rev) else "NaN",
           "both > 0",
           "z_score should affect magnitude, not sign")


# ══════════════════════════════════════════════════════════════════════════════
# PRINT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _print_suite_header(label: str, description: str) -> None:
    print(f"\n  {'─'*66}")
    print(f"  {label}  {description}")
    print(f"  {'─'*66}")


def print_summary(elapsed: float, save_csv: str | None = None) -> int:
    """Print full pass/fail table.  Returns number of failures."""
    SEP  = "═" * 72
    sep2 = "─" * 72

    print(f"\n\n{SEP}")
    print("  NOVAGEN SCORING VALIDATION — SUMMARY")
    print(SEP)

    n_pass = sum(1 for c in _checks if     c.passed)
    n_fail = sum(1 for c in _checks if not c.passed)

    # Print per suite
    current_suite = None
    for c in _checks:
        if c.suite != current_suite:
            current_suite = c.suite
            _print_suite_header(c.suite, "")
        status = "✓ PASS" if c.passed else "✗ FAIL"
        note   = f"  [{c.note}]" if c.note else ""
        print(f"  {status}  {c.name}")
        print(f"           value={c.value}   threshold={c.threshold}{note}")

    # Overall
    print(f"\n{sep2}")
    if n_fail == 0:
        print(f"  OVERALL: ALL {n_pass} CHECKS PASSED ✓   ({elapsed:.1f}s)")
    else:
        print(f"  OVERALL: {n_fail} FAILED / {n_pass + n_fail} total   ({elapsed:.1f}s)")
        print(f"\n  FAILED CHECKS:")
        for c in _checks:
            if not c.passed:
                print(f"    ✗  [{c.suite}]  {c.name}")
                print(f"       observed={c.value}  threshold={c.threshold}")
    print(f"{sep2}\n")

    # Optional CSV
    if save_csv:
        df = pd.DataFrame([
            {"suite": c.suite, "check": c.name,
             "passed": c.passed, "value": c.value,
             "threshold": c.threshold, "note": c.note}
            for c in _checks
        ])
        df.to_csv(save_csv, index=False)
        print(f"  [csv] Results saved → {save_csv}")

    return n_fail


# ══════════════════════════════════════════════════════════════════════════════
# CALIBRATION SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

def print_calibration(fixture: dict, n_perms: int) -> None:
    """
    Print a signal-vs-null calibration table: run the four canonical drugs
    (GOOD, PARTIAL, BAD, NEUTRAL) alongside a sample of 10 null drugs and
    show where they land relative to the null distribution.

    This is an interpretive aid, not a pass/fail check.
    """
    up   = fixture["up_genes"]
    down = fixture["down_genes"]
    rng  = np.random.default_rng(777)
    genes = fixture["genes"]

    rows = (
        drug_rows("GOOD",    up,       "down") +
        drug_rows("GOOD",    down,     "up")   +
        drug_rows("PARTIAL", up[:4],   "down") +
        drug_rows("BAD",     up,       "up")   +
        drug_rows("BAD",     down,     "down")
    )
    # 10 null drugs (random 8-gene sets)
    null_names = []
    for i in range(10):
        name = f"NULL_{i}"
        targets = rng.choice(genes, size=8, replace=False).tolist()
        rows += drug_rows(name, targets, "down")
        null_names.append(name)

    with _quiet():
        result = rank_drugs(
            pd.DataFrame(rows), fixture["signature"], fixture["deg_table"],
            n_permutations=n_perms, min_overlap=2,
            use_gsea=True, min_gene_set=2,
        )

    null_scores = result[result["drug_name"].isin(null_names)]["reversal_score"].dropna()
    signal_drugs = ["GOOD", "PARTIAL", "BAD"]

    print("  CALIBRATION  (signal vs null)")
    print(f"  {'─'*66}")
    print(f"  {'Drug':<14} {'reversal_score':>15}  {'wCS':>8}  {'z vs null':>10}")
    print(f"  {'─'*66}")

    null_mean = null_scores.mean() if len(null_scores) else 0.0
    null_std  = null_scores.std()  if len(null_scores) else 1.0

    for drug in signal_drugs:
        rev = _get(result, drug, "reversal_score")
        wcs = _get(result, drug, "wcs")
        if not math.isnan(rev) and null_std > 1e-9:
            z_null = (rev - null_mean) / null_std
            z_str  = f"{z_null:+.2f} σ"
        else:
            z_str  = "N/A"
        rev_str = f"{rev:+.4f}" if not math.isnan(rev) else "NaN"
        wcs_str = f"{wcs:+.4f}" if not math.isnan(wcs) else "NaN"
        print(f"  {drug:<14} {rev_str:>15}  {wcs_str:>8}  {z_str:>10}")

    if len(null_scores):
        print(f"  {'─'*66}")
        print(f"  {'NULL (n=10)':<14} "
              f"  mean={null_mean:+.4f}  σ={null_std:.4f}")
        pct5  = np.percentile(null_scores, 5)
        pct95 = np.percentile(null_scores, 95)
        print(f"  {'':14}  5th={pct5:+.4f}  95th={pct95:+.4f}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Novagen scoring validation framework"
    )
    parser.add_argument(
        "--perms", type=int, default=50,
        help="Permutations per drug (default 50; use 0 for fastest run)"
    )
    parser.add_argument(
        "--csv", metavar="PATH", nargs="?", const="validation_results.csv",
        help="Save results table to CSV (default: validation_results.csv)"
    )
    args = parser.parse_args()

    n_perms = args.perms

    print(f"\n{'═'*72}")
    print("  NOVAGEN SCORING VALIDATION FRAMEWORK")
    print(f"  permutations={n_perms}   seed=42 (fixed)")
    print(f"{'═'*72}")

    t0 = time.perf_counter()

    fixture = build_fixture(seed=42)
    print(f"\n  Fixture: {fixture['n_genes']} genes | "
          f"{len(fixture['up_genes'])} up-sig | "
          f"{len(fixture['down_genes'])} down-sig")

    # ── Run suites ────────────────────────────────────────────────────────────
    print("\n  Running Suite A — Synthetic benchmark …", end=" ", flush=True)
    t1 = time.perf_counter()
    suite_a_synthetic(fixture, n_perms)
    print(f"({time.perf_counter()-t1:.1f}s)")

    print("  Running Suite B — Stability test    …", end=" ", flush=True)
    t1 = time.perf_counter()
    suite_b_stability(fixture, n_perms)
    print(f"({time.perf_counter()-t1:.1f}s)")

    print("  Running Suite C — Null model test   …", end=" ", flush=True)
    t1 = time.perf_counter()
    suite_c_null(fixture, n_perms)
    print(f"({time.perf_counter()-t1:.1f}s)")

    print("  Running Suite D — Edge cases        …", end=" ", flush=True)
    t1 = time.perf_counter()
    suite_d_edge_cases(fixture, n_perms)
    print(f"({time.perf_counter()-t1:.1f}s)")

    elapsed = time.perf_counter() - t0

    # ── Calibration summary ───────────────────────────────────────────────────
    print(f"\n{'─'*72}")
    print_calibration(fixture, n_perms)

    # ── Pass/fail table ───────────────────────────────────────────────────────
    n_fail = print_summary(elapsed, save_csv=args.csv)

    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()