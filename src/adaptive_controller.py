"""
adaptive_controller.py
======================
AdaptiveParameterController for Novagen.

DESIGN MANDATE
--------------
This module ONLY calls the existing pipeline functions.
It does NOT modify, monkey-patch, or subclass any of:
    run_differential_expression()
    extract_signature()
    rank_drugs()
    load_all_databases()

It is a pure parameter-search wrapper. The pipeline remains unchanged.

WHAT IT DOES
------------
1. Takes a pre-computed DEG table and a loaded drug database.
2. Searches a grid of (fdr_threshold, log2fc_threshold, top_n, min_overlap).
3. Scores each configuration on stability, biological validity, and signal
   quality — all measured from the existing functions' outputs.
4. Returns the best configuration and the corresponding drug ranking.

SCORING FRAMEWORK
-----------------
Each candidate configuration receives a composite score (0–1):

    config_score = (
        w_deg   * deg_quality_score   +   # DEG signal strength
        w_bio   * bio_validity_score  +   # HCC pathway capture
        w_stab  * stability_score     +   # rank stability across min_overlap
        w_sig   * signal_score            # reversal_score distribution
    )

All weights sum to 1. Scores are normalised within the grid so the
comparisons are relative to this dataset, not to external benchmarks.

BIOLOGICAL VALIDITY CHECK (HCC-AWARE BUT NOT HARDCODED)
--------------------------------------------------------
The pathway marker sets below are parameterised. Pass your own via
`pathway_markers` in `.fit()`. The defaults cover HCC-relevant biology:
    - Cell cycle / proliferation
    - p53 pathway
    - Wnt / β-catenin

USAGE
-----
    from adaptive_controller import AdaptiveParameterController

    ctrl = AdaptiveParameterController(db_dir=Path("data"))
    best = ctrl.fit(
        deg_table = my_deg_table,           # from run_differential_expression()
        drug_db   = my_merged_db,           # from load_all_databases()
    )
    print(best.summary())
    print(best.top_drugs.head(20))
"""
from __future__ import annotations

import logging
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from io import StringIO
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Protected imports (never modified) ────────────────────────────────────────
import sys as _sys
_sys.path.insert(0, str(Path(__file__).parent))

from signature_extraction import extract_signature, GeneSignature
from drug_ranking import rank_drugs


# ==============================================================================
# Silence verbose pipeline output during grid search
# ==============================================================================

@contextmanager
def _silent():
    """Suppress stdout from the pipeline functions during grid search."""
    old = _sys.stdout
    _sys.stdout = StringIO()
    try:
        yield
    finally:
        _sys.stdout = old


# ==============================================================================
# HCC pathway markers (parameterisable — not hardcoded to one dataset)
# ==============================================================================

# Default HCC-relevant pathway markers.
# These are used to check whether the selected DEG signature captures
# known HCC biology. Users can override via pathway_markers= in .fit().
_DEFAULT_HCC_MARKERS: dict[str, list[str]] = {
    "cell_cycle": [
        "CDK1", "CDK2", "CDK4", "CDK6", "CCNA2", "CCNB1", "CCNB2",
        "CCND1", "CCNE1", "PCNA", "MKI67", "AURKB", "CDC20", "BUB1",
        "PLK1", "TOP2A",
    ],
    "proliferation": [
        "MKI67", "MYC", "MYBL2", "DLGAP5", "TOP2A", "BIRC5",
        "E2F1", "MCM2", "MCM6", "TYMS",
    ],
    "p53_pathway": [
        "TP53", "MDM2", "CDKN1A", "CDKN2A", "BBC3",
        "PMAIP1", "BAX", "GADD45A", "PERP",
    ],
    "wnt_bcatenin": [
        "CTNNB1", "MYC", "AXIN1", "AXIN2", "APC", "TCF7L2",
        "FZD1", "FZD7", "LRP5", "LRP6", "WNT3A", "WNT5A",
        "GSK3B", "DVL1", "AMER1",
    ],
}


# ==============================================================================
# Result containers
# ==============================================================================

@dataclass
class ConfigResult:
    """Scored result for a single parameter configuration."""
    fdr_threshold:    float
    log2fc_threshold: float
    top_n:            int
    min_overlap:      int

    # DEG quality
    n_deg_sig:        int    = 0    # genes passing FDR+logFC thresholds
    n_up:             int    = 0
    n_down:           int    = 0
    mean_abs_logfc:   float  = 0.0
    balance_ratio:    float  = 0.0  # min(n_up, n_down) / max(n_up, n_down)

    # Signature
    sig_n_up:         int    = 0
    sig_n_down:       int    = 0

    # Drug ranking quality
    n_drugs_retained: int    = 0
    max_reversal:     float  = float("nan")
    mean_reversal:    float  = float("nan")
    frac_gsea_scored: float  = 0.0   # fraction with non-NaN reversal_score
    frac_strong_tier: float  = 0.0   # fraction with confidence_tier == STRONG/MODERATE
    overlap_spearman: float  = float("nan")  # Spearman(n_overlap, |reversal_score|)

    # Biological validity
    pathways_captured:    dict[str, int] = field(default_factory=dict)
    bio_validity_score:   float = 0.0   # 0–1

    # Stability
    stability_score:      float = 0.0   # 0–1, from overlap-sensitivity test

    # Composite score
    deg_quality_score:    float = 0.0   # 0–1
    signal_score:         float = 0.0   # 0–1
    config_score:         float = 0.0   # final weighted composite

    # Actual ranking output
    top_drugs:            pd.DataFrame = field(default_factory=pd.DataFrame)

    def summary(self) -> str:
        lines = [
            "─" * 60,
            "  ADAPTIVE PARAMETER CONTROLLER — SELECTED CONFIGURATION",
            "─" * 60,
            f"  FDR threshold       : {self.fdr_threshold}",
            f"  |log2FC| threshold  : {self.log2fc_threshold}",
            f"  Signature top_n     : {self.top_n} (each direction)",
            f"  Min overlap         : {self.min_overlap}",
            "─" * 60,
            f"  DEG genes (sig)     : {self.n_deg_sig}  "
            f"(↑{self.n_up}  ↓{self.n_down}  balance={self.balance_ratio:.2f})",
            f"  Mean |log2FC|       : {self.mean_abs_logfc:.3f}",
            f"  Signature size      : ↑{self.sig_n_up}  ↓{self.sig_n_down}",
            f"  Drugs retained      : {self.n_drugs_retained}",
            f"  GSEA-scored frac    : {self.frac_gsea_scored:.1%}",
            f"  Max reversal_score  : {self.max_reversal:.4f}",
            "─" * 60,
            "  Pathway capture:",
        ]
        for pw, n in self.pathways_captured.items():
            lines.append(f"    {pw:<18}: {n} genes in DEG signature")
        lines += [
            "─" * 60,
            f"  DEG quality score   : {self.deg_quality_score:.3f}",
            f"  Signal score        : {self.signal_score:.3f}",
            f"  Bio validity score  : {self.bio_validity_score:.3f}",
            f"  Stability score     : {self.stability_score:.3f}",
            f"  COMPOSITE SCORE     : {self.config_score:.3f}",
            "─" * 60,
        ]
        return "\n".join(lines)


# ==============================================================================
# AdaptiveParameterController
# ==============================================================================

class AdaptiveParameterController:
    """
    Searches a parameter grid and selects the best configuration for the
    Novagen pipeline, without modifying any core function.

    Parameters
    ----------
    fdr_grid        : FDR thresholds to evaluate (default [0.01, 0.05, 0.1])
    logfc_grid      : |log2FC| thresholds (default [0.5, 1.0, 1.5])
    top_n_grid      : signature sizes per direction (default [100, 200, 300, 400, 500])
    min_overlap_grid: min_overlap values for rank_drugs (default [3, 5, 10, 15, 20])
    pathway_markers : dict[pathway_name → list[gene_symbols]] for bio check
    weights         : dict with keys deg, bio, stability, signal (must sum to 1)
    target_deg_min  : reject configurations producing fewer DEGs than this
    target_deg_max  : reject configurations producing more DEGs than this
    min_drugs       : reject configurations retaining fewer drugs than this
    verbose         : print progress during grid search
    """

    def __init__(
        self,
        fdr_grid:         list[float]       = (0.01, 0.05, 0.1),
        logfc_grid:       list[float]       = (0.5, 1.0, 1.5),
        top_n_grid:       list[int]         = (100, 200, 300, 400, 500),
        min_overlap_grid: list[int]         = (3, 5, 10, 15, 20),
        pathway_markers:  dict | None       = None,
        weights:          dict | None       = None,
        target_deg_min:   int               = 30,
        target_deg_max:   int               = 3000,
        min_drugs:        int               = 5,
        verbose:          bool              = True,
    ) -> None:
        self.fdr_grid         = list(fdr_grid)
        self.logfc_grid       = list(logfc_grid)
        self.top_n_grid       = list(top_n_grid)
        self.min_overlap_grid = list(min_overlap_grid)
        self.pathway_markers  = pathway_markers or _DEFAULT_HCC_MARKERS
        self.target_deg_min   = target_deg_min
        self.target_deg_max   = target_deg_max
        self.min_drugs        = min_drugs
        self.verbose          = verbose

        _w = weights or {}
        self.w_deg      = float(_w.get("deg",       0.30))
        self.w_bio      = float(_w.get("bio",       0.25))
        self.w_stability= float(_w.get("stability", 0.25))
        self.w_signal   = float(_w.get("signal",    0.20))
        total = self.w_deg + self.w_bio + self.w_stability + self.w_signal
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Weights must sum to 1.0, got {total:.4f}. "
                f"Received: {weights}"
            )

        self._results:    list[ConfigResult] = []
        self._best:       ConfigResult | None = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def fit(
        self,
        deg_table: pd.DataFrame,
        drug_db:   pd.DataFrame,
    ) -> ConfigResult:
        """
        Run the full parameter grid search.

        Parameters
        ----------
        deg_table : output of run_differential_expression() — NOT filtered.
                    Must have columns: gene, log2fc, p_adj.
        drug_db   : output of load_all_databases() — the merged drug database.

        Returns
        -------
        ConfigResult with the best parameter set and the corresponding
        top_drugs DataFrame (from rank_drugs() with those parameters).
        """
        self._results = []
        self._best    = None

        if self.verbose:
            print("\n" + "=" * 65)
            print("  ADAPTIVE PARAMETER CONTROLLER — GRID SEARCH")
            print("=" * 65)
            print(f"  DEG table          : {len(deg_table)} genes")
            print(f"  Drug database      : {drug_db['drug_name'].nunique()} drugs, "
                  f"{drug_db['gene'].nunique()} genes")
            total_configs = (len(self.fdr_grid) * len(self.logfc_grid) *
                             len(self.top_n_grid) * len(self.min_overlap_grid))
            print(f"  Grid size          : {total_configs} configurations")
            print(f"  DEG count target   : [{self.target_deg_min}, {self.target_deg_max}]")
            print(f"  Min drugs retained : {self.min_drugs}")
            print()

        # ── Phase 1: DEG-level grid (fdr × logfc) ─────────────────────────────
        # We evaluate DEG quality and pathway capture once per (fdr, logfc) pair,
        # independently of top_n and min_overlap (which don't affect the DEG table).
        deg_configs: list[tuple[float, float, pd.DataFrame]] = []
        if self.verbose:
            print("  Phase 1: DEG filtering grid ...")

        for fdr, lfc in product(self.fdr_grid, self.logfc_grid):
            filtered = self._filter_deg(deg_table, fdr, lfc)
            if self._deg_acceptable(filtered):
                deg_configs.append((fdr, lfc, filtered))
            else:
                if self.verbose:
                    n = len(filtered)
                    print(f"    SKIP  FDR={fdr}  |lFC|={lfc}  → {n} DEGs "
                          f"(outside [{self.target_deg_min}, {self.target_deg_max}])")

        if not deg_configs:
            # Relax: use fdr=0.1, lfc=0.0 as fallback
            if self.verbose:
                print("  WARNING: no configuration passed DEG count filter. "
                      "Using relaxed thresholds (FDR=0.1, |lFC|=0.0).")
            fallback = self._filter_deg(deg_table, 0.1, 0.0)
            deg_configs = [(0.1, 0.0, fallback)]

        if self.verbose:
            print(f"  Phase 1 done: {len(deg_configs)} DEG configurations accepted.")
            print()

        # ── Phase 2: Full grid over acceptable DEG configs ────────────────────
        if self.verbose:
            print("  Phase 2: signature size × min_overlap search ...")

        n_evaluated = 0
        for fdr, lfc, filtered_deg in deg_configs:
            for top_n, min_ov in product(self.top_n_grid, self.min_overlap_grid):
                result = self._evaluate_config(
                    deg_table       = deg_table,
                    filtered_deg    = filtered_deg,
                    drug_db         = drug_db,
                    fdr_threshold   = fdr,
                    log2fc_threshold= lfc,
                    top_n           = top_n,
                    min_overlap     = min_ov,
                )
                if result is not None:
                    self._results.append(result)
                    n_evaluated += 1

        if self.verbose:
            print(f"  Phase 2 done: {n_evaluated} configurations scored.")
            print()

        if not self._results:
            raise RuntimeError(
                "No parameter configuration produced scoreable results. "
                "Check that the drug database and DEG table share gene IDs "
                "(both should be HGNC symbols, not Ensembl IDs)."
            )

        # ── Phase 3: Stability test on top candidates ─────────────────────────
        if self.verbose:
            print("  Phase 3: overlap-sensitivity stability test ...")

        # Score all results before stability test (needed to pick top candidates)
        self._score_all()

        # Run stability test on top-5 candidates only (expensive)
        top_candidates = sorted(
            self._results, key=lambda r: r.config_score, reverse=True
        )[:5]
        for result in top_candidates:
            result.stability_score = self._stability_test(
                deg_table  = deg_table,
                drug_db    = drug_db,
                fdr        = result.fdr_threshold,
                lfc        = result.log2fc_threshold,
                top_n      = result.top_n,
                min_overlap= result.min_overlap,
            )

        # Re-score with stability incorporated
        self._score_all()

        # ── Select best ───────────────────────────────────────────────────────
        self._best = max(self._results, key=lambda r: r.config_score)

        # Run one final clean ranking for the best config (with verbose output)
        if self.verbose:
            print("  Phase 3 done.")
            print()
            print(f"  Selected: FDR={self._best.fdr_threshold}  "
                  f"|lFC|={self._best.log2fc_threshold}  "
                  f"top_n={self._best.top_n}  "
                  f"min_overlap={self._best.min_overlap}")
            print()

        # Re-run the best config with full n_permutations=0 to get clean output
        self._best.top_drugs = self._run_ranking(
            deg_table        = deg_table,
            filtered_deg     = self._filter_deg(
                deg_table,
                self._best.fdr_threshold,
                self._best.log2fc_threshold,
            ),
            drug_db          = drug_db,
            top_n            = self._best.top_n,
            min_overlap      = self._best.min_overlap,
            silent           = False,
        )

        return self._best

    def all_results(self) -> pd.DataFrame:
        """Return all evaluated configurations as a DataFrame, sorted by score."""
        if not self._results:
            return pd.DataFrame()
        rows = []
        for r in self._results:
            rows.append({
                "fdr_threshold":    r.fdr_threshold,
                "log2fc_threshold": r.log2fc_threshold,
                "top_n":            r.top_n,
                "min_overlap":      r.min_overlap,
                "n_deg_sig":        r.n_deg_sig,
                "balance_ratio":    round(r.balance_ratio, 3),
                "n_drugs_retained": r.n_drugs_retained,
                "frac_gsea_scored": round(r.frac_gsea_scored, 3),
                "max_reversal":     round(r.max_reversal, 4) if not _isnan(r.max_reversal) else float("nan"),
                "bio_validity":     round(r.bio_validity_score, 3),
                "stability":        round(r.stability_score, 3),
                "deg_quality":      round(r.deg_quality_score, 3),
                "signal":           round(r.signal_score, 3),
                "config_score":     round(r.config_score, 4),
            })
        return (pd.DataFrame(rows)
                .sort_values("config_score", ascending=False)
                .reset_index(drop=True))

    # ── Internal: DEG filtering (does NOT call run_differential_expression) ───

    def _filter_deg(
        self,
        deg_table:        pd.DataFrame,
        fdr_threshold:    float,
        log2fc_threshold: float,
    ) -> pd.DataFrame:
        """
        Apply post-DEG FDR and |log2FC| filters.
        This is external filtering applied to the DEG table — it does NOT
        modify run_differential_expression().
        """
        df = deg_table.copy()
        df = df[df["p_adj"] < fdr_threshold]
        df = df[df["log2fc"].abs() >= log2fc_threshold]
        return df.reset_index(drop=True)

    def _deg_acceptable(self, filtered: pd.DataFrame) -> bool:
        n = len(filtered)
        return self.target_deg_min <= n <= self.target_deg_max

    # ── Internal: configuration evaluation ────────────────────────────────────

    def _evaluate_config(
        self,
        deg_table:        pd.DataFrame,
        filtered_deg:     pd.DataFrame,
        drug_db:          pd.DataFrame,
        fdr_threshold:    float,
        log2fc_threshold: float,
        top_n:            int,
        min_overlap:      int,
    ) -> ConfigResult | None:
        """
        Evaluate one (fdr, logfc, top_n, min_overlap) configuration.
        Returns None if the configuration is degenerate (too few drugs).
        """
        result = ConfigResult(
            fdr_threshold    = fdr_threshold,
            log2fc_threshold = log2fc_threshold,
            top_n            = top_n,
            min_overlap      = min_overlap,
        )

        # ── DEG metrics ───────────────────────────────────────────────────────
        n_up   = int((filtered_deg["log2fc"] > 0).sum())
        n_down = int((filtered_deg["log2fc"] < 0).sum())
        n_total= len(filtered_deg)

        result.n_deg_sig      = n_total
        result.n_up           = n_up
        result.n_down         = n_down
        result.mean_abs_logfc = float(filtered_deg["log2fc"].abs().mean()) \
                                if n_total > 0 else 0.0
        result.balance_ratio  = (
            min(n_up, n_down) / max(n_up, n_down)
            if max(n_up, n_down) > 0 else 0.0
        )

        # ── Biological validity ───────────────────────────────────────────────
        if n_total > 0:
            deg_genes_upper = set(filtered_deg["gene"].str.upper())
            captured: dict[str, int] = {}
            for pathway, markers in self.pathway_markers.items():
                hits = [g for g in markers if g.upper() in deg_genes_upper]
                captured[pathway] = len(hits)
            result.pathways_captured = captured

            # Score: fraction of pathways with >= 1 hit, weighted by hit depth
            n_pathways = len(self.pathway_markers)
            if n_pathways > 0:
                depth_scores = []
                for pathway, markers in self.pathway_markers.items():
                    n_hits = captured.get(pathway, 0)
                    n_total_markers = len(markers)
                    depth = n_hits / n_total_markers if n_total_markers > 0 else 0.0
                    depth_scores.append(depth)
                result.bio_validity_score = float(np.mean(depth_scores))

        # ── Signature extraction (calls extract_signature — unmodified) ───────
        with _silent():
            try:
                sig = extract_signature(
                    filtered_deg,
                    top_n            = top_n,
                    fdr_threshold    = None,    # already filtered above
                    log2fc_threshold = 0.0,     # already filtered above
                )
            except Exception:
                return None

        result.sig_n_up   = len(sig.upregulated)
        result.sig_n_down = len(sig.downregulated)

        if result.sig_n_up < 5 or result.sig_n_down < 5:
            return None   # degenerate signature

        # ── Drug ranking (calls rank_drugs — unmodified) ──────────────────────
        ranked = self._run_ranking(
            deg_table    = deg_table,
            filtered_deg = filtered_deg,
            drug_db      = drug_db,
            top_n        = top_n,
            min_overlap  = min_overlap,
            silent       = True,
        )

        if ranked is None or len(ranked) < self.min_drugs:
            return None

        result.n_drugs_retained = len(ranked)

        # ── Drug ranking quality metrics ──────────────────────────────────────
        if "reversal_score" in ranked.columns:
            valid_rev = ranked["reversal_score"].dropna()
            result.frac_gsea_scored = len(valid_rev) / len(ranked) if len(ranked) > 0 else 0.0
            result.max_reversal     = float(valid_rev.max()) if len(valid_rev) > 0 else float("nan")
            result.mean_reversal    = float(valid_rev.mean()) if len(valid_rev) > 0 else float("nan")

            # Check overlap-score correlation (high = small-overlap artifact)
            if "n_overlap" in ranked.columns and len(valid_rev) >= 4:
                ov_arr  = ranked.loc[valid_rev.index, "n_overlap"].values.astype(float)
                rev_arr = valid_rev.values
                # Spearman manually (no scipy needed)
                result.overlap_spearman = float(_spearman(ov_arr, np.abs(rev_arr)))

        if "confidence_tier" in ranked.columns:
            n_good = ranked["confidence_tier"].isin(["STRONG", "MODERATE"]).sum()
            result.frac_strong_tier = n_good / len(ranked) if len(ranked) > 0 else 0.0

        result.top_drugs = ranked
        return result

    def _run_ranking(
        self,
        deg_table:    pd.DataFrame,
        filtered_deg: pd.DataFrame,
        drug_db:      pd.DataFrame,
        top_n:        int,
        min_overlap:  int,
        silent:       bool = True,
    ) -> pd.DataFrame | None:
        """
        Call extract_signature then rank_drugs with the given parameters.
        Both functions are called unmodified.
        """
        ctx = _silent() if silent else _noop()
        with ctx:
            try:
                sig = extract_signature(
                    filtered_deg,
                    top_n            = top_n,
                    fdr_threshold    = None,
                    log2fc_threshold = 0.0,
                )
                ranked = rank_drugs(
                    drug_signatures = drug_db,
                    signature       = sig,
                    deg_table       = deg_table,   # full DEG for GSEA ranking
                    n_permutations  = 0,            # fast; no p-values during search
                    min_overlap     = min_overlap,
                    use_gsea        = True,
                    min_gene_set    = 3,
                )
                return ranked
            except Exception as exc:
                logger.debug("Config failed: %s", exc)
                return None

    # ── Internal: stability test ───────────────────────────────────────────────

    def _stability_test(
        self,
        deg_table:   pd.DataFrame,
        drug_db:     pd.DataFrame,
        fdr:         float,
        lfc:         float,
        top_n:       int,
        min_overlap: int,
        n_perturb:   int = 5,
        drop_frac:   float = 0.10,
    ) -> float:
        """
        Measure ranking stability by dropping 10% of DEG genes at random
        and re-running the ranking n_perturb times.

        Returns a Spearman correlation averaged across perturbation pairs —
        values closer to 1.0 indicate a stable ranking.

        This does NOT modify rank_drugs; it simply calls it multiple times
        with slightly different filtered_deg inputs.
        """
        filtered = self._filter_deg(deg_table, fdr, lfc)
        if len(filtered) < 20:
            return 0.5  # too small to test stability

        rng = np.random.default_rng(42)
        rankings: list[pd.Series] = []

        for _ in range(n_perturb):
            n_drop = max(1, int(len(filtered) * drop_frac))
            drop_idx = rng.choice(len(filtered), size=n_drop, replace=False)
            perturbed = filtered.drop(index=filtered.index[drop_idx]).reset_index(drop=True)

            ranked = self._run_ranking(
                deg_table    = deg_table,
                filtered_deg = perturbed,
                drug_db      = drug_db,
                top_n        = top_n,
                min_overlap  = min_overlap,
                silent       = True,
            )
            if ranked is None or len(ranked) < 3:
                continue
            if "reversal_score" in ranked.columns:
                s = ranked.set_index("drug_name")["reversal_score"].dropna()
                rankings.append(s)

        if len(rankings) < 2:
            return 0.5

        # Average pairwise Spearman across all pairs
        corrs = []
        for i in range(len(rankings)):
            for j in range(i + 1, len(rankings)):
                common = sorted(rankings[i].index.intersection(rankings[j].index))
                if len(common) < 3:
                    continue
                v1 = rankings[i].reindex(common).values
                v2 = rankings[j].reindex(common).values
                corrs.append(_spearman(v1, v2))

        return float(np.mean(corrs)) if corrs else 0.5

    # ── Internal: composite scoring of all results ────────────────────────────

    def _score_all(self) -> None:
        """
        Compute normalised component scores and the composite config_score
        for every ConfigResult in self._results.

        All scores are normalised within the result set (0 = worst, 1 = best)
        so the comparisons are purely relative to this dataset.
        """
        if not self._results:
            return

        # ── DEG quality sub-score ─────────────────────────────────────────────
        # Prefer: moderate n_deg (avoid extremes), high mean |logFC|, good balance
        n_deg_vals    = np.array([r.n_deg_sig      for r in self._results], float)
        lfc_vals      = np.array([r.mean_abs_logfc for r in self._results], float)
        balance_vals  = np.array([r.balance_ratio  for r in self._results], float)

        # n_deg score: bell-shaped — peak at 500 genes, penalise extremes
        n_deg_target  = 500.0
        n_deg_score   = np.exp(-0.5 * ((n_deg_vals - n_deg_target) / n_deg_target) ** 2)
        lfc_norm      = _norm01(lfc_vals)
        balance_norm  = _norm01(balance_vals)
        deg_quality   = 0.4 * n_deg_score + 0.4 * lfc_norm + 0.2 * balance_norm

        # ── Signal quality sub-score ──────────────────────────────────────────
        max_rev_vals  = np.array([r.max_reversal  if not _isnan(r.max_reversal)  else 0.0
                                  for r in self._results], float)
        gsea_frac     = np.array([r.frac_gsea_scored for r in self._results], float)
        strong_frac   = np.array([r.frac_strong_tier for r in self._results], float)

        # Overlap-score correlation penalty: high correlation → small-overlap artifact
        ov_corr_vals  = np.array([r.overlap_spearman if not _isnan(r.overlap_spearman) else 0.5
                                   for r in self._results], float)
        ov_penalty    = 1.0 - _norm01(np.abs(ov_corr_vals))  # high |corr| is BAD

        signal        = (  0.35 * _norm01(max_rev_vals)
                         + 0.30 * _norm01(gsea_frac)
                         + 0.20 * _norm01(strong_frac)
                         + 0.15 * ov_penalty )

        # ── Bio validity (already 0–1, just normalise) ────────────────────────
        bio_vals      = np.array([r.bio_validity_score for r in self._results], float)
        bio_norm      = _norm01(bio_vals)

        # ── Stability (already 0–1, just normalise) ───────────────────────────
        stab_vals     = np.array([r.stability_score for r in self._results], float)
        stab_norm     = _norm01(stab_vals)

        # ── Composite ─────────────────────────────────────────────────────────
        composite = (  self.w_deg       * deg_quality
                     + self.w_signal    * signal
                     + self.w_bio       * bio_norm
                     + self.w_stability * stab_norm )

        for i, r in enumerate(self._results):
            r.deg_quality_score  = float(deg_quality[i])
            r.signal_score       = float(signal[i])
            r.bio_validity_score = float(bio_norm[i])
            r.stability_score    = float(stab_norm[i])
            r.config_score       = float(composite[i])


# ==============================================================================
# Utility functions (pure, no external dependencies)
# ==============================================================================

def _norm01(arr: np.ndarray) -> np.ndarray:
    """Normalise array to [0, 1]. Returns 0.5 if all values are equal."""
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-12:
        return np.full_like(arr, 0.5, dtype=float)
    return (arr - lo) / (hi - lo)


def _isnan(x) -> bool:
    try:
        return x != x
    except Exception:
        return False


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-numpy Spearman rank correlation."""
    if len(x) < 3:
        return 0.0
    def _rank(v):
        tmp = v.argsort()
        r   = np.empty_like(tmp, dtype=float)
        r[tmp] = np.arange(len(v))
        return r
    rx, ry = _rank(x), _rank(y)
    if rx.std() < 1e-9 or ry.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


@contextmanager
def _noop():
    """No-op context manager (used when silent=False)."""
    yield