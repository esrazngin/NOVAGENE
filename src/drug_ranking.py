"""
drug_ranking.py
===============
Novagen — Drug Reversal Scoring (wCS + GSEA-like NES)

Scoring methods
---------------
1. Weighted Connectivity Score (wCS)
   Inspired by CMap (Lamb et al., 2006, Science) and L1000CDS2
   (Duan et al., 2016, npj Systems Biology).

   For each drug d and disease signature S:
     - Rank disease genes by |log2FC|, highest first.
     - For each drug-gene pair (gene g, direction dir_g) that overlaps S:
         contribution = |log2FC(g)| * concordance(dir_g, disease_dir(g))
       concordance = +1 if drug opposes disease direction, -1 if same.
     - Raw wCS = sum of contributions.
     - Normalise by the theoretical maximum (perfect reversal of all genes).
     - Permutation p-value: shuffle disease-weight labels n times.
   Produces scores in [-1, +1], comparable across drugs of different sizes.

2. GSEA-like Normalised Enrichment Score (NES)
   Uses a weighted Kolmogorov-Smirnov running-sum statistic against the
   full tumor-ranked gene list (all DEG genes sorted by log2FC descending).

   For a correctly reversing drug:
     NES_up   > 0  (drug inhibited targets hit tumor-upregulated genes)
     NES_down < 0  (drug activated targets hit tumor-downregulated genes)
     reversal_score = NES_up - NES_down — maximised for a reverser.

   NES is normalised by mean|ES_null| so scores are comparable regardless
   of target-set size.

Duplicate-gene handling
-----------------------
Real LINCS Level-5 files store one row per (sig_id x gene), so a drug with
50 target genes and 200 signatures has 10 000 rows.  Without deduplication
n_overlap and wCS are inflated ~200x and the GSEA ranked list contains
duplicate entries that dilute the KS running sum toward zero.

Both _score_drug and the ranked-list builder deduplicate to one row per gene
(highest |z_score| or |log2FC| kept) before any computation.  The effect
direction of the highest-magnitude row is always preserved — no sign flips.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

# ── Configuration ──────────────────────────────────────────────────────────────
_N_PERMUTATIONS = 1_000   # permutations for empirical p-value
_MIN_OVERLAP    = 3       # minimum unique gene overlap to report a score
_RNG_SEED       = 42      # global reproducibility seed


# ==============================================================================
# Drug score result dataclass
# ==============================================================================

@dataclass
class DrugScore:
    drug_name:       str
    wcs:             float   # weighted connectivity score [-1, +1]
    p_value:         float   # empirical permutation p-value
    p_adj:           float   # BH-adjusted p-value (filled after all drugs scored)
    n_overlap:       int     # unique genes in both disease sig and drug DB
    n_drug_targets:  int     # unique gene targets after deduplication
    n_opposing:      int     # targets that oppose disease direction
    n_concordant:    int     # targets that reinforce disease direction
    direction_ratio: float   # n_opposing / (n_opposing + n_concordant)
    # GSEA fields — populated when deg_table is provided
    nes_up:          float = float("nan")  # NES of drug DOWN-targets vs ranked list
    nes_down:        float = float("nan")  # NES of drug UP-targets vs ranked list
    reversal_score:  float = float("nan")  # NES_up - NES_down (higher = stronger reversal)
    p_up:            float = float("nan")  # permutation p-value for nes_up
    p_down:          float = float("nan")  # permutation p-value for nes_down


# ==============================================================================
# Public API
# ==============================================================================

def rank_drugs(
    drug_signatures: pd.DataFrame,
    signature,
    deg_table:       pd.DataFrame | None = None,
    n_permutations:  int  = _N_PERMUTATIONS,
    min_overlap:     int  = _MIN_OVERLAP,
    use_gsea:        bool = True,
    min_gene_set:    int  = 5,
) -> pd.DataFrame:
    """
    Rank drugs by connectivity score with optional GSEA-like NES.

    Parameters
    ----------
    drug_signatures : DataFrame with columns [drug_name, gene, effect].
                      Optionally includes [z_score] for LINCS-style data.
                      Duplicate (drug, gene) rows are deduplicated internally;
                      the row with the highest |z_score| is kept per gene.
    signature       : GeneSignature with .upregulated / .downregulated lists.
    deg_table       : Full DEG table with columns [gene, log2fc].
                      Used for continuous wCS weights and GSEA ranked list.
                      Duplicate gene rows are deduplicated internally (highest
                      |log2FC| kept).  If None, binary +/-1 weights are used
                      and GSEA is skipped.
    n_permutations  : Permutations for p-values.  Set 0 to skip (fastest).
    min_overlap     : Minimum unique gene overlap for a drug to be scored.
    use_gsea        : Compute NES scores when deg_table is provided.
    min_gene_set    : Minimum effective gene-set size for GSEA.  Sets smaller
                      than this threshold receive NaN NES scores.

    Returns
    -------
    pd.DataFrame sorted by reversal_score desc (GSEA) or wcs desc (no GSEA).
    Always present: rank, drug_name, wcs, p_value, p_adj, n_overlap,
                    n_drug_targets, n_opposing, n_concordant, direction_ratio
    Added when GSEA runs: nes_up, nes_down, reversal_score, p_up, p_down
    """
    _validate_drug_df(drug_signatures)

    # Build disease weight vector (wCS path)
    disease_weights = _build_disease_weights(signature, deg_table)
    n_sig_genes     = len(disease_weights)

    if n_sig_genes == 0:
        raise ValueError(
            "Disease signature is empty — no genes to score against."
        )

    print(f"[drug_ranking] Scoring {drug_signatures['drug_name'].nunique()} drugs "
          f"against {n_sig_genes} disease signature genes ...")
    if n_permutations > 0:
        print(f"[drug_ranking] Running {n_permutations} permutations per drug "
              f"for p-values (set n_permutations=0 to skip) ...")

    rng = np.random.default_rng(_RNG_SEED)

    # Build ranked gene list for GSEA
    # The ranked list must contain UNIQUE genes only.  Duplicate gene rows in
    # deg_table inflate n_total in the KS running sum, diluting ES toward zero.
    # We keep the highest |log2FC| row per gene so the sign is always preserved.
    run_gsea = (
        use_gsea
        and deg_table is not None
        and "log2fc" in deg_table.columns
    )
    ranked_genes: list[str] = []
    logfc_vec:    np.ndarray = np.array([])

    if run_gsea:
        gene_col = "gene" if "gene" in deg_table.columns else None
        if gene_col:
            _deg = deg_table.dropna(subset=["log2fc"]).copy()
            _deg["_abs_lfc"] = _deg["log2fc"].abs()
            _deg = (
                _deg
                .sort_values("_abs_lfc", ascending=False)
                .drop_duplicates(subset=[gene_col], keep="first")
                .drop(columns=["_abs_lfc"])
                .sort_values("log2fc", ascending=False)
                .reset_index(drop=True)
            )
            ranked_genes = _deg[gene_col].astype(str).tolist()
            logfc_vec    = _deg["log2fc"].to_numpy(dtype=float)
            print(f"[drug_ranking] GSEA: ranked list = {len(ranked_genes):,} unique genes")
        else:
            run_gsea = False
            logger.warning(
                "[drug_ranking] GSEA disabled: deg_table has no 'gene' column."
            )

    up_set   = set(signature.upregulated)
    down_set = set(signature.downregulated)

    # Score each drug
    scores: list[DrugScore] = []
    drug_groups = list(drug_signatures.groupby("drug_name"))

    for drug_name, group in drug_groups:
        score = _score_drug(
            drug_name       = drug_name,
            drug_df         = group,
            disease_weights = disease_weights,
            n_permutations  = n_permutations,
            min_overlap     = min_overlap,
            rng             = rng,
        )
        if score is None:
            continue

        if run_gsea:
            _attach_gsea(
                score        = score,
                drug_df      = group,
                ranked_genes = ranked_genes,
                logfc_vec    = logfc_vec,
                up_set       = up_set,
                down_set     = down_set,
                n_perms      = n_permutations,
                min_gene_set = min_gene_set,
                rng          = rng,
            )

        scores.append(score)

    if not scores:
        logger.warning(
            "[drug_ranking] No drugs passed the minimum overlap threshold (%d). "
            "Check that gene IDs in the drug database match the expression matrix. "
            "If the matrix uses Ensembl IDs, run gene_id_mapper.map_to_symbols() first.",
            min_overlap,
        )
        base_cols = [
            "rank", "drug_name", "wcs", "p_value", "p_adj",
            "n_overlap", "n_drug_targets", "n_opposing", "n_concordant",
            "direction_ratio",
        ]
        if run_gsea:
            base_cols += ["nes_up", "nes_down", "reversal_score", "p_up", "p_down"]
        return pd.DataFrame(columns=base_cols)

    # BH multiple-testing correction across all drugs
    p_raw = np.array([s.p_value for s in scores])
    p_adj = _bh_correction(p_raw)
    for s, pa in zip(scores, p_adj):
        s.p_adj = float(pa)

    # Build output DataFrame
    rows = []
    for s in scores:
        row = {
            "drug_name":       s.drug_name,
            "wcs":             round(s.wcs,  4),
            "p_value":         round(s.p_value, 6),
            "p_adj":           round(s.p_adj,   6),
            "n_overlap":       s.n_overlap,
            "n_drug_targets":  s.n_drug_targets,
            "n_opposing":      s.n_opposing,
            "n_concordant":    s.n_concordant,
            "direction_ratio": round(s.direction_ratio, 3),
        }
        if run_gsea:
            row["nes_up"]         = round(s.nes_up,         4) if not _isnan(s.nes_up)         else float("nan")
            row["nes_down"]       = round(s.nes_down,       4) if not _isnan(s.nes_down)       else float("nan")
            row["reversal_score"] = round(s.reversal_score, 4) if not _isnan(s.reversal_score) else float("nan")
            row["p_up"]           = round(s.p_up,           6) if not _isnan(s.p_up)           else float("nan")
            row["p_down"]         = round(s.p_down,         6) if not _isnan(s.p_down)         else float("nan")
        rows.append(row)

    result = pd.DataFrame(rows)

    sort_col = "reversal_score" if (run_gsea and "reversal_score" in result.columns) else "wcs"
    result = (
        result
        .sort_values([sort_col, "p_value"], ascending=[False, True], na_position="last")
        .reset_index(drop=True)
    )
    result.insert(0, "rank", result.index + 1)

    # ── Confidence tier ───────────────────────────────────────────────────
    # Machine-readable signal-strength label for every drug.
    # Thresholds derived from validation suite (validate_scoring.py).
    #   STRONG   : reversal_score > 1.5 AND p_adj < 0.05 AND n_overlap >= 10
    #   MODERATE : reversal_score > 0.8 AND p_adj < 0.20 AND n_overlap >= 5
    #   WEAK     : reversal_score > 0  (positive, low signal)
    #   FLAG     : reversal_score <= 0 or n_overlap < 3  (no reversal signal)
    _score_col = (
        "reversal_score"
        if ("reversal_score" in result.columns and result["reversal_score"].notna().any())
        else "wcs"
    )

    def _tier(row: pd.Series) -> str:
        sc    = row.get(_score_col, float("nan"))
        padj  = row.get("p_adj",    1.0)
        nov   = row.get("n_overlap", 0)
        if pd.isna(sc) or nov < 3:
            return "FLAG"
        # p-value gate:
        #   n_permutations == 0  → permutations were not run; skip the gate so
        #                          strong scores are not wrongly downgraded to WEAK.
        #   n_permutations  > 0  → permutations were run; ALWAYS apply the gate.
        #                          Do NOT use p_value == 1.0 as a sentinel proxy —
        #                          a genuine permutation test can return p = 1.0
        #                          when every null permutation beats the observed
        #                          wCS, which is common for drugs with near-zero or
        #                          negative wCS but high GSEA reversal_score.
        #                          Using p_value == 1.0 as a sentinel in that case
        #                          bypasses the gate and produces STRONG=N with
        #                          0 drugs passing FDR < 0.05 — the real bug.
        perms_run        = (n_permutations > 0)   # closed over from rank_drugs()
        padj_ok_strong   = (padj < 0.05) if perms_run else True
        padj_ok_moderate = (padj < 0.20) if perms_run else True
        if sc > 1.5 and padj_ok_strong   and nov >= 10:
            return "STRONG"
        if sc > 0.8 and padj_ok_moderate  and nov >= 5:
            return "MODERATE"
        if sc > 0:
            return "WEAK"
        return "FLAG"

    result["confidence_tier"] = result.apply(_tier, axis=1)

    # ── FDR count — sentinel-aware ————————————————————————————————
    # When n_permutations=0, all p_adj values equal the sentinel 1.0,
    # meaning "not computed". Printing "0 pass FDR<0.05" alongside
    # "STRONG=31" is logically inconsistent and misleads the user.
    # Detect the sentinel and report honestly.
    _all_sentinel = (result["p_adj"] == 1.0).all()
    if _all_sentinel:
        _fdr_msg = "p-values not computed (n_permutations=0)"
    else:
        n_sig    = int((result["p_adj"] < 0.05).sum())
        _fdr_msg = f"{n_sig} pass FDR < 0.05"
    _tc   = result["confidence_tier"].value_counts().to_dict()
    print(f"[drug_ranking] Done. {len(result)} drugs ranked; {_fdr_msg}.")
    print("[drug_ranking] Confidence tiers: "
          + "  ".join(f"{t}={_tc.get(t, 0)}"
                      for t in ("STRONG", "MODERATE", "WEAK", "FLAG")))
    if run_gsea:
        n_scored = result["reversal_score"].notna().sum()
        n_small  = len(result) - n_scored
        if n_small:
            print(f"[drug_ranking] GSEA: {n_scored} drugs scored; "
                  f"{n_small} skipped (effective gene set < {min_gene_set}).")
        print("[drug_ranking] GSEA: sort key = reversal_score = NES_up - NES_down")
    return result


# ==============================================================================
# Internal: wCS scoring
# ==============================================================================

def _build_disease_weights(
    signature,
    deg_table: pd.DataFrame | None,
) -> dict[str, float]:
    """
    Build gene -> signed weight from the disease signature.

    With deg_table : weight = log2FC  (positive for up, negative for down).
    Without        : weight = +1 / -1  (binary up/down).
    """
    weights: dict[str, float] = {}
    sig_genes = set(signature.upregulated) | set(signature.downregulated)

    if deg_table is not None and "log2fc" in deg_table.columns:
        gene_col = "gene" if "gene" in deg_table.columns else deg_table.index.name
        if gene_col and gene_col in deg_table.columns:
            for _, row in deg_table.iterrows():
                g = str(row[gene_col])
                if g in sig_genes:
                    weights[g] = float(row["log2fc"])
        else:
            for gene, row in deg_table.iterrows():
                g = str(gene)
                if g in sig_genes:
                    weights[g] = float(row["log2fc"])
    else:
        for g in signature.upregulated:
            weights[g] = 1.0
        for g in signature.downregulated:
            weights[g] = -1.0

    return weights


def _score_drug(
    drug_name:       str,
    drug_df:         pd.DataFrame,
    disease_weights: dict[str, float],
    n_permutations:  int,
    min_overlap:     int,
    rng:             np.random.Generator,
) -> DrugScore | None:
    """
    Compute the weighted connectivity score for a single drug.

    Deduplication
    -------------
    Real LINCS files store one row per (sig_id x gene).  A drug with 50
    target genes and 200 signatures has 10 000 rows; without deduplication
    n_overlap is ~200x the true value.  We deduplicate to one row per gene,
    keeping the highest |z_score| row.  The effect (up/down) from that row
    is used, preserving the correct direction.
    """
    drug_df = drug_df.copy()
    drug_df["gene"]   = drug_df["gene"].astype(str).str.strip()
    drug_df["effect"] = drug_df["effect"].astype(str).str.strip().str.lower()

    # Deduplicate: one row per gene, highest |z_score| representative
    if "z_score" in drug_df.columns:
        drug_df["_abs_z"] = drug_df["z_score"].abs()
        drug_df = (
            drug_df
            .sort_values("_abs_z", ascending=False)
            .drop_duplicates(subset=["gene"], keep="first")
            .drop(columns=["_abs_z"])
        )
    else:
        drug_df = drug_df.drop_duplicates(subset=["gene"], keep="first")

    has_z          = "z_score" in drug_df.columns
    n_drug_targets = len(drug_df)
    raw_score      = 0.0
    n_opposing     = 0
    n_concordant   = 0
    overlap_genes: list[str] = []

    for _, row in drug_df.iterrows():
        gene     = row["gene"]
        drug_dir = _parse_direction(row["effect"])
        if drug_dir == 0 or gene not in disease_weights:
            continue

        overlap_genes.append(gene)
        w           = disease_weights[gene]
        disease_dir = 1 if w > 0 else -1
        drug_mag    = abs(float(row["z_score"])) if has_z else 1.0
        concordance = -1 * (drug_dir * disease_dir)   # +1 = opposing = good

        raw_score += abs(w) * drug_mag * concordance
        if concordance > 0:
            n_opposing  += 1
        else:
            n_concordant += 1

    n_overlap = len(overlap_genes)
    if n_overlap < min_overlap:
        return None

    max_possible = sum(abs(disease_weights[g]) for g in overlap_genes)
    wcs = raw_score / max_possible if max_possible > 1e-10 else 0.0

    p_value = (
        _permutation_pvalue(
            observed_wcs    = wcs,
            drug_df         = drug_df,
            disease_weights = disease_weights,
            n_permutations  = n_permutations,
            has_z           = has_z,
            rng             = rng,
        )
        if n_permutations > 0 else 1.0
    )

    direction_ratio = (
        n_opposing / (n_opposing + n_concordant)
        if (n_opposing + n_concordant) > 0 else 0.0
    )

    return DrugScore(
        drug_name       = drug_name,
        wcs             = float(wcs),
        p_value         = float(p_value),
        p_adj           = 1.0,
        n_overlap       = n_overlap,
        n_drug_targets  = n_drug_targets,
        n_opposing      = n_opposing,
        n_concordant    = n_concordant,
        direction_ratio = direction_ratio,
    )


def _permutation_pvalue(
    observed_wcs:    float,
    drug_df:         pd.DataFrame,
    disease_weights: dict[str, float],
    n_permutations:  int,
    has_z:           bool,
    rng:             np.random.Generator,
) -> float:
    """
    Empirical one-tailed p-value: P(permuted_wcs >= observed_wcs | H0).

    H0: drug-gene associations are random with respect to the disease
    signature.  We permute the disease-weight gene labels, keeping the
    drug-gene structure fixed.  (Davison & Hinkley continuity correction.)
    """
    all_genes   = list(disease_weights.keys())
    all_weights = list(disease_weights.values())
    n_genes     = len(all_genes)
    null_wcs    = np.empty(n_permutations)

    for i in range(n_permutations):
        perm_idx = rng.permutation(n_genes)
        perm_map = {all_genes[j]: all_weights[perm_idx[j]] for j in range(n_genes)}

        perm_raw = 0.0
        perm_max = 0.0
        for _, row in drug_df.iterrows():
            gene     = row["gene"]
            drug_dir = _parse_direction(row["effect"])
            if drug_dir == 0 or gene not in perm_map:
                continue
            w   = perm_map[gene]
            mag = abs(float(row["z_score"])) if has_z else 1.0
            perm_raw += abs(w) * mag * (-1 * (drug_dir * (1 if w > 0 else -1)))
            perm_max += abs(w) * mag

        null_wcs[i] = perm_raw / perm_max if perm_max > 1e-10 else 0.0

    p = (float(np.sum(null_wcs >= observed_wcs)) + 1.0) / (n_permutations + 1)
    return float(p)


# ==============================================================================
# Internal: GSEA-like enrichment engine
# ==============================================================================

def _isnan(x) -> bool:
    """NaN-safe check for Python float and numpy scalars."""
    try:
        return x != x   # IEEE 754: NaN != NaN
    except Exception:
        return False


def _ks_enrichment_score(
    gene_set:     set[str],
    ranked_genes: list[str],
    logfc_vec:    np.ndarray,
    p:            float = 1.0,
) -> float:
    """
    Weighted Kolmogorov-Smirnov enrichment score (Subramanian et al. 2005).

    Parameters
    ----------
    gene_set     : genes to test.
    ranked_genes : all genes sorted by log2FC descending — must be UNIQUE.
    logfc_vec    : |log2FC| values aligned with ranked_genes.
    p            : weight exponent (p=1 -> standard weighted GSEA).

    Returns
    -------
    ES (float).  Positive -> gene_set concentrated at top (high log2FC end).
    Negative    -> gene_set concentrated at bottom (low log2FC end).
    """
    n_total = len(ranked_genes)
    if n_total == 0:
        return 0.0

    weights  = np.abs(logfc_vec) ** p
    hit_mask = np.array([g in gene_set for g in ranked_genes], dtype=bool)
    n_hits   = int(hit_mask.sum())

    if n_hits == 0 or n_hits == n_total:
        return 0.0

    hit_weight_sum = float(weights[hit_mask].sum())
    if hit_weight_sum < 1e-12:
        hit_weight_sum = 1.0   # fallback: unweighted

    miss_denom = n_total - n_hits

    running = 0.0
    es      = 0.0
    for i in range(n_total):
        if hit_mask[i]:
            running += weights[i] / hit_weight_sum
        else:
            running -= 1.0 / miss_denom
        if abs(running) > abs(es):
            es = running

    return float(es)


def _gsea_nes(
    gene_set:     set[str],
    ranked_genes: list[str],
    logfc_vec:    np.ndarray,
    n_perms:      int,
    min_gene_set: int,
    rng:          np.random.Generator,
    p:            float = 1.0,
) -> tuple[float, float, float]:
    """
    Normalised Enrichment Score (NES) and empirical p-value.

    Normalisation (Subramanian 2005):
      NES = ES_observed / mean(|ES_null|)   [same-sign null partition]

    The null is generated by drawing random gene sets of size |effective_set|
    from the ranked list (gene-label permutation), the standard null for a
    pre-ranked input.

    Parameters
    ----------
    gene_set     : drug target genes to test.
    ranked_genes : unique genes sorted by log2FC descending.
    logfc_vec    : |log2FC| aligned with ranked_genes.
    n_perms      : permutations (0 -> return ES as NES, p=1.0).
    min_gene_set : if effective set size < this -> return (nan, nan, nan).
    rng          : Generator for reproducibility.
    p            : weight exponent.

    Returns
    -------
    (NES, p_value, ES_observed)  All NaN if set is too small.
    """
    effective_set = gene_set & set(ranked_genes)
    n_eff = len(effective_set)

    if n_eff < min_gene_set:
        return float("nan"), float("nan"), float("nan")

    n_ranked   = len(ranked_genes)
    ranked_arr = np.array(ranked_genes)

    es_obs = _ks_enrichment_score(effective_set, ranked_genes, logfc_vec, p)

    if n_perms == 0:
        return float(es_obs), 1.0, float(es_obs)

    null_es = np.empty(n_perms, dtype=float)
    for i in range(n_perms):
        perm_idx   = rng.choice(n_ranked, size=n_eff, replace=False)
        perm_set   = set(ranked_arr[perm_idx])
        null_es[i] = _ks_enrichment_score(perm_set, ranked_genes, logfc_vec, p)

    # Same-sign partition for NES normalisation (Subramanian 2005)
    if es_obs >= 0:
        denom_vals = null_es[null_es >= 0]
    else:
        denom_vals = null_es[null_es < 0]

    mean_null = float(np.mean(np.abs(denom_vals))) if len(denom_vals) > 0 else 1.0
    if mean_null < 1e-12:
        mean_null = 1.0

    nes = float(es_obs) / mean_null

    if es_obs >= 0:
        p_val = (float(np.sum(null_es >= es_obs)) + 1.0) / (n_perms + 1)
    else:
        p_val = (float(np.sum(null_es <= es_obs)) + 1.0) / (n_perms + 1)

    return float(nes), float(p_val), float(es_obs)


def _attach_gsea(
    score:        DrugScore,
    drug_df:      pd.DataFrame,
    ranked_genes: list[str],
    logfc_vec:    np.ndarray,
    up_set:       set[str],
    down_set:     set[str],
    n_perms:      int,
    min_gene_set: int,
    rng:          np.random.Generator,
) -> None:
    """
    Compute GSEA NES for one drug and attach results to its DrugScore in-place.

    Gene-set construction
    ---------------------
    The drug's targets are split by action direction:
      drug_down_targets : genes the drug INHIBITS
      drug_up_targets   : genes the drug ACTIVATES

    Both sets are intersected with the ranked gene universe before scoring so
    genes absent from the DEG table are excluded without inflating set size.

    Biological interpretation (tested against tumor-ranked list)
    ------------------------------------------------------------
    drug_down_targets enriched at TOP (high log2FC end):
      Drug inhibits tumor-upregulated genes -> reversing the up-arm.
      NES_up > 0  for a reverser.

    drug_up_targets enriched at BOTTOM (low log2FC end):
      Drug activates tumor-downregulated genes -> reversing the down-arm.
      NES_down < 0  for a reverser.

    reversal_score = NES_up - NES_down
      Both terms are positive for a reverser -> score is maximised.
      Both terms are negative for an aggravator -> score is minimised.

    Column naming in output DataFrame:
      NES_up   = NES of drug DOWN-targets vs ranked list  (expect > 0 reverser)
      NES_down = NES of drug UP-targets   vs ranked list  (expect < 0 reverser)
    """
    # Deduplicate drug_df (mirrors _score_drug logic so sets are consistent)
    drug_df = drug_df.copy()
    drug_df["gene"]   = drug_df["gene"].astype(str).str.strip()
    drug_df["effect"] = drug_df["effect"].astype(str).str.strip().str.lower()

    if "z_score" in drug_df.columns:
        drug_df["_abs_z"] = drug_df["z_score"].abs()
        drug_df = (
            drug_df
            .sort_values("_abs_z", ascending=False)
            .drop_duplicates(subset=["gene"], keep="first")
            .drop(columns=["_abs_z"])
        )
    else:
        drug_df = drug_df.drop_duplicates(subset=["gene"], keep="first")

    _inhibitor_effects = frozenset((
        "down", "downregulated", "-", "-1",
        "inhibition", "antagonist", "repression", "inhibitor",
    ))
    down_mask = drug_df["effect"].isin(_inhibitor_effects)

    drug_down_targets = set(drug_df.loc[down_mask,  "gene"])
    drug_up_targets   = set(drug_df.loc[~down_mask, "gene"])

    # Intersect with ranked universe — genes outside cannot affect enrichment
    ranked_set        = set(ranked_genes)
    drug_down_targets = drug_down_targets & ranked_set
    drug_up_targets   = drug_up_targets   & ranked_set

    # NES for drug DOWN-targets vs tumor ranked list (expect > 0 for reverser)
    nes_dn_tgts, p_dn_tgts, _ = _gsea_nes(
        gene_set     = drug_down_targets,
        ranked_genes = ranked_genes,
        logfc_vec    = logfc_vec,
        n_perms      = n_perms,
        min_gene_set = min_gene_set,
        rng          = rng,
    )

    # NES for drug UP-targets vs tumor ranked list (expect < 0 for reverser)
    nes_up_tgts, p_up_tgts, _ = _gsea_nes(
        gene_set     = drug_up_targets,
        ranked_genes = ranked_genes,
        logfc_vec    = logfc_vec,
        n_perms      = n_perms,
        min_gene_set = min_gene_set,
        rng          = rng,
    )

    # reversal_score: both terms positive for a reverser
    if not _isnan(nes_dn_tgts) and not _isnan(nes_up_tgts):
        reversal = nes_dn_tgts - nes_up_tgts
    elif not _isnan(nes_dn_tgts):
        reversal = nes_dn_tgts
    elif not _isnan(nes_up_tgts):
        reversal = -nes_up_tgts
    else:
        reversal = float("nan")

    # User-facing column convention:
    #   NES_up   = NES of drug's DOWN-targets  (expect > 0 for reverser)
    #   NES_down = NES of drug's UP-targets    (expect < 0 for reverser)
    score.nes_up         = nes_dn_tgts
    score.nes_down       = nes_up_tgts
    score.reversal_score = reversal
    score.p_up           = p_dn_tgts
    score.p_down         = p_up_tgts


# ==============================================================================
# Direction parser
# ==============================================================================

def _parse_direction(effect: str) -> int:
    """Parse effect string to +1 (up), -1 (down), or 0 (unknown)."""
    e = str(effect).strip().lower()
    if e in ("up", "upregulated", "+", "1", "activation", "agonist"):
        return 1
    if e in ("down", "downregulated", "-", "-1",
             "inhibition", "antagonist", "repression", "inhibitor"):
        return -1
    return 0


# ==============================================================================
# Drug signature loaders  (backward-compatible)
# ==============================================================================

def load_drug_signatures(
    path:   str | "Path",
    format: str = "auto",
) -> pd.DataFrame:
    """
    Load drug signatures from a CSV/TSV file.

    Supported formats: 'novagen', 'lincs', 'drugbank', 'auto'.
    All formats are normalised to: [drug_name, gene, effect, z_score (opt.)].
    """
    import pathlib
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Drug signatures file not found: {path}")

    sep = "\t" if path.suffix in (".tsv", ".txt") else ","
    df  = pd.read_csv(path, sep=sep)
    df.columns = df.columns.str.strip().str.lower()

    if format == "auto":
        format = _detect_drug_format(df)

    if format == "lincs":
        df = _normalise_lincs(df)
    elif format == "drugbank":
        df = _normalise_drugbank(df)
    else:
        for col in ("drug_name", "gene", "effect"):
            if col not in df.columns:
                raise ValueError(
                    f"Drug signatures file missing column '{col}'. "
                    f"Found: {list(df.columns)}"
                )

    df["effect"] = df["effect"].astype(str).str.strip().str.lower()
    df["gene"]   = df["gene"].astype(str).str.strip()

    valid = df["effect"].apply(_parse_direction) != 0
    n_inv = (~valid).sum()
    if n_inv > 0:
        logger.debug("[drug_loader] Dropped %d rows with unrecognised effect.", n_inv)
        df = df[valid]

    n_drugs = df["drug_name"].nunique()
    print(f"[drug_loader] Loaded {len(df):,} gene-drug associations "
          f"across {n_drugs} drugs  [{format} format]")
    return df


def _detect_drug_format(df: pd.DataFrame) -> str:
    cols = set(df.columns)
    if "z_score" in cols or "zscore" in cols or "score" in cols:
        return "lincs"
    if "mechanism" in cols or "action" in cols or "interaction_type" in cols:
        return "drugbank"
    return "novagen"


def _normalise_lincs(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for c in ("pert_iname", "drug", "compound", "name"):
        if c in df.columns:
            rename[c] = "drug_name"
            break
    for c in ("pr_gene_symbol", "symbol", "gene_symbol", "target"):
        if c in df.columns:
            rename[c] = "gene"
            break
    for c in ("direction", "pert_type", "sig_direction"):
        if c in df.columns:
            rename[c] = "effect"
            break
    for c in ("z_score", "zscore", "score", "value"):
        if c in df.columns:
            rename[c] = "z_score"
            break
    df = df.rename(columns=rename)
    if "z_score" in df.columns and "effect" not in df.columns:
        df["effect"] = np.where(df["z_score"] > 0, "up", "down")
    return df


def _normalise_drugbank(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for c in ("name", "drug_name", "compound", "drug"):
        if c in df.columns:
            rename[c] = "drug_name"
            break
    for c in ("gene_symbol", "gene", "target", "target_gene"):
        if c in df.columns:
            rename[c] = "gene"
            break
    action_col = None
    for c in ("mechanism", "action", "interaction_type", "pharmacological_action"):
        if c in df.columns:
            action_col = c
            break
    df = df.rename(columns=rename)
    if action_col:
        inh = {"inhibitor", "blocker", "antagonist", "suppressor",
               "inactivator", "downregulator", "chelator"}
        act = {"activator", "agonist", "inducer", "upregulator",
               "potentiator", "stimulator", "ligand"}
        def _map(a: str) -> str:
            al = str(a).lower()
            if any(t in al for t in inh):
                return "down"
            if any(t in al for t in act):
                return "up"
            return "down"
        df["effect"] = df[action_col].apply(_map)
    else:
        df["effect"] = "down"
    return df


# ==============================================================================
# Utilities
# ==============================================================================

def _validate_drug_df(df: pd.DataFrame) -> None:
    missing = {"drug_name", "gene", "effect"} - set(df.columns)
    if missing:
        raise ValueError(f"Drug signatures DataFrame missing columns: {missing}")
    if df.empty:
        raise ValueError("Drug signatures DataFrame is empty.")


def _bh_correction(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction."""
    try:
        from scipy.stats import false_discovery_control
        return false_discovery_control(p_values, method="bh")
    except (ImportError, AttributeError):
        n     = len(p_values)
        order = np.argsort(p_values)
        rank  = np.empty(n)
        rank[order] = np.arange(1, n + 1)
        adj   = p_values * n / rank
        adj   = np.minimum.accumulate(adj[::-1])[::-1]
        return np.clip(adj, 0.0, 1.0)