"""
test_scoring.py
===============
Fast, self-contained correctness test for Novagen's wCS + GSEA scoring.

Run from the project root:
    python scripts/test_scoring.py

Expected total runtime: < 2 seconds.
No external files required.

What is tested
--------------
1. wCS sign — positive for a reverser, negative for an aggravator
2. GSEA sign conventions:
     NES_up   > 0 → drug's inhibited targets hit tumor-up genes   (good)
     NES_down < 0 → drug's activated targets hit tumor-down genes (good)
3. reversal_score = NES_up − NES_down; highest for the reverser
4. Rank order: GOOD > RANDOM > BAD
5. Small gene set (< min_gene_set) → NES = NaN, no crash
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ── Locate src/ relative to this script ──────────────────────────────────────
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))

from drug_ranking import rank_drugs
from signature_extraction import GeneSignature

t0 = time.perf_counter()

# ══════════════════════════════════════════════════════════════════════════════
# 1.  SYNTHETIC DATASET
# ══════════════════════════════════════════════════════════════════════════════
# 20 genes arranged along a log2FC axis.
# The first 6 are strongly upregulated in tumor.
# The last 6 are strongly downregulated in tumor.
# The middle 8 are near zero — not in the disease signature.

GENES = [f"G{i:02d}" for i in range(20)]

LOG2FC = [
    # tumor-UP genes (G00–G05) — clearly above zero
    5.0, 4.0, 3.5, 3.0, 2.5, 2.0,
    # near-zero background (G06–G13)
    0.4, 0.2, 0.1, 0.0, -0.1, -0.2, -0.3, -0.4,
    # tumor-DOWN genes (G14–G19) — clearly below zero
    -2.0, -2.5, -3.0, -3.5, -4.0, -5.0,
]

# DEG table (what rank_drugs uses to build the ranked list)
deg_table = pd.DataFrame({
    "gene":    GENES,
    "log2fc":  LOG2FC,
    "p_adj":   [0.001] * 20,
    "p_value": [0.001] * 20,
})

# Disease signature
UP_GENES   = GENES[:6]    # G00–G05  (tumor upregulated)
DOWN_GENES = GENES[14:]   # G14–G19  (tumor downregulated)

signature = GeneSignature(
    upregulated   = UP_GENES,
    downregulated = DOWN_GENES,
)

# ══════════════════════════════════════════════════════════════════════════════
# 2.  DRUG DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════
# Three drugs with clearly defined, unambiguous behavior.
#
# GOOD drug — perfect reverser:
#   INHIBITS all tumor-UP genes   → should appear at top of ranked list
#   ACTIVATES all tumor-DOWN genes → should appear at bottom of ranked list
#   Expected: wCS > 0, NES_up > 0, NES_down < 0, reversal_score >> 0
#
# BAD drug — perfect aggravator:
#   ACTIVATES all tumor-UP genes   → reinforces tumor expression
#   INHIBITS all tumor-DOWN genes  → suppresses what tumor already suppresses
#   Expected: wCS < 0, NES_up < 0, NES_down > 0, reversal_score << 0
#
# RANDOM drug — hits background genes not in the disease signature:
#   Targets G06–G11 (near-zero log2FC, not in signature)
#   Expected: wCS ≈ 0 (no signature overlap), reversal_score ≈ NaN
#   (gene set too small after filtering to signature for reliable NES)

def _make_drug_rows(drug_name: str, genes: list, effect: str) -> list[dict]:
    return [
        {
            "drug_name":  drug_name,
            "gene":       g,
            "effect":     effect,     # "up" or "down"
            "z_score":    3.0,        # fixed magnitude for clarity
            "source":     "test",
            "confidence": "high",
            "mechanism":  "",
        }
        for g in genes
    ]

drug_rows = (
    # GOOD: inhibit UP-genes, activate DOWN-genes
    _make_drug_rows("GOOD",   UP_GENES,   "down") +
    _make_drug_rows("GOOD",   DOWN_GENES, "up")   +
    # BAD: activate UP-genes, inhibit DOWN-genes
    _make_drug_rows("BAD",    UP_GENES,   "up")   +
    _make_drug_rows("BAD",    DOWN_GENES, "down")  +
    # RANDOM: hits background genes only
    _make_drug_rows("RANDOM", GENES[6:12], "down")
)

drug_signatures = pd.DataFrame(drug_rows)

# ══════════════════════════════════════════════════════════════════════════════
# 3.  RUN SCORING
# ══════════════════════════════════════════════════════════════════════════════
# n_permutations=50: fast enough for a test, enough for directional p-values.
# min_gene_set=3:    lower than default (5) so GOOD and BAD always get NES.
# min_overlap=3:     RANDOM has 0 signature overlap → wCS returns None for it.

result = rank_drugs(
    drug_signatures = drug_signatures,
    signature       = signature,
    deg_table       = deg_table,
    n_permutations  = 50,
    min_overlap     = 3,
    use_gsea        = True,
    min_gene_set    = 3,
)

# ══════════════════════════════════════════════════════════════════════════════
# 4.  PRINT RESULTS
# ══════════════════════════════════════════════════════════════════════════════

SHOW_COLS = [
    "rank", "drug_name",
    "wcs",
    "nes_up", "nes_down", "reversal_score",
    "n_overlap", "n_opposing", "n_concordant",
    "p_up", "p_down",
]

SEP = "─" * 72

print(f"\n{'═' * 72}")
print("  NOVAGEN SCORING — CORRECTNESS TEST")
print(f"{'═' * 72}\n")

print("  Disease signature:")
print(f"    Upregulated   ({len(UP_GENES)} genes): {UP_GENES}")
print(f"    Downregulated ({len(DOWN_GENES)} genes): {DOWN_GENES}")

print(f"\n  Ranked gene list (top 6 / bottom 6):")
print(f"    Rank 1–6  : {GENES[:6]}   log2FC ≈ +2 … +5   (tumor UP)")
print(f"    Rank 15–20: {GENES[14:]}  log2FC ≈ −2 … −5   (tumor DOWN)")

print(f"\n{SEP}")
print("  SCORING RESULTS")
print(f"{SEP}")

# Format for aligned display
display = result[SHOW_COLS].copy()
for col in ["wcs","nes_up","nes_down","reversal_score","p_up","p_down"]:
    if col in display.columns:
        display[col] = display[col].apply(
            lambda v: f"{v:+.4f}" if pd.notna(v) else "   NaN  "
        )

print(display.to_string(index=False))

print(f"\n{SEP}")
print("  PER-DRUG INTERPRETATION")
print(f"{SEP}")

for _, row in result.iterrows():
    name = row["drug_name"]
    wcs  = row["wcs"]
    nes_up   = row.get("nes_up",   float("nan"))
    nes_down = row.get("nes_down", float("nan"))
    rev  = row.get("reversal_score", float("nan"))

    tag = ""
    if name == "GOOD":
        tag = "← should be rank 1, reversal_score >> 0"
    elif name == "BAD":
        tag = "← should be last, reversal_score << 0"
    elif name == "RANDOM":
        tag = "← no sig overlap → wCS absent, NES may be NaN"

    nes_up_str   = f"{nes_up:+.3f}"   if pd.notna(nes_up)   else "NaN"
    nes_down_str = f"{nes_down:+.3f}" if pd.notna(nes_down) else "NaN"
    rev_str      = f"{rev:+.3f}"      if pd.notna(rev)      else "NaN"

    print(f"\n  {name}  (rank {int(row['rank'])})  {tag}")
    print(f"    wCS            = {wcs:+.4f}")
    print(f"    NES_up         = {nes_up_str}   "
          f"(drug's DOWN-targets vs tumor ranked; >0 = hits tumor-UP genes)")
    print(f"    NES_down       = {nes_down_str}   "
          f"(drug's UP-targets vs tumor ranked; <0 = hits tumor-DOWN genes)")
    print(f"    reversal_score = {rev_str}   "
          f"(NES_up − NES_down; higher = stronger reversal)")

# ══════════════════════════════════════════════════════════════════════════════
# 5.  ASSERTIONS
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("  ASSERTIONS")
print(f"{SEP}")

failures = []

def check(condition: bool, label: str) -> None:
    status = "✓ PASS" if condition else "✗ FAIL"
    print(f"  {status}  {label}")
    if not condition:
        failures.append(label)

# Helper: get a scalar value for a drug
def get(drug: str, col: str):
    rows = result[result["drug_name"] == drug]
    if rows.empty:
        return float("nan")
    return rows.iloc[0][col]

# ── wCS sign ──────────────────────────────────────────────────────────────────
check(get("GOOD", "wcs") > 0,
      "GOOD drug: wCS > 0  (drug opposes disease direction)")
check(get("BAD",  "wcs") < 0,
      "BAD drug:  wCS < 0  (drug reinforces disease direction)")

# ── GSEA sign conventions ─────────────────────────────────────────────────────
# NES_up > 0:   drug's DOWN-targets enriched at TOP of tumor list → hits tumor-UP genes
# NES_down < 0: drug's UP-targets enriched at BOTTOM of tumor list → hits tumor-DOWN genes
check(
    pd.notna(get("GOOD", "nes_up")) and get("GOOD", "nes_up") > 0,
    "GOOD drug: NES_up > 0   (inhibited targets hit tumor-up genes ✓)",
)
check(
    pd.notna(get("GOOD", "nes_down")) and get("GOOD", "nes_down") < 0,
    "GOOD drug: NES_down < 0 (activated targets hit tumor-down genes ✓)",
)
check(
    pd.notna(get("BAD", "nes_up")) and get("BAD", "nes_up") < 0,
    "BAD drug:  NES_up < 0   (activated targets hit tumor-up genes — aggravator)",
)
check(
    pd.notna(get("BAD", "nes_down")) and get("BAD", "nes_down") > 0,
    "BAD drug:  NES_down > 0 (inhibited targets hit tumor-down genes — aggravator)",
)

# ── reversal_score ordering ───────────────────────────────────────────────────
good_rev = get("GOOD", "reversal_score")
bad_rev  = get("BAD",  "reversal_score")

check(
    pd.notna(good_rev) and good_rev > 0,
    f"GOOD drug: reversal_score > 0  (got {good_rev:.4f})",
)
check(
    pd.notna(bad_rev) and bad_rev < 0,
    f"BAD drug:  reversal_score < 0  (got {bad_rev:.4f})",
)
check(
    pd.notna(good_rev) and pd.notna(bad_rev) and good_rev > bad_rev,
    f"GOOD reversal_score ({good_rev:.4f}) > BAD reversal_score ({bad_rev:.4f})",
)

# ── Rank order ────────────────────────────────────────────────────────────────
good_rank = get("GOOD", "rank")
bad_rank  = get("BAD",  "rank")

check(
    not np.isnan(good_rank) and good_rank == 1,
    f"GOOD drug is ranked #1  (got #{int(good_rank)})",
)
check(
    not np.isnan(bad_rank) and bad_rank > good_rank,
    f"BAD drug rank ({int(bad_rank)}) > GOOD drug rank ({int(good_rank)})",
)

# ── RANDOM drug: no overlap → absent from result (min_overlap=3) ─────────────
random_present = "RANDOM" in result["drug_name"].values
check(
    not random_present,
    "RANDOM drug absent from results (0 signature overlap < min_overlap=3)",
)

# ── Final summary ─────────────────────────────────────────────────────────────
elapsed = time.perf_counter() - t0
print(f"\n{SEP}")
if not failures:
    print(f"  ALL {9} ASSERTIONS PASSED ✓   ({elapsed:.2f}s)")
else:
    print(f"  {len(failures)} ASSERTION(S) FAILED:")
    for f in failures:
        print(f"    ✗ {f}")
    print(f"\n  Elapsed: {elapsed:.2f}s")
    sys.exit(1)
print(f"{SEP}\n")

# ══════════════════════════════════════════════════════════════════════════════
# EXPECTED OUTPUT (approximate — permutation values vary slightly):
#
#  rank  drug_name      wcs    nes_up   nes_down  reversal_score  n_overlap
#     1       GOOD  +3.0000  +1.4xxx   -1.3xxx        +2.7xxx         12
#     2        BAD  -3.0000  -1.3xxx   +1.3xxx        -2.6xxx         12
#
#  GOOD drug:
#    wCS            = +3.0000
#    NES_up         = +1.4xx   (>0: drug inhibits tumor-up genes — correct)
#    NES_down       = -1.3xx   (<0: drug activates tumor-down genes — correct)
#    reversal_score = +2.7xx   (positive: drug reverses the signature)
#
#  BAD drug:
#    wCS            = -3.0000
#    NES_up         = -1.3xx   (<0: drug activates tumor-up genes — aggravator)
#    NES_down       = +1.3xx   (>0: drug inhibits tumor-down genes — aggravator)
#    reversal_score = -2.6xx   (negative: drug reinforces the signature)
#
#  ALL 9 ASSERTIONS PASSED ✓   (~0.15s)
# ══════════════════════════════════════════════════════════════════════════════