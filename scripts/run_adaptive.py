from __future__ import annotations

import argparse
import sys
from io import StringIO
from pathlib import Path
from contextlib import contextmanager

import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_SRC  = _ROOT / "src"
sys.path.insert(0, str(_SRC))

from differential_expression import run_differential_expression
from drug_database import load_all_databases
from adaptive_controller import AdaptiveParameterController

@contextmanager
def _quiet():
    old = sys.stdout
    sys.stdout = StringIO()
    try:
        yield
    finally:
        sys.stdout = old

def _load_local(counts_path: Path, metadata_path: Path):
    if not counts_path.exists():
        raise FileNotFoundError(f"Counts not found: {counts_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    expr = pd.read_csv(counts_path, index_col=0)
    meta = pd.read_csv(metadata_path, index_col=0)
    meta.columns = [c.strip().lower() for c in meta.columns]

    if "sample_type" not in meta.columns:
        raise ValueError("metadata must contain 'sample_type' column")

    meta["sample_type"] = meta["sample_type"].str.lower().str.strip()

    n_t = (meta["sample_type"] == "tumor").sum()
    n_n = (meta["sample_type"] == "normal").sum()

    print(f"  Expression : {expr.shape[0]:,} genes × {expr.shape[1]} samples")
    print(f"  Tumor      : {n_t}   Normal : {n_n}")

    return expr, meta

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", default="data/expression_matrix.csv")
    parser.add_argument("--metadata", default="data/metadata.csv")
    parser.add_argument("--output", default=None)
    parser.add_argument("--fast", action="store_true")

    args = parser.parse_args()

    print("=" * 60)
    print("NOVAGEN ADAPTIVE CONTROLLER")
    print("=" * 60)

    # Load data
    expr, meta = _load_local(Path(args.counts), Path(args.metadata))

    print("\n[1/3] Running DEG analysis...")

    with _quiet():
        # 🔥 FIX: method param kaldırıldı
        deg_table = run_differential_expression(expr, meta)

    print(f"  Total genes: {len(deg_table)}")
    print(f"  Significant (FDR<0.05): {(deg_table['p_adj'] < 0.05).sum()}")

    print("\n[2/3] Loading drug database...")

    with _quiet():
        drug_db = load_all_databases(data_dir="data", use_apis=False)

    print(f"  Drugs: {drug_db['drug_name'].nunique()}")

    print("\n[3/3] Running adaptive search...")

    if args.fast:
        fdr_grid = [0.05, 0.1]
        logfc_grid = [0.5, 1.0]
        top_n_grid = [100, 200]
        min_overlap_grid = [5, 10]
    else:
        fdr_grid = [0.01, 0.05, 0.1]
        logfc_grid = [0.5, 1.0, 1.5]
        top_n_grid = [100, 200, 300]
        min_overlap_grid = [5, 10, 15]

    controller = AdaptiveParameterController(
        fdr_grid=fdr_grid,
        logfc_grid=logfc_grid,
        top_n_grid=top_n_grid,
        min_overlap_grid=min_overlap_grid,
        target_deg_min=200,
        target_deg_max=2000,
        verbose=True
    )

    best = controller.fit(deg_table, drug_db)

    print("\nBEST CONFIG:")
    print(best.summary())

    print("\nTOP DRUGS:")
    print(best.top_drugs.head(10))

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        best.top_drugs.to_csv(args.output, index=False)
        print(f"\nSaved to {args.output}")

if __name__ == "__main__":
    main()