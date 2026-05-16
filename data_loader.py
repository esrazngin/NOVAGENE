"""
data_loader.py
==============
Responsible for reading all input data files and returning validated
pandas DataFrames to the rest of the pipeline.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


# ── Public API ────────────────────────────────────────────────────────────────

def load_expression_matrix(path: str | Path) -> pd.DataFrame:
    """
    Load a gene expression count matrix.

    Expected format
    ---------------
    - Row index  : gene identifiers  (column name: 'gene')
    - Columns    : sample identifiers

    Returns
    -------
    pd.DataFrame  shape (n_genes, n_samples), dtype float64
    """
    path = Path(path)
    _require_file(path)

    df = pd.read_csv(path, index_col=0)
    df.index.name = "gene"
    df = df.astype(float)

    if df.empty:
        raise ValueError(f"Expression matrix at '{path}' is empty.")

    print(f"[data_loader] Expression matrix loaded: "
          f"{df.shape[0]} genes × {df.shape[1]} samples")
    return df


def load_metadata(path: str | Path) -> pd.DataFrame:
    """
    Load sample metadata.

    Expected columns
    ----------------
    sample_id   : matches column names in the expression matrix
    sample_type : 'tumor' or 'normal'

    Returns
    -------
    pd.DataFrame  indexed by sample_id
    """
    path = Path(path)
    _require_file(path)

    df = pd.read_csv(path)
    _require_columns(df, ["sample_id", "sample_type"], path)

    df["sample_type"] = df["sample_type"].str.strip().str.lower()
    allowed = {"tumor", "normal"}
    bad = set(df["sample_type"].unique()) - allowed
    if bad:
        raise ValueError(
            f"Unknown sample_type value(s) in '{path}': {bad}. "
            f"Allowed: {allowed}"
        )

    df = df.set_index("sample_id")

    tumor_n  = (df["sample_type"] == "tumor").sum()
    normal_n = (df["sample_type"] == "normal").sum()
    print(f"[data_loader] Metadata loaded: {tumor_n} tumor / {normal_n} normal samples")
    return df


def load_drug_signatures(path: str | Path) -> pd.DataFrame:
    """
    Load the drug–gene signature table.

    Expected columns
    ----------------
    drug_name : name of the drug / compound
    gene      : gene symbol / identifier affected by the drug
    effect    : 'up' or 'down'

    Returns
    -------
    pd.DataFrame  with columns [drug_name, gene, effect]
    """
    path = Path(path)
    _require_file(path)

    df = pd.read_csv(path)
    _require_columns(df, ["drug_name", "gene", "effect"], path)

    df["effect"] = df["effect"].str.strip().str.lower()
    allowed = {"up", "down"}
    bad = set(df["effect"].unique()) - allowed
    if bad:
        raise ValueError(
            f"Unknown effect value(s) in '{path}': {bad}. Allowed: {allowed}"
        )

    n_drugs = df["drug_name"].nunique()
    print(f"[data_loader] Drug signatures loaded: "
          f"{len(df)} gene–drug associations across {n_drugs} drugs")
    return df


# ── Helpers ───────────────────────────────────────────────────────────────────

def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: '{path}'")


def _require_columns(df: pd.DataFrame, columns: list[str], path: Path) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"File '{path}' is missing required column(s): {missing}. "
            f"Found: {list(df.columns)}"
        )