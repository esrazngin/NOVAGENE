"""
convert_lincs_raw.py
====================
Convert LINCS GSE70138 Level-5 GCTX data into a Novagen-compatible flat CSV.

Input files (all in data/drug_databases/lincs_raw/):
  GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz
  GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz
  GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz

Output:
  data/drug_databases/lincs_signatures.csv
  Columns: pert_iname, gene, effect, z_score
  (Matches Novagen load_lincs Format B — picked up automatically by the pipeline)

Requirements:
  pip install h5py

Usage:
  python scripts/convert_lincs_raw.py
  python scripts/convert_lincs_raw.py --cell-line A375
  python scripts/convert_lincs_raw.py --top-n 100
  python scripts/convert_lincs_raw.py --cell-line A375 --top-n 75 --chunk 500
  python scripts/convert_lincs_raw.py --help

Why h5py and not cmapPy?
  cmapPy loads the full matrix into memory before any filtering (>20 GB for
  the full GCTX). h5py lets us read one column (one signature) at a time,
  keeping peak memory under ~500 MB regardless of matrix size.
"""

from __future__ import annotations

import argparse
import gzip
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level   = logging.INFO,
    format  = "[%(levelname)s] %(message)s",
    handlers = [logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
_HERE        = Path(__file__).resolve().parent
_ROOT        = _HERE.parent
_RAW_DIR     = _ROOT / "data" / "drug_databases" / "lincs_raw"
_OUT_PATH    = _ROOT / "data" / "drug_databases" / "lincs_signatures.csv"

_DEFAULT_TOP_N      = 50     # top-N up AND top-N down genes per signature
_DEFAULT_CHUNK      = 200    # signatures per h5py read batch (memory control)
_DEFAULT_CELL_LINE  = None   # None = all cell lines; e.g. "A375", "PC3", "MCF7"

# Compound perturbation type in LINCS sig_info
_COMPOUND_PERT_TYPE = "trt_cp"

# GCTX internal HDF5 paths (stable across all GEO LINCS releases)
_H5_MATRIX   = "/0/DATA/0/matrix"
_H5_ROW_IDS  = "/0/META/ROW/id"
_H5_COL_IDS  = "/0/META/COL/id"


# ---------------------------------------------------------------------------
# Step 1 — Read metadata files
# ---------------------------------------------------------------------------

def _read_gz_tsv(path: Path, label: str) -> pd.DataFrame:
    """Read a gzip-compressed TSV, or a plain TSV if not gzipped."""
    log.info("Reading %s: %s", label, path.name)
    try:
        if path.suffix.lower() == ".gz":
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                df = pd.read_csv(fh, sep="\t", low_memory=False, comment="#")
        else:
            with open(path, "rt", encoding="utf-8", errors="replace") as fh:
                df = pd.read_csv(fh, sep="\t", low_memory=False, comment="#")

        log.info("  → %d rows × %d columns", len(df), len(df.columns))
        return df
    except Exception as exc:
        raise RuntimeError(f"Cannot read {path}: {exc}") from exc


def load_sig_info(raw_dir: Path) -> pd.DataFrame:
    """
    Load sig_info: maps sig_id → pert_iname, pert_type, cell_id, dose, time.
    Returns DataFrame indexed by sig_id.
    """
    candidates = sorted(raw_dir.glob("*sig_info*.txt.gz")) + \
                 sorted(raw_dir.glob("*sig_info*.txt"))
    if not candidates:
        raise FileNotFoundError(
            f"No sig_info file found in {raw_dir}. "
            "Expected: *sig_info*.txt.gz"
        )
    df = _read_gz_tsv(candidates[0], "sig_info")
    df.columns = df.columns.str.strip().str.lower()

    required = {"sig_id", "pert_iname", "pert_type"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(
            f"sig_info missing required columns: {missing}. "
            f"Available: {list(df.columns)}"
        )
    return df.set_index("sig_id")


def load_gene_info(raw_dir: Path) -> pd.DataFrame:
    """
    Load gene_info: maps pr_gene_id (Entrez int) → pr_gene_symbol (HGNC).
    Returns DataFrame indexed by string Entrez ID.
    """
    candidates = sorted(raw_dir.glob("*gene_info*.txt.gz")) + \
                 sorted(raw_dir.glob("*gene_info*.txt"))
    if not candidates:
        raise FileNotFoundError(
            f"No gene_info file found in {raw_dir}. "
            "Expected: *gene_info*.txt.gz"
        )
    df = _read_gz_tsv(candidates[0], "gene_info")
    df.columns = df.columns.str.strip().str.lower()

    if "pr_gene_id" not in df.columns or "pr_gene_symbol" not in df.columns:
        raise ValueError(
            f"gene_info missing 'pr_gene_id' or 'pr_gene_symbol'. "
            f"Available: {list(df.columns)}"
        )
    # Store Entrez IDs as strings (HDF5 row IDs are also strings)
    df["pr_gene_id"] = df["pr_gene_id"].astype(str).str.strip()
    return df.set_index("pr_gene_id")


# ---------------------------------------------------------------------------
# Step 2 — Select target signatures
# ---------------------------------------------------------------------------

def select_signatures(
    sig_info:   pd.DataFrame,
    cell_line:  str | None,
) -> pd.DataFrame:
    """
    Filter sig_info to small-molecule compound perturbations.
    Optionally restrict to a single cell line.

    Returns a sub-DataFrame still indexed by sig_id.
    """
    # Filter by perturbation type
    mask_cp = sig_info["pert_type"].str.strip().str.lower() == _COMPOUND_PERT_TYPE
    sigs = sig_info[mask_cp].copy()
    log.info(
        "Compound signatures (pert_type=%s): %d / %d total",
        _COMPOUND_PERT_TYPE, len(sigs), len(sig_info),
    )

    if cell_line:
        before = len(sigs)
        sigs   = sigs[sigs["cell_id"].str.strip().str.upper() == cell_line.upper()]
        log.info("Cell-line filter (%s): %d → %d signatures", cell_line, before, len(sigs))

    if sigs.empty:
        raise ValueError(
            f"No signatures remain after filtering. "
            f"cell_line={cell_line!r}, pert_type={_COMPOUND_PERT_TYPE!r}. "
            f"Available cell lines: "
            f"{sorted(sig_info['cell_id'].dropna().unique())[:20]}"
        )

    return sigs


# ---------------------------------------------------------------------------
# Step 3 — Open GCTX and validate structure
# ---------------------------------------------------------------------------

def open_gctx(raw_dir: Path):
    """
    Open the GCTX file with h5py and return (h5file, matrix_path, gene_ids, col_ids).

    GCTX is an HDF5 file. The Level-5 matrix layout is:
      /0/DATA/0/matrix  : float32 array  [n_genes × n_signatures]  (Fortran/column-major)
      /0/META/ROW/id    : bytes array    [n_genes]   Entrez gene IDs
      /0/META/COL/id    : bytes array    [n_signatures]  sig_ids
    """
    try:
        import h5py
    except ImportError:
        raise ImportError(
            "h5py is required to read GCTX files.\n"
            "Install with:  pip install h5py"
        )

    # Find the GCTX file (may or may not be .gz)
    candidates = (
        sorted(raw_dir.glob("*.gctx"))
        + sorted(raw_dir.glob("*.gctx.gz"))
        + sorted(raw_dir.glob("*Level5*.gctx*"))
    )
    if not candidates:
        raise FileNotFoundError(
            f"No GCTX file found in {raw_dir}. "
            "Expected: *.gctx or *.gctx.gz"
        )

    gctx_path = candidates[0]
    log.info("Opening GCTX: %s  (%s MB)",
             gctx_path.name,
             f"{gctx_path.stat().st_size / 1e6:.0f}")

    # h5py can read gzipped HDF5 directly if the HDF5 library supports it,
    # but for safety we advise uncompressing first if it fails.
    try:
        h5f = h5py.File(gctx_path, "r")
    except OSError as exc:
        raise OSError(
            f"Cannot open {gctx_path.name} with h5py: {exc}\n"
            "If the file is gzip-compressed at the outer level (not HDF5 internal "
            "compression), decompress it first:\n"
            f"  gzip -d {gctx_path}\n"
            "Then re-run this script."
        ) from exc

    # Validate expected HDF5 paths
    for path in (_H5_MATRIX, _H5_ROW_IDS, _H5_COL_IDS):
        if path not in h5f:
            h5f.close()
            raise ValueError(
                f"Expected HDF5 path '{path}' not found in GCTX. "
                "Available top-level groups: "
                + str(list(h5f.keys()))
            )

    # Decode row IDs (gene Entrez IDs as strings)
    raw_row_ids = h5f[_H5_ROW_IDS][:]
    gene_ids    = [
        x.decode("utf-8") if isinstance(x, bytes) else str(x)
        for x in raw_row_ids
    ]

    # Decode column IDs (sig_ids)
    raw_col_ids = h5f[_H5_COL_IDS][:]
    col_ids     = [
        x.decode("utf-8") if isinstance(x, bytes) else str(x)
        for x in raw_col_ids
    ]

    matrix_shape = h5f[_H5_MATRIX].shape
    log.info(
        "GCTX matrix: %d genes × %d signatures",
        matrix_shape[0], matrix_shape[1],
    )

    return h5f, gene_ids, col_ids


# ---------------------------------------------------------------------------
# Step 4 — Convert signatures in memory-safe chunks
# ---------------------------------------------------------------------------

def convert_signatures(
    h5f:         "h5py.File",
    gene_ids:    list[str],
    gctx_col_ids: list[str],
    gene_info:   pd.DataFrame,
    target_sigs: pd.DataFrame,
    top_n:       int,
    chunk_size:  int,
    out_path:    Path,
) -> tuple[int, int]:
    """
    Walk the GCTX column-by-column (in chunks) and write rows to the output CSV.

    For each signature:
      1. Read the z-score vector for that column (one compound × all genes).
      2. Map Entrez gene IDs → HGNC symbols using gene_info.
      3. Keep only the top-N most upregulated and top-N most downregulated genes.
      4. Emit one CSV row per (drug_name, gene) pair.

    The output is written incrementally (append mode per chunk) so peak memory
    is bounded by chunk_size × n_genes × 4 bytes (~30 MB for chunk=200 on
    the 12,328-gene L1000 set).

    Returns (n_sigs_written, n_drugs_written).
    """
    # Build fast look-ups
    # gctx_col_ids → positional index in the matrix
    col_index = {sig_id: idx for idx, sig_id in enumerate(gctx_col_ids)}

    # Entrez ID → HGNC symbol
    entrez_to_symbol = gene_info["pr_gene_symbol"].to_dict()

    # Numpy array of string gene IDs aligned with the GCTX rows
    gene_ids_arr = np.array(gene_ids)

    # Symbols aligned with GCTX rows (None where no mapping exists)
    symbols_arr = np.array([
        entrez_to_symbol.get(g, None) for g in gene_ids
    ])
    valid_gene_mask = np.array([s is not None for s in symbols_arr])
    valid_symbols   = symbols_arr[valid_gene_mask]
    valid_indices   = np.where(valid_gene_mask)[0]

    log.info(
        "Gene mapping: %d / %d genes have HGNC symbols",
        valid_gene_mask.sum(), len(gene_ids),
    )

    # Drug name look-up from sig_info
    sig_to_drug = target_sigs["pert_iname"].to_dict()   # sig_id → pert_iname

    # Identify which GCTX columns we need and their matrix positions
    target_sig_ids = [s for s in target_sigs.index if s in col_index]
    missing        = len(target_sigs) - len(target_sig_ids)
    if missing:
        log.warning(
            "%d target signatures not found in GCTX col IDs (sig_info / GCTX mismatch).",
            missing,
        )
    if not target_sig_ids:
        raise ValueError("No target sig_ids found in GCTX. Cannot proceed.")

    log.info(
        "Processing %d compound signatures (chunk_size=%d, top_n=%d up + %d down) …",
        len(target_sig_ids), chunk_size, top_n, top_n,
    )

    # Prepare output file — write header on first chunk
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_written = False
    n_sigs   = 0
    n_rows   = 0
    drugs_written: set[str] = set()

    matrix_ds = h5f[_H5_MATRIX]
    matrix_shape = matrix_ds.shape
    if matrix_shape[0] == len(gctx_col_ids) and matrix_shape[1] == len(gene_ids):
        matrix_orientation = "sig_by_gene"
        log.info(
            "Matrix orientation: signatures × genes (%d × %d)",
            matrix_shape[0], matrix_shape[1],
        )
    elif matrix_shape[0] == len(gene_ids) and matrix_shape[1] == len(gctx_col_ids):
        matrix_orientation = "gene_by_sig"
        log.info(
            "Matrix orientation: genes × signatures (%d × %d)",
            matrix_shape[0], matrix_shape[1],
        )
    else:
        raise ValueError(
            "Unexpected GCTX matrix shape. "
            f"matrix={matrix_shape}, genes={len(gene_ids)}, sig_ids={len(gctx_col_ids)}"
        )

    t_last_log = time.perf_counter()

    # Process in chunks to limit memory
    for chunk_start in range(0, len(target_sig_ids), chunk_size):
        chunk_sig_ids  = target_sig_ids[chunk_start: chunk_start + chunk_size]
        chunk_col_idxs = np.array([col_index[s] for s in chunk_sig_ids], dtype=int)
        sort_order = np.argsort(chunk_col_idxs)
        chunk_col_idxs_sorted = chunk_col_idxs[sort_order].tolist()
        restore_order = np.argsort(sort_order)

        if matrix_orientation == "sig_by_gene":
            chunk_matrix = matrix_ds[chunk_col_idxs_sorted, :]   # [n_chunk, n_genes]
            chunk_matrix = chunk_matrix[restore_order, :]
            chunk_valid = chunk_matrix[:, valid_indices]     # [n_chunk, n_valid_genes]
        else:
            chunk_matrix = matrix_ds[:, chunk_col_idxs_sorted]   # [n_genes, n_chunk]
            chunk_matrix = chunk_matrix[:, restore_order]
            chunk_valid = chunk_matrix[valid_indices, :]     # [n_valid_genes, n_chunk]

        # Build rows for this chunk
        chunk_rows: list[dict] = []

        for local_idx, sig_id in enumerate(chunk_sig_ids):
            if matrix_orientation == "sig_by_gene":
                z_vec = chunk_valid[local_idx, :].astype(float)  # [n_valid_genes]
            else:
                z_vec = chunk_valid[:, local_idx].astype(float)  # [n_valid_genes]
            drug_name = sig_to_drug.get(sig_id, "")
            if not drug_name or str(drug_name).lower() == "nan":
                continue

            # Select top-N upregulated (highest z_score > 0)
            # and top-N downregulated (lowest z_score < 0)
            sorted_asc  = np.argsort(z_vec)        # ascending
            sorted_desc = sorted_asc[::-1]          # descending

            # Up: top-N highest values
            up_indices   = sorted_desc[:top_n]
            # Down: top-N lowest values (already ascending order gives smallest first)
            down_indices = sorted_asc[:top_n]

            selected_idx = np.concatenate([up_indices, down_indices])
            selected_idx = np.unique(selected_idx)  # remove duplicates at boundary

            for gene_local_idx in selected_idx:
                z    = float(z_vec[gene_local_idx])
                gene = valid_symbols[gene_local_idx]
                if z == 0.0 or gene is None:
                    continue
                chunk_rows.append({
                    "pert_iname": drug_name,
                    "gene":       gene,
                    "effect":     "up" if z > 0 else "down",
                    "z_score":    round(z, 4),
                })

            drugs_written.add(drug_name)
            n_sigs += 1

        if chunk_rows:
            df_chunk = pd.DataFrame(chunk_rows)
            df_chunk.to_csv(
                out_path,
                mode   = "w" if not header_written else "a",
                header = not header_written,
                index  = False,
            )
            header_written = True
            n_rows += len(df_chunk)

        # Progress log every 10 seconds or at the end
        now = time.perf_counter()
        if now - t_last_log >= 10 or (chunk_start + chunk_size) >= len(target_sig_ids):
            pct = min(100, 100 * (chunk_start + len(chunk_sig_ids)) / len(target_sig_ids))
            log.info(
                "  %d / %d sigs  (%.0f%%)  |  %d rows written  |  %d drugs",
                n_sigs, len(target_sig_ids), pct, n_rows, len(drugs_written),
            )
            t_last_log = now

    return n_sigs, len(drugs_written)


# ---------------------------------------------------------------------------
# Step 5 — Validate output is Novagen-compatible
# ---------------------------------------------------------------------------

def validate_output(out_path: Path) -> None:
    """
    Spot-check the output CSV matches Novagen load_lincs Format B expectations.
    Logs a warning if anything looks wrong — does not raise.
    """
    try:
        df = pd.read_csv(out_path, nrows=5000)
    except Exception as exc:
        log.warning("Output validation failed (cannot read file): %s", exc)
        return

    required = {"pert_iname", "gene", "effect", "z_score"}
    missing  = required - set(df.columns)
    if missing:
        log.warning(
            "Output is missing columns %s. "
            "Novagen load_lincs may not recognise the file.",
            missing,
        )
        return

    bad_effects = df[~df["effect"].isin(("up", "down"))]["effect"].unique()
    if len(bad_effects):
        log.warning("Unexpected 'effect' values: %s", bad_effects[:5])

    non_numeric = pd.to_numeric(df["z_score"], errors="coerce").isna().sum()
    if non_numeric:
        log.warning("%d non-numeric z_score values in output.", non_numeric)

    log.info(
        "Output validation OK — %d unique drugs, %d unique genes in sample",
        df["pert_iname"].nunique(), df["gene"].nunique(),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Convert LINCS GSE70138 Level-5 GCTX into a Novagen-compatible "
            "lincs_signatures.csv file."
        )
    )
    p.add_argument(
        "--raw-dir",
        type    = Path,
        default = _RAW_DIR,
        help    = f"Directory containing the raw GSE70138 files. "
                  f"Default: {_RAW_DIR}",
    )
    p.add_argument(
        "--out",
        type    = Path,
        default = _OUT_PATH,
        help    = f"Output CSV path. Default: {_OUT_PATH}",
    )
    p.add_argument(
        "--cell-line",
        type    = str,
        default = _DEFAULT_CELL_LINE,
        metavar = "CELL",
        help    = (
            "Restrict to one cell line (e.g. A375, PC3, MCF7). "
            "Default: all cell lines (more coverage, more noise)."
        ),
    )
    p.add_argument(
        "--top-n",
        type    = int,
        default = _DEFAULT_TOP_N,
        metavar = "N",
        help    = (
            "Keep top-N most upregulated AND top-N most downregulated genes "
            "per signature. Default: 50."
        ),
    )
    p.add_argument(
        "--chunk",
        type    = int,
        default = _DEFAULT_CHUNK,
        metavar = "N",
        help    = (
            "Number of signatures to read per HDF5 batch. "
            "Lower → less memory. Default: 200."
        ),
    )
    p.add_argument(
        "--overwrite",
        action  = "store_true",
        help    = "Overwrite output file if it already exists.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    log.info("=" * 60)
    log.info("Novagen LINCS converter — GSE70138 Level-5 → lincs_signatures.csv")
    log.info("=" * 60)
    log.info("Raw data dir : %s", args.raw_dir)
    log.info("Output path  : %s", args.out)
    log.info("Cell line    : %s", args.cell_line or "all")
    log.info("Top-N genes  : %d up + %d down per signature", args.top_n, args.top_n)
    log.info("Chunk size   : %d", args.chunk)

    if not args.raw_dir.is_dir():
        log.error(
            "Raw data directory not found: %s\n"
            "Place the GSE70138 files there and re-run.",
            args.raw_dir,
        )
        sys.exit(1)

    if args.out.exists() and not args.overwrite:
        log.error(
            "Output file already exists: %s\n"
            "Use --overwrite to replace it.",
            args.out,
        )
        sys.exit(1)

    t0 = time.perf_counter()

    # ── 1. Load metadata ───────────────────────────────────────────────────────
    sig_info  = load_sig_info(args.raw_dir)
    gene_info = load_gene_info(args.raw_dir)

    # ── 2. Select compound signatures ─────────────────────────────────────────
    target_sigs = select_signatures(sig_info, args.cell_line)

    # ── 3. Open GCTX ──────────────────────────────────────────────────────────
    h5f, gene_ids, gctx_col_ids = open_gctx(args.raw_dir)

    # ── 4. Convert ────────────────────────────────────────────────────────────
    try:
        n_sigs, n_drugs = convert_signatures(
            h5f           = h5f,
            gene_ids      = gene_ids,
            gctx_col_ids  = gctx_col_ids,
            gene_info     = gene_info,
            target_sigs   = target_sigs,
            top_n         = args.top_n,
            chunk_size    = args.chunk,
            out_path      = args.out,
        )
    finally:
        h5f.close()
        log.info("GCTX file closed.")

    # ── 5. Validate output ─────────────────────────────────────────────────────
    validate_output(args.out)

    elapsed = time.perf_counter() - t0
    size_mb = args.out.stat().st_size / 1e6 if args.out.exists() else 0

    log.info("=" * 60)
    log.info("DONE")
    log.info("  Signatures processed : %d", n_sigs)
    log.info("  Unique drugs written : %d", n_drugs)
    log.info("  Output file          : %s", args.out)
    log.info("  Output size          : %.1f MB", size_mb)
    log.info("  Elapsed              : %.1f s", elapsed)
    log.info("=" * 60)
    log.info(
        "Next step: run 'python novagen.py --auto-deg' — "
        "lincs_signatures.csv is loaded automatically."
    )


if __name__ == "__main__":
    main()
