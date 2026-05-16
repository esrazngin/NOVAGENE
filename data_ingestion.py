"""
data_ingestion.py
=================
Novagen — Automated Data Ingestion Module

Supports three data sources and normalises all of them into the canonical
Novagen format (expression_matrix.csv + metadata.csv) before the rest of the
pipeline runs.

Supported sources
-----------------
  A) GEO accession   (--geo GSE12345)
     Downloads the SOFT / MINiML file via GEOparse (preferred) or a raw
     HTTP fallback using requests.  Extracts the expression table, maps
     probe IDs to gene symbols where possible, and infers tumor / normal
     labels from the sample titles / characteristics.

  B) TCGA cancer type  (--tcga BRCA)
     Queries the GDC Data Portal REST API to download HTSeq-Counts for
     the requested cancer type.  Builds the count matrix and labels each
     sample as tumor (TCGA barcode position 14-15 == "01") or normal
     ("11").

  C) User-provided files  (--counts FILE --metadata FILE)
     Validates column names, index names, data types, and sample ID
     overlap, then copies / reformats the files to the canonical location.

Output (written to data_dir/)
------------------------------
  expression_matrix.csv   genes × samples, first column = gene name
  metadata.csv            columns: sample_id, sample_type

Public API
----------
  ingest(source, data_dir, **kwargs) → IngestionResult
  IngestionResult.print_report()
"""
from __future__ import annotations

import gzip
import io
import json
import logging
import os
import re
import shutil
import sys
import time
import urllib.parse
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

# ── Source type alias ─────────────────────────────────────────────────────────
SourceType = Literal["geo", "tcga", "user"]

# ── GDC API endpoints ─────────────────────────────────────────────────────────
_GDC_FILES_URL  = "https://api.gdc.cancer.gov/files"
_GDC_DATA_URL   = "https://api.gdc.cancer.gov/data"
_GDC_CASES_URL  = "https://api.gdc.cancer.gov/cases"

# ── GEO HTTP base ─────────────────────────────────────────────────────────────
_GEO_FTP_BASE   = "https://ftp.ncbi.nlm.nih.gov/geo/series"

# ── Request settings ──────────────────────────────────────────────────────────
_HTTP_TIMEOUT   = 120   # seconds per individual request
_CHUNK_SIZE     = 1 << 20  # 1 MB streaming chunks
_MAX_TCGA_FILES = 500   # cap to avoid accidentally pulling 10k+ files


# ══════════════════════════════════════════════════════════════════════════════
# Result container
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class IngestionResult:
    """Summary of a completed ingestion run."""
    source:              SourceType
    source_id:           str                    # GSE id, cancer type, or filename
    expression_path:     Path | None = None
    metadata_path:       Path | None = None
    n_genes:             int         = 0
    n_samples:           int         = 0
    n_tumor:             int         = 0
    n_normal:            int         = 0
    warnings:            list[str]   = field(default_factory=list)
    success:             bool        = False

    def print_report(self) -> None:
        w   = 64
        bar = "═" * w
        thin = "─" * w
        print(f"\n{bar}")
        print(f"  NOVAGEN — DATA INGESTION REPORT")
        print(bar)
        print(f"  Source     : {self.source.upper()}  ({self.source_id})")
        print(f"  Status     : {'✓ SUCCESS' if self.success else '✗ FAILED'}")
        print(thin)
        if self.success:
            print(f"  Genes      : {self.n_genes:,}")
            print(f"  Samples    : {self.n_samples}  "
                  f"({self.n_tumor} tumor / {self.n_normal} normal)")
            print(f"  Matrix     : {self.expression_path}")
            print(f"  Metadata   : {self.metadata_path}")
        if self.warnings:
            print(thin)
            for w_msg in self.warnings:
                import textwrap
                print(textwrap.fill(
                    f"⚠  {w_msg}", width=w - 2,
                    initial_indent="  ", subsequent_indent="     "
                ))
        print(f"{bar}\n")


# ══════════════════════════════════════════════════════════════════════════════
# Public entry point
# ══════════════════════════════════════════════════════════════════════════════

def ingest(
    source:       SourceType,
    data_dir:     str | Path,
    geo_id:       str | None = None,
    tcga_project: str | None = None,
    counts_path:  str | Path | None = None,
    metadata_path: str | Path | None = None,
    force:        bool = False,
) -> IngestionResult:
    """
    Ingest data from the specified source into data_dir.

    Parameters
    ----------
    source        : "geo" | "tcga" | "user"
    data_dir      : directory where expression_matrix.csv / metadata.csv are written
    geo_id        : GEO accession (e.g. "GSE12345")       — required for source="geo"
    tcga_project  : TCGA project code (e.g. "BRCA")        — required for source="tcga"
    counts_path   : path to user count matrix CSV           — required for source="user"
    metadata_path : path to user metadata CSV               — required for source="user"
    force         : re-download even if outputs already exist

    Returns
    -------
    IngestionResult
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    out_expr = data_dir / "expression_matrix.csv"
    out_meta = data_dir / "metadata.csv"

    # ── Skip if already ingested (unless --force) ─────────────────────────────
    if not force and out_expr.exists() and out_meta.exists():
        print(f"[ingest] Files already exist in {data_dir}. "
              f"Use --force-ingest to re-download.")
        return _summarise_existing(source, source_id=geo_id or tcga_project or "user",
                                   expr_path=out_expr, meta_path=out_meta)

    if source == "geo":
        if not geo_id:
            raise ValueError("geo_id is required when source='geo'")
        return _ingest_geo(geo_id.strip().upper(), out_expr, out_meta)

    elif source == "tcga":
        if not tcga_project:
            raise ValueError("tcga_project is required when source='tcga'")
        return _ingest_tcga(tcga_project.strip().upper(), out_expr, out_meta)

    elif source == "user":
        if not counts_path or not metadata_path:
            raise ValueError(
                "counts_path and metadata_path are required when source='user'"
            )
        return _ingest_user(
            Path(counts_path), Path(metadata_path), out_expr, out_meta
        )

    else:
        raise ValueError(
            f"Unknown source '{source}'. Choose from: geo, tcga, user"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Source A — GEO
# ══════════════════════════════════════════════════════════════════════════════

def _ingest_geo(
    geo_id:    str,
    out_expr:  Path,
    out_meta:  Path,
) -> IngestionResult:
    """Download and parse a GEO series into Novagen format."""
    result = IngestionResult(source="geo", source_id=geo_id)
    warns  = result.warnings

    print(f"[geo] Fetching {geo_id} from NCBI GEO …")

    # ── Try GEOparse first (richer parsing) ───────────────────────────────────
    gse = _try_geoparse(geo_id, warns)

    if gse is not None:
        expr_df, meta_df = _extract_from_geoparse(gse, geo_id, warns)
    else:
        # ── Fallback: download and parse SOFT file manually via requests ──────
        print(f"[geo] GEOparse unavailable; using HTTP SOFT fallback …")
        expr_df, meta_df = _extract_from_soft_http(geo_id, warns)

    if expr_df is None or meta_df is None:
        result.success = False
        warns.append("Could not extract a valid expression matrix from this GEO record.")
        result.print_report()
        return result

    # ── Standardise and write ─────────────────────────────────────────────────
    expr_df, meta_df = _standardise_and_write(
        expr_df, meta_df, out_expr, out_meta, warns
    )

    result.expression_path = out_expr
    result.metadata_path   = out_meta
    result.n_genes         = len(expr_df)
    result.n_samples       = len(meta_df)
    result.n_tumor         = int((meta_df["sample_type"] == "tumor").sum())
    result.n_normal        = int((meta_df["sample_type"] == "normal").sum())
    result.success         = True
    result.print_report()
    return result


def _try_geoparse(geo_id: str, warns: list[str]):
    """Attempt to import GEOparse and download the series. Returns gse or None."""
    try:
        import GEOparse
    except ImportError:
        warns.append(
            "GEOparse not installed. Install with: pip install GEOparse. "
            "Falling back to HTTP SOFT parser."
        )
        return None

    try:
        # silent=True suppresses GEOparse's verbose progress output
        gse = GEOparse.get_GEO(geo=geo_id, silent=True)
        print(f"[geo] GEOparse: loaded {geo_id} "
              f"({len(gse.gsms)} samples, {len(gse.gpls)} platforms)")
        return gse
    except Exception as exc:
        warns.append(f"GEOparse download failed: {exc}. Trying HTTP fallback.")
        return None


def _extract_from_geoparse(gse, geo_id: str, warns: list[str]):
    """
    Build expression matrix and metadata from a GEOparse GSE object.

    Strategy
    --------
    1. For each GSM (sample), extract the table of (probe/gene, value) pairs.
    2. Use the 'VALUE' column (normalised signal) or first numeric column.
    3. Stack all samples into a genes × samples matrix.
    4. Infer tumor/normal from sample title and characteristics_ch1.
    """
    import GEOparse  # already confirmed importable

    frames = {}
    meta_rows = []

    for gsm_name, gsm in gse.gsms.items():
        # ── Extract expression values ─────────────────────────────────────────
        if gsm.table.empty:
            warns.append(f"Sample {gsm_name} has no table data; skipped.")
            continue

        tbl = gsm.table.copy()

        # Identify the ID column (probe / gene)
        id_col = tbl.columns[0]   # always first column in SOFT tables

        # Prefer 'VALUE' column; fall back to first numeric column
        val_col = None
        if "VALUE" in tbl.columns:
            val_col = "VALUE"
        else:
            for col in tbl.columns[1:]:
                if pd.api.types.is_numeric_dtype(tbl[col]):
                    val_col = col
                    break

        if val_col is None:
            warns.append(f"Sample {gsm_name}: no numeric value column found; skipped.")
            continue

        series = (
            tbl[[id_col, val_col]]
            .set_index(id_col)[val_col]
            .dropna()
        )
        series.name = gsm_name
        frames[gsm_name] = series

        # ── Infer sample type ─────────────────────────────────────────────────
        label = _infer_geo_label(gsm.metadata)
        meta_rows.append({"sample_id": gsm_name, "sample_type": label})

    if not frames:
        return None, None

    # ── Build matrix: genes × samples ────────────────────────────────────────
    expr_df = pd.DataFrame(frames).T   # samples × genes → transpose below
    # Drop probes that are all NaN
    expr_df = expr_df.dropna(axis=1, how="all")
    expr_df = expr_df.T                # now genes × samples

    # ── Try to map probes → gene symbols via the platform GPL ────────────────
    if gse.gpls:
        gpl = next(iter(gse.gpls.values()))
        expr_df = _map_probes_to_genes(expr_df, gpl, warns)

    meta_df = pd.DataFrame(meta_rows)
    return expr_df, meta_df


def _extract_from_soft_http(geo_id: str, warns: list[str]):
    """
    Download and parse the SOFT family file via HTTP.

    GEO SOFT files follow a simple line-based format:
      ^SAMPLE = GSMxxxxxx
      !Sample_title = ...
      !sample_table_begin
      ID_REF  VALUE
      ...
      !sample_table_end
    """
    # Build the FTP-over-HTTPS URL for the series SOFT file
    # e.g. GSE12345 → ftp/geo/series/GSE12nnn/GSE12345/soft/
    prefix = geo_id[:len(geo_id) - 3] + "nnn"   # GSE12345 → GSE12nnn
    soft_url = (
        f"{_GEO_FTP_BASE}/{prefix}/{geo_id}/soft/"
        f"{geo_id}_family.soft.gz"
    )

    print(f"[geo] Downloading SOFT file from: {soft_url}")

    try:
        resp = requests.get(soft_url, timeout=_HTTP_TIMEOUT, stream=True)
        resp.raise_for_status()
    except requests.RequestException as exc:
        warns.append(f"HTTP download failed: {exc}")
        return None, None

    # Decompress and parse
    raw_bytes = b"".join(resp.iter_content(chunk_size=_CHUNK_SIZE))
    try:
        text = gzip.decompress(raw_bytes).decode("utf-8", errors="replace")
    except Exception:
        text = raw_bytes.decode("utf-8", errors="replace")

    return _parse_soft_text(text, geo_id, warns)


def _parse_soft_text(text: str, geo_id: str, warns: list[str]):
    """
    Parse a GEO SOFT family file (as a plain string) into
    expression DataFrame + metadata DataFrame.
    """
    frames: dict[str, pd.Series] = {}
    meta_rows: list[dict] = []

    current_gsm: str | None = None
    current_title: str      = ""
    current_chars: list[str] = []
    in_table:    bool       = False
    id_col:      str | None = None
    val_col:     str | None = None
    table_rows:  list[dict] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()

        # ── Sample header ─────────────────────────────────────────────────────
        if line.startswith("^SAMPLE"):
            # Save previous sample if any
            if current_gsm and table_rows and id_col and val_col:
                s = pd.Series(
                    {r[id_col]: r[val_col] for r in table_rows
                     if r.get(val_col) not in (None, "")},
                    name=current_gsm,
                    dtype=float,
                )
                frames[current_gsm] = s
                label = _infer_geo_label_from_strings(current_title, current_chars)
                meta_rows.append({"sample_id": current_gsm, "sample_type": label})

            current_gsm   = line.split("=", 1)[1].strip()
            current_title = ""
            current_chars  = []
            in_table       = False
            id_col         = None
            val_col        = None
            table_rows     = []

        elif line.startswith("!Sample_title"):
            current_title = line.split("=", 1)[1].strip() if "=" in line else ""

        elif line.startswith("!Sample_characteristics_ch1"):
            current_chars.append(line.split("=", 1)[1].strip() if "=" in line else "")

        elif line == "!sample_table_begin":
            in_table = True
            id_col = None
            val_col = None
            table_rows = []

        elif line == "!sample_table_end":
            in_table = False

        elif in_table:
            parts = line.split("\t")
            if id_col is None:
                # Header row
                id_col = parts[0]
                # Find first column named VALUE or containing "signal"
                val_col = None
                for col in parts[1:]:
                    if col.upper() in ("VALUE", "SIGNAL", "EXPRESSION"):
                        val_col = col
                        break
                if val_col is None and len(parts) > 1:
                    val_col = parts[1]   # default to second column
            else:
                if len(parts) >= 2:
                    row: dict[str, str | None] = {id_col: parts[0]}
                    # Find value position
                    header = [id_col] + [f"col{i}" for i in range(1, len(parts))]
                    try:
                        val_idx = list(
                            (line.split("\t")[:1] + [val_col])
                        ).index(val_col)
                    except ValueError:
                        val_idx = 1
                    row[val_col] = parts[val_idx] if val_idx < len(parts) else None
                    table_rows.append(row)

    # Flush last sample
    if current_gsm and table_rows and id_col and val_col:
        s = pd.Series(
            {r[id_col]: r.get(val_col) for r in table_rows
             if r.get(val_col) not in (None, "")},
            name=current_gsm,
            dtype=float,
        )
        frames[current_gsm] = s
        label = _infer_geo_label_from_strings(current_title, current_chars)
        meta_rows.append({"sample_id": current_gsm, "sample_type": label})

    if not frames:
        warns.append("SOFT parser found no sample tables.")
        return None, None

    expr_df = pd.DataFrame(frames).T.dropna(axis=1, how="all").T
    meta_df = pd.DataFrame(meta_rows)
    return expr_df, meta_df


def _infer_geo_label(metadata: dict) -> str:
    """
    Infer tumor / normal label from GEOparse GSM metadata dict.
    Checks 'title', 'characteristics_ch1', 'source_name_ch1'.
    """
    search_fields = []
    for key in ("title", "characteristics_ch1", "source_name_ch1", "description"):
        val = metadata.get(key, [])
        if isinstance(val, list):
            search_fields.extend(str(v).lower() for v in val)
        else:
            search_fields.append(str(val).lower())
    return _classify_label_from_strings(search_fields)


def _infer_geo_label_from_strings(title: str, characteristics: list[str]) -> str:
    texts = [title.lower()] + [c.lower() for c in characteristics]
    return _classify_label_from_strings(texts)


def _classify_label_from_strings(texts: list[str]) -> str:
    """
    Heuristic label classifier.

    Tumor keywords  : tumor, tumour, cancer, carcinoma, adenocarcinoma,
                      malignant, primary, metastatic, case, patient, disease
    Normal keywords : normal, healthy, control, adjacent, non-tumor,
                      non-neoplastic, benign, paired, reference
    """
    tumor_kw  = {
        "tumor", "tumour", "cancer", "carcinoma", "adenocarcinoma",
        "malignant", "malignancy", "primary", "metastatic", "metastasis",
        "case", "patient", "disease", "neoplasm", "sarcoma",
    }
    normal_kw = {
        "normal", "healthy", "control", "adjacent", "non-tumor", "nontumor",
        "non-tumour", "nontumour", "non-neoplastic", "benign",
        "paired normal", "reference", "uninvolved",
    }

    joined = " ".join(texts)

    # Non-tumor / adjacent normal overrides tumor keywords
    for kw in normal_kw:
        if kw in joined:
            return "normal"

    for kw in tumor_kw:
        if kw in joined:
            return "tumor"

    # Default: treat as tumor (most GEO disease studies are case-heavy)
    return "tumor"


def _map_probes_to_genes(
    expr_df: pd.DataFrame,
    gpl,
    warns: list[str],
) -> pd.DataFrame:
    """
    Map probe IDs (row index) to HGNC gene symbols using the GPL platform table.

    Uses the first column containing 'gene_symbol', 'symbol', or 'gene_name'
    (case-insensitive).  When multiple probes map to the same gene, takes
    the row with the highest mean expression (most informative probe strategy).
    """
    if gpl.table.empty:
        warns.append("GPL platform table is empty; probe-to-gene mapping skipped.")
        return expr_df

    plat = gpl.table.copy()
    plat.columns = plat.columns.str.lower()

    # Find the gene symbol column
    symbol_col = None
    for candidate in ("gene_symbol", "symbol", "gene_name", "gene", "entrez_gene_id"):
        if candidate in plat.columns:
            symbol_col = candidate
            break

    if symbol_col is None:
        warns.append(
            "No gene symbol column found in GPL table "
            f"(columns: {list(plat.columns[:8])}). "
            "Probe IDs will be used as gene identifiers."
        )
        return expr_df

    # Build probe → symbol mapping
    id_col = plat.columns[0]
    mapping = (
        plat[[id_col, symbol_col]]
        .dropna()
        .set_index(id_col)[symbol_col]
        .str.strip()
        .replace("", np.nan)
        .dropna()
    )

    # Some GPL tables use " /// " to separate multiple gene mappings per probe
    # Keep only the first listed gene
    mapping = mapping.str.split(r"\s*///\s*").str[0].str.strip()

    # Map the expr_df index
    expr_mapped = expr_df.copy()
    expr_mapped.index = expr_mapped.index.map(mapping)
    expr_mapped = expr_mapped[~expr_mapped.index.isna()]

    if expr_mapped.empty:
        warns.append("Probe-to-gene mapping produced an empty matrix; using raw probe IDs.")
        return expr_df

    # Collapse duplicates: keep probe with highest mean expression per gene
    expr_mapped["_mean"] = expr_mapped.mean(axis=1)
    expr_mapped = (
        expr_mapped
        .sort_values("_mean", ascending=False)
        .groupby(level=0)
        .first()
        .drop(columns=["_mean"])
    )

    print(f"[geo] Mapped {len(expr_df)} probes → {len(expr_mapped)} unique gene symbols")
    return expr_mapped


# ══════════════════════════════════════════════════════════════════════════════
# Source B — TCGA via GDC Data Portal
# ══════════════════════════════════════════════════════════════════════════════

def _ingest_tcga(
    cancer_type: str,
    out_expr:    Path,
    out_meta:    Path,
) -> IngestionResult:
    """
    Download TCGA HTSeq-Counts from the GDC Data Portal and build the matrix.

    Steps
    -----
    1. Query GDC /files for star_gene_counts files for the project.
    2. Download all matching files in a single bulk request.
    3. Parse each file into a (gene, count) series.
    4. Stack into a genes × samples matrix.
    5. Infer tumor / normal from TCGA sample barcode positions 13-14 (0-indexed).
    """
    result = IngestionResult(source="tcga", source_id=cancer_type)
    warns  = result.warnings

    project = f"TCGA-{cancer_type}"
    print(f"[tcga] Querying GDC for project: {project} …")

    # ── Step 1: Get file manifest ─────────────────────────────────────────────
    file_ids, file_meta = _gdc_query_files(project, warns)

    if not file_ids:
        warns.append(f"No files found for project {project}. "
                     "Check the cancer type abbreviation (e.g. BRCA, LUAD, COAD).")
        result.success = False
        result.print_report()
        return result

    print(f"[tcga] Found {len(file_ids)} files. Downloading …")

    # ── Step 2: Bulk download ─────────────────────────────────────────────────
    sample_frames = _gdc_bulk_download(file_ids, file_meta, warns)

    if not sample_frames:
        warns.append("No data could be retrieved from the GDC bulk download.")
        result.success = False
        result.print_report()
        return result

    # ── Step 3: Build matrix ──────────────────────────────────────────────────
    expr_df = _build_tcga_matrix(sample_frames, warns)

    # ── Step 4: Build metadata with tumor/normal labels ───────────────────────
    meta_df = _build_tcga_metadata(list(expr_df.columns), warns)

    # ── Step 5: Standardise and write ────────────────────────────────────────
    expr_df, meta_df = _standardise_and_write(
        expr_df, meta_df, out_expr, out_meta, warns
    )

    result.expression_path = out_expr
    result.metadata_path   = out_meta
    result.n_genes         = len(expr_df)
    result.n_samples       = len(meta_df)
    result.n_tumor         = int((meta_df["sample_type"] == "tumor").sum())
    result.n_normal        = int((meta_df["sample_type"] == "normal").sum())
    result.success         = True
    result.print_report()
    return result


def _gdc_query_files(
    project: str,
    warns:   list[str],
) -> tuple[list[str], dict[str, str]]:
    """
    Query the GDC files endpoint for star_gene_counts HTSeq files.

    Returns (list_of_file_ids, dict mapping file_id → sample_barcode).
    """
    # GDC filter: project + experimental_strategy + data_type
    filt = {
        "op": "and",
        "content": [
            {"op": "=", "content": {"field": "cases.project.project_id",    "value": project}},
            {"op": "=", "content": {"field": "data_type",                   "value": "Gene Expression Quantification"}},
            {"op": "=", "content": {"field": "analysis.workflow_type",      "value": "STAR - Counts"}},
        ],
    }

    payload = {
        "filters": json.dumps(filt),
        "fields": "file_id,cases.submitter_id,cases.samples.submitter_id,"
                  "cases.samples.sample_type",
        "format": "JSON",
        "size":   str(_MAX_TCGA_FILES),
    }

    try:
        resp = requests.get(
            _GDC_FILES_URL,
            params=payload,
            timeout=_HTTP_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        warns.append(f"GDC files query failed: {exc}")
        return [], {}

    hits = data.get("data", {}).get("hits", [])
    if not hits:
        return [], {}

    file_ids: list[str] = []
    file_meta: dict[str, str] = {}   # file_id → sample_barcode

    for hit in hits:
        fid = hit.get("file_id", "")
        if not fid:
            continue
        # Extract first sample barcode from nested structure
        barcode = ""
        try:
            barcode = (
                hit["cases"][0]["samples"][0]["submitter_id"]
            )
        except (KeyError, IndexError):
            try:
                barcode = hit["cases"][0]["submitter_id"]
            except (KeyError, IndexError):
                barcode = fid[:12]

        file_ids.append(fid)
        file_meta[fid] = barcode

    return file_ids, file_meta


def _gdc_bulk_download(
    file_ids:  list[str],
    file_meta: dict[str, str],
    warns:     list[str],
) -> dict[str, pd.Series]:
    """
    Download multiple GDC files via the bulk /data endpoint.
    Returns dict mapping sample_barcode → pd.Series(gene → count).
    """
    # GDC bulk download returns a tar.gz archive
    try:
        import tarfile
    except ImportError:
        warns.append("tarfile module unavailable — cannot unpack GDC download.")
        return {}

    payload = {"ids": file_ids}

    try:
        resp = requests.post(
            _GDC_DATA_URL,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=_HTTP_TIMEOUT,
            stream=True,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        warns.append(f"GDC bulk download failed: {exc}")
        return {}

    # Read into memory and open as tarfile
    raw = io.BytesIO()
    for chunk in resp.iter_content(chunk_size=_CHUNK_SIZE):
        raw.write(chunk)
    raw.seek(0)

    sample_frames: dict[str, pd.Series] = {}

    try:
        with tarfile.open(fileobj=raw, mode="r:gz") as tar:
            for member in tar.getmembers():
                if not member.name.endswith(".tsv"):
                    continue
                f = tar.extractfile(member)
                if f is None:
                    continue

                # Parse STAR counts TSV
                content = f.read().decode("utf-8", errors="replace")
                series = _parse_star_counts_tsv(content)
                if series is None:
                    continue

                # Match file to its sample barcode
                # STAR files are named: <uuid>/<filename>.tsv
                file_dir = member.name.split("/")[0]
                barcode  = file_meta.get(file_dir, file_dir)
                sample_frames[barcode] = series

    except tarfile.TarError as exc:
        warns.append(f"Failed to unpack GDC tar.gz: {exc}")

    print(f"[tcga] Parsed {len(sample_frames)} sample files.")
    return sample_frames


def _parse_star_counts_tsv(content: str) -> pd.Series | None:
    """
    Parse a STAR htseq-counts TSV file.

    GDC STAR counts files have a header block starting with '__' (summary rows)
    then gene_id / unstranded / stranded_first / stranded_second columns.
    We use the 'unstranded' column (column index 1).
    """
    lines = [l for l in content.splitlines() if not l.startswith("__")]
    if not lines:
        return None

    try:
        df = pd.read_csv(
            io.StringIO("\n".join(lines)),
            sep="\t",
            header=0,
            comment="#",
        )
    except Exception:
        return None

    # Identify gene ID and count columns
    if df.shape[1] < 2:
        return None

    gene_col  = df.columns[0]  # gene_id (Ensembl)
    # Prefer 'unstranded' column; fall back to second column
    count_col = None
    for col in df.columns[1:]:
        if "unstranded" in col.lower():
            count_col = col
            break
    if count_col is None:
        count_col = df.columns[1]

    series = (
        df[[gene_col, count_col]]
        .set_index(gene_col)[count_col]
        .dropna()
        .astype(int)
    )
    # Strip Ensembl version suffix (ENSG00000012345.7 → ENSG00000012345)
    series.index = series.index.str.split(".").str[0]
    series.name = None
    return series


def _build_tcga_matrix(
    sample_frames: dict[str, pd.Series],
    warns: list[str],
) -> pd.DataFrame:
    """Stack sample series into a genes × samples DataFrame."""
    # Align all series on the same gene index
    expr_df = pd.DataFrame(sample_frames)
    # Drop genes that are NA in more than 20% of samples
    threshold = 0.8 * expr_df.shape[1]
    expr_df   = expr_df.dropna(thresh=int(threshold))
    expr_df   = expr_df.fillna(0).astype(int)
    expr_df.index.name = "gene"
    print(f"[tcga] Matrix built: {expr_df.shape[0]} genes × {expr_df.shape[1]} samples")
    return expr_df


def _build_tcga_metadata(
    barcodes: list[str],
    warns:    list[str],
) -> pd.DataFrame:
    """
    Infer tumor / normal from TCGA sample barcodes.

    TCGA barcode format:
      TCGA-XX-XXXX-{sample_type_code}{vial}
      e.g. TCGA-A2-A0YE-01A  → 01 = Primary Solid Tumor
           TCGA-A2-A0YE-11A  → 11 = Solid Tissue Normal

    Sample type codes:
      01-09  → Tumor
      10-19  → Normal
      20-29  → Control
    """
    rows = []
    n_unknown = 0

    for bc in barcodes:
        parts = bc.split("-")
        label = "tumor"   # default

        if len(parts) >= 4:
            # The 4th segment starts with a 2-digit sample type code
            code_str = parts[3][:2]
            try:
                code = int(code_str)
                label = "normal" if 10 <= code <= 19 else "tumor"
            except ValueError:
                n_unknown += 1
        else:
            n_unknown += 1

        rows.append({"sample_id": bc, "sample_type": label})

    if n_unknown > 0:
        warns.append(
            f"{n_unknown} samples could not be classified from barcode; "
            "defaulted to 'tumor'."
        )

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# Source C — User-provided files
# ══════════════════════════════════════════════════════════════════════════════

def _ingest_user(
    counts_path:   Path,
    metadata_path: Path,
    out_expr:      Path,
    out_meta:      Path,
) -> IngestionResult:
    """
    Validate and normalise user-provided count matrix and metadata.

    Validation checks
    -----------------
    1. Both files must exist and be non-empty.
    2. Count matrix: first column or row index must be gene identifiers.
       All other columns must be numeric (or coercible to numeric).
    3. Metadata: must have columns 'sample_id' and 'sample_type'.
       sample_type values must be 'tumor' or 'normal'.
    4. Sample IDs in metadata must overlap with count matrix column names.
    """
    result = IngestionResult(
        source="user",
        source_id=counts_path.name,
    )
    warns = result.warnings

    print(f"[user] Loading user-provided files …")
    print(f"[user]   Counts   : {counts_path}")
    print(f"[user]   Metadata : {metadata_path}")

    # ── Check files exist ─────────────────────────────────────────────────────
    for p in (counts_path, metadata_path):
        if not p.exists():
            raise FileNotFoundError(f"[ingest] File not found: {p}")

    # ── Load count matrix ─────────────────────────────────────────────────────
    try:
        expr_df = pd.read_csv(counts_path, index_col=0)
    except Exception as exc:
        raise ValueError(f"[ingest] Cannot read counts file: {exc}") from exc

    if expr_df.empty:
        raise ValueError("[ingest] Count matrix is empty.")

    expr_df.index.name = "gene"

    # Strip gene index of whitespace
    expr_df.index = expr_df.index.str.strip()

    # Coerce all columns to numeric; non-coercible columns are dropped
    non_numeric = []
    for col in expr_df.columns:
        try:
            expr_df[col] = pd.to_numeric(expr_df[col], errors="raise")
        except (ValueError, TypeError):
            non_numeric.append(col)

    if non_numeric:
        warns.append(
            f"Dropped {len(non_numeric)} non-numeric column(s) from count matrix: "
            f"{non_numeric[:5]}{'…' if len(non_numeric) > 5 else ''}"
        )
        expr_df = expr_df.drop(columns=non_numeric)

    if expr_df.empty:
        raise ValueError("[ingest] Count matrix has no numeric columns after cleanup.")

    # ── Load metadata ─────────────────────────────────────────────────────────
    try:
        meta_df = pd.read_csv(metadata_path)
    except Exception as exc:
        raise ValueError(f"[ingest] Cannot read metadata file: {exc}") from exc

    # ── Validate required columns ─────────────────────────────────────────────
    missing_cols = [c for c in ("sample_id", "sample_type") if c not in meta_df.columns]
    if missing_cols:
        raise ValueError(
            f"[ingest] Metadata is missing required column(s): {missing_cols}. "
            f"Found columns: {list(meta_df.columns)}"
        )

    meta_df["sample_type"] = meta_df["sample_type"].str.strip().str.lower()
    bad_labels = set(meta_df["sample_type"].unique()) - {"tumor", "normal"}
    if bad_labels:
        raise ValueError(
            f"[ingest] Unknown sample_type values: {bad_labels}. "
            "Only 'tumor' and 'normal' are accepted."
        )

    # ── Validate sample ID overlap ────────────────────────────────────────────
    matrix_samples = set(expr_df.columns.str.strip())
    meta_samples   = set(meta_df["sample_id"].str.strip())
    overlap        = matrix_samples & meta_samples
    only_matrix    = matrix_samples - meta_samples
    only_meta      = meta_samples - matrix_samples

    if not overlap:
        raise ValueError(
            "[ingest] No overlap between sample IDs in count matrix columns "
            "and metadata 'sample_id' column. Check that sample IDs match exactly."
        )

    if only_matrix:
        warns.append(
            f"{len(only_matrix)} sample(s) in count matrix not in metadata — "
            "they will be dropped."
        )
        expr_df = expr_df[list(overlap)]

    if only_meta:
        warns.append(
            f"{len(only_meta)} sample(s) in metadata not in count matrix — "
            "they will be dropped."
        )
        meta_df = meta_df[meta_df["sample_id"].isin(overlap)]

    # ── Standardise and write ─────────────────────────────────────────────────
    expr_df, meta_df = _standardise_and_write(
        expr_df, meta_df, out_expr, out_meta, warns
    )

    result.expression_path = out_expr
    result.metadata_path   = out_meta
    result.n_genes         = len(expr_df)
    result.n_samples       = len(meta_df)
    result.n_tumor         = int((meta_df["sample_type"] == "tumor").sum())
    result.n_normal        = int((meta_df["sample_type"] == "normal").sum())
    result.success         = True
    result.print_report()
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Shared post-processing
# ══════════════════════════════════════════════════════════════════════════════

def _standardise_and_write(
    expr_df:  pd.DataFrame,
    meta_df:  pd.DataFrame,
    out_expr: Path,
    out_meta: Path,
    warns:    list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Final cleanup, column alignment, and CSV serialisation.

    1. Remove genes with zero variance (uninformative for DEG).
    2. Remove genes where >50% of samples have zero counts.
    3. Sort sample columns consistently.
    4. Write expression_matrix.csv and metadata.csv.
    """
    # ── Align samples between matrix and metadata ─────────────────────────────
    if "sample_id" in meta_df.columns:
        meta_df = meta_df.set_index("sample_id") if "sample_id" in meta_df.columns else meta_df
    elif meta_df.index.name != "sample_id":
        meta_df.index.name = "sample_id"

    common = expr_df.columns.intersection(meta_df.index)
    expr_df = expr_df[list(common)]
    meta_df = meta_df.loc[list(common)]

    # ── Filter uninformative genes ────────────────────────────────────────────
    n_before = len(expr_df)

    # Remove all-zero genes
    nonzero_mask = expr_df.sum(axis=1) > 0
    expr_df = expr_df[nonzero_mask]

    # Remove high-zero-fraction genes (> 80 % of samples are zero)
    zero_frac = (expr_df == 0).sum(axis=1) / expr_df.shape[1]
    expr_df   = expr_df[zero_frac <= 0.8]

    n_after = len(expr_df)
    if n_before != n_after:
        warns.append(
            f"{n_before - n_after} genes removed due to high zero-inflation "
            f"or all-zero expression (kept {n_after})."
        )

    # ── Sort columns for reproducibility ──────────────────────────────────────
    expr_df = expr_df.reindex(sorted(expr_df.columns), axis=1)
    meta_df = meta_df.reindex(sorted(meta_df.index))

    # ── Ensure gene index name ─────────────────────────────────────────────────
    expr_df.index.name = "gene"

    # ── Write ─────────────────────────────────────────────────────────────────
    expr_df.to_csv(out_expr)
    # Reset index so sample_id appears as a column
    meta_df.reset_index().rename(
        columns={"index": "sample_id", "sample_id": "sample_id"}
    ).to_csv(out_meta, index=False)

    print(f"[ingest] Wrote expression_matrix.csv  ({len(expr_df):,} genes × {len(expr_df.columns)} samples)")
    print(f"[ingest] Wrote metadata.csv            ({len(meta_df)} samples)")

    return expr_df, meta_df


def _summarise_existing(
    source:    SourceType,
    source_id: str,
    expr_path: Path,
    meta_path: Path,
) -> IngestionResult:
    """Read existing files and build a summary result without re-downloading."""
    try:
        expr_df = pd.read_csv(expr_path, index_col=0)
        meta_df = pd.read_csv(meta_path)
        n_tumor  = int((meta_df["sample_type"] == "tumor").sum())
        n_normal = int((meta_df["sample_type"] == "normal").sum())
        r = IngestionResult(
            source=source, source_id=source_id,
            expression_path=expr_path, metadata_path=meta_path,
            n_genes=len(expr_df), n_samples=len(meta_df),
            n_tumor=n_tumor, n_normal=n_normal,
            success=True,
        )
    except Exception as exc:
        r = IngestionResult(source=source, source_id=source_id, success=False,
                            warnings=[str(exc)])
    r.print_report()
    return r