"""
drug_database.py
================
Novagen v0.7 — Multi-source Drug Signature Database Module

Integrates five pharmaceutical databases into a unified schema, handles
format auto-detection, normalisation, deduplication, and caching.

Supported databases
-------------------
  LINCS L1000  (Connectivity Map)
    Source: NCBI GEO accessions GSE92742 (Phase I) and GSE70138 (Phase II)
    Format: sig_id, pert_iname, cell_id, canonical_smiles, inchi_key,
            pert_idose, pert_itime, distil_id, …
    Gene effects encoded as ranked gene lists (up_genes, dn_genes).
    API: https://clue.io/api  (free tier, requires API key)
    Also parseable from the downloaded level-5 GCTX/txt files.

  DrugBank  (drug–target interactions)
    Source: https://go.drugbank.com/releases/latest
    Requires free academic registration for download.
    Key file: drug links.csv, drug target identifiers.csv
    Format: DrugBank_ID, Name, Target_Gene, Pharmacological_Action

  DGIdb  (Drug–Gene Interaction Database)
    Source: https://www.dgidb.org/downloads
    File: interactions.tsv (public, no auth)
    Format: gene_name, drug_name, interaction_type, source

  ChEMBL  (bioactivity database)
    Source: REST API https://www.ebi.ac.uk/chembl/api/data/
    Endpoint: /mechanism.json?target_chembl_id=...
    Also: /activity.json?target_chembl_id=...&assay_type=B

  PharmGKB  (pharmacogenomics)
    Source: https://api.pharmgkb.org/v1/data/
    Key: relationships.tsv (gene–drug links with evidence level)
    Also: clinical annotations (gene variants → drug response)

Unified schema
--------------
All sources are normalised to:
    gene        : HGNC gene symbol (str)
    drug_name   : standardised drug name (str)
    effect      : "up" or "down" (str)
    z_score     : perturbation magnitude (float, NaN if unavailable)
    source      : original database name (str)
    confidence  : "high" | "medium" | "low" (str)
    mechanism   : pharmacological action text (str, optional)

Effect direction inference
--------------------------
For databases that report mechanism/action text rather than direction:
  inhibitor, blocker, antagonist, suppressor, inactivator →  "down"
  activator, agonist, inducer, potentiator, stimulator    →  "up"
  substrate, cofactor, binder                             →  "down" (conservative)
  Default                                                 →  "down"

Z-score assignment for databases without one:
  high confidence inhibitor   → -3.0
  medium confidence inhibitor → -2.0
  activator/inducer           → +2.0
  no evidence                 → ±1.0

Public API
----------
  load_all_databases(data_dir)         → pd.DataFrame (unified schema)
  load_lincs(path)                     → pd.DataFrame
  load_drugbank(path)                  → pd.DataFrame
  load_dgidb(path)                     → pd.DataFrame
  load_chembl(target_ids)              → pd.DataFrame
  load_pharmgkb(path)                  → pd.DataFrame
  fetch_dgidb_api(gene_list)           → pd.DataFrame  (live API)
  fetch_chembl_api(gene_list)          → pd.DataFrame  (live API)
  merge_databases(dfs)                 → pd.DataFrame  (deduped, unified)
  save_unified_db(df, path)            → None
"""
from __future__ import annotations

import gzip
import io
import json
import logging
import re
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Unified schema columns ─────────────────────────────────────────────────────
UNIFIED_COLS = ["gene", "drug_name", "effect", "z_score",
                "source", "confidence", "mechanism"]

# ── Direction keyword mapping ──────────────────────────────────────────────────
_INHIBITOR_KW = frozenset([
    "inhibitor", "blocker", "antagonist", "suppressor", "inactivator",
    "downregulator", "chelator", "negative modulator", "inverse agonist",
    "allosteric inhibitor", "competitive inhibitor", "irreversible inhibitor",
    "partial antagonist", "silencer", "repressor",
])
_ACTIVATOR_KW = frozenset([
    "activator", "agonist", "inducer", "upregulator", "potentiator",
    "stimulator", "positive modulator", "partial agonist", "co-activator",
    "enhancer", "chaperone", "ligand",
])

# ── API endpoints ──────────────────────────────────────────────────────────────
_DGIDB_URL  = "https://dgidb.org/api/v2/interactions.json"
_CHEMBL_URL = "https://www.ebi.ac.uk/chembl/api/data"
_CLUE_URL   = "https://api.clue.io/api"

_TIMEOUT = 30
_RETRIES = 3
_CHUNK   = 500


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

def load_all_databases(
    data_dir:      str | Path,
    gene_universe: list[str] | None = None,
    use_apis:      bool = True,
    clue_api_key:  str | None = None,
) -> pd.DataFrame:
    """
    Load and merge all available drug signature databases.

    Resolution order
    ----------------
    1. Local files in  data_dir/drug_databases/  (auto-detected by filename)
    2. Live REST APIs  (DGIdb, ChEMBL) — only when use_apis=True
    3. Curated built-in database           — always included as a baseline

    Parameters
    ----------
    data_dir      : project data directory (scans data_dir/drug_databases/)
    gene_universe : HGNC symbols to restrict API queries to (efficiency filter).
                    Pass None to query all genes (slower but more complete).
    use_apis      : call DGIdb / ChEMBL REST APIs when no local file found
    clue_api_key  : CLUE.io API key for LINCS queries (optional)

    Returns
    -------
    pd.DataFrame in unified schema sorted by drug_name / gene.
    """
    data_dir = Path(data_dir)
    db_dir   = data_dir / "drug_databases"

    # Create the directory and print a helpful message if it doesn't exist yet
    if not db_dir.exists():
        db_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[drug_db] Created {db_dir} (currently empty).\n"
            f"[drug_db] To load external databases, place files here:\n"
            f"[drug_db]   LINCS   → lincs_signatures.csv\n"
            f"[drug_db]   DrugBank → drugbank_targets.csv\n"
            f"[drug_db]   DGIdb   → dgidb_interactions.tsv\n"
            f"[drug_db]   ChEMBL  → chembl_mechanisms.csv\n"
            f"[drug_db]   PharmGKB → pharmgkb_relationships.tsv\n"
            f"[drug_db] Falling back to curated database + live APIs."
        )
    else:
        all_files = list(db_dir.iterdir())
        print(f"[drug_db] Scanning {db_dir}  ({len(all_files)} file(s) found)")
        for f in all_files:
            print(f"[drug_db]   {f.name}")

    frames: list[pd.DataFrame] = []

    # ── 1. Local file discovery ───────────────────────────────────────────────
    # Maps source name → (glob patterns, loader function)
    file_loaders: dict[str, tuple[list[str], object]] = {
        "lincs":    (["lincs*.csv", "lincs*.txt", "lincs*.tsv",
                      "GSE92742*.txt", "GSE70138*.txt", "l1000*.csv",
                      "cmap*.csv", "connectivity*.csv"],
                     load_lincs),
        "drugbank": (["drugbank*.csv", "drug_links*.csv", "drug_target*.csv",
                      "drugbank*.tsv"],
                     load_drugbank),
        "dgidb":    (["dgidb*.tsv", "dgidb*.csv", "interactions*.tsv",
                      "dgidb_interactions*.tsv"],
                     load_dgidb),
        "chembl":   (["chembl*.csv", "chembl*.tsv", "chembl_mechanisms*.csv"],
                     load_chembl_file),
        "pharmgkb": (["pharmgkb*.tsv", "relationships*.tsv",
                      "PharmGKB*.tsv", "pharmgkb_relationships*.tsv"],
                     load_pharmgkb),
    }

    found_sources: set[str] = set()
    found_files:   set[Path] = set()   # prevent the same file matching two patterns
    for source, (patterns, loader) in file_loaders.items():
        matched_any = False
        for pattern in patterns:
            matches = list(db_dir.glob(pattern))
            if not matches:
                continue
            matched_any = True
            for fpath in matches:
                if fpath in found_files:
                    continue          # skip if already loaded via another pattern
                found_files.add(fpath)
                print(f"[drug_db] ✓ Found {source} file: {fpath.name}")
                try:
                    df = loader(fpath)
                    if df is not None and not df.empty:
                        frames.append(df)
                        found_sources.add(source)
                        print(
                            f"[drug_db] {source}: loaded {len(df):,} rows "
                            f"({df['drug_name'].nunique()} drugs, "
                            f"{df['gene'].nunique()} genes)"
                        )
                    else:
                        print(f"[drug_db] {source}: file parsed but returned 0 rows "
                              f"— check column names in {fpath.name}")
                except Exception as exc:
                    print(f"[drug_db] ✗ {source}: parse error — {exc}")
                    logger.warning("[drug_db] %s load failed for %s: %s",
                                   source, fpath.name, exc)

        if not matched_any:
            print(f"[drug_db] ✗ {source}: no matching file in {db_dir} "
                  f"(patterns: {patterns[:2]}…)")

    # ── 2. Live REST APIs ─────────────────────────────────────────────────────
    # FIX: removed the `and gene_universe` guard that was silently blocking API
    # calls whenever gene_universe was None. APIs now fire whenever use_apis=True
    # and the source was not found locally. gene_universe is used only as an
    # optional query filter, not as a gating condition.
    if use_apis:
        genes_to_query = gene_universe  # None → query all (slower but complete)

        if "dgidb" not in found_sources:
            if genes_to_query:
                print(f"[drug_db] DGIdb API: querying {len(genes_to_query)} genes …")
            else:
                print("[drug_db] DGIdb API: querying all disease signature genes …")
            try:
                df = fetch_dgidb_api(genes_to_query or [])
                if not df.empty:
                    frames.append(df)
                    found_sources.add("dgidb_api")
                    print(f"[drug_db] DGIdb API: {len(df):,} interactions retrieved")
                else:
                    print("[drug_db] DGIdb API: returned 0 results "
                          "(network offline or no matches)")
            except Exception as exc:
                print(f"[drug_db] DGIdb API: unavailable — {exc}")
                logger.info("[drug_db] DGIdb API failed: %s", exc)

        if "chembl" not in found_sources:
            if genes_to_query:
                print(f"[drug_db] ChEMBL API: querying {len(genes_to_query)} genes …")
            else:
                print("[drug_db] ChEMBL API: no gene list provided — skipping "
                      "(pass gene_universe to enable ChEMBL API)")
            if genes_to_query:
                try:
                    df = fetch_chembl_api(genes_to_query)
                    if not df.empty:
                        frames.append(df)
                        found_sources.add("chembl_api")
                        print(f"[drug_db] ChEMBL API: {len(df):,} mechanisms retrieved")
                    else:
                        print("[drug_db] ChEMBL API: returned 0 results "
                              "(network offline or no matches)")
                except Exception as exc:
                    print(f"[drug_db] ChEMBL API: unavailable — {exc}")
                    logger.info("[drug_db] ChEMBL API failed: %s", exc)
    else:
        print("[drug_db] Live APIs: disabled (use_apis=False)")

    # ── 3. Curated built-in database (always included) ────────────────────────
    fallback = _load_curated_fallback(gene_universe)
    frames.append(fallback)
    print(
        f"[drug_db] Curated fallback: {len(fallback):,} associations "
        f"({fallback['drug_name'].nunique()} drugs, "
        f"{fallback['gene'].nunique()} genes)"
    )

    if not frames:
        raise RuntimeError(
            "[drug_db] No drug database loaded — this should never happen "
            "because the curated fallback is always included."
        )

    # ── 4. Merge, deduplicate, enforce schema ─────────────────────────────────
    print(f"\n[drug_db] Merging {len(frames)} source(s) …")
    unified = merge_databases(frames, gene_universe=gene_universe)

    print(f"\n[drug_db] ══ MERGED DATABASE ══")
    print(f"[drug_db] Total associations : {len(unified):,}")
    print(f"[drug_db] Unique drugs       : {unified['drug_name'].nunique():,}")
    print(f"[drug_db] Unique genes       : {unified['gene'].nunique():,}")
    print(f"[drug_db] Sources            : {sorted(unified['source'].unique())}")

    # Warn clearly if we ended up with only the curated fallback
    if set(unified["source"].unique()) == {"curated"}:
        print(
            "\n[drug_db] ⚠  Only the curated fallback was loaded (113 associations).\n"
            "[drug_db]    To get more drugs and better coverage, add external databases:\n"
            f"[drug_db]    Directory: {db_dir}\n"
            "[drug_db]\n"
            "[drug_db]    QUICK START (auto-download DGIdb, free, ~6 MB):\n"
            "[drug_db]      python scripts/download_drug_databases.py --dgidb\n"
            "[drug_db]\n"
            "[drug_db]    LINCS template (fill in manually):\n"
            "[drug_db]      python scripts/download_drug_databases.py --lincs-template\n"
            "[drug_db]\n"
            "[drug_db]    Full instructions:\n"
            "[drug_db]      python scripts/download_drug_databases.py\n"
            "[drug_db]\n"
            "[drug_db]    ChEMBL is queried automatically via API when network is available.\n"
        )

    return unified


def merge_databases(
    frames:        list[pd.DataFrame],
    gene_universe: list[str] | None = None,
) -> pd.DataFrame:
    """
    Merge multiple drug signature DataFrames into the unified schema.

    Deduplication strategy
    ----------------------
    When the same (drug_name, gene) pair appears in multiple sources:
    - Keep the row from the higher-confidence source
      (LINCS > DrugBank > ChEMBL > DGIdb > PharmGKB > curated).
    - Within the same source, keep the row with the higher |z_score|.

    gene_universe and the filter — design note
    ------------------------------------------
    gene_universe (the disease signature gene list) is passed here so we
    can LOG the overlap between local databases and the signature. It is
    NOT used to filter out rows from local files.

    Filtering local-file rows by gene_universe was a previous design that
    caused all DGIdb rows to disappear when gene_universe contained ENSG
    IDs (from R-based DEG that reads the original expression_matrix.csv
    before gene ID mapping). Even with HGNC symbols, filtering would
    discard drugs whose gene targets are not in the top-N signature —
    drugs whose targets partially overlap are still scientifically valid
    candidates and must reach the drug-ranking step.

    gene_universe is used only to restrict API queries (in fetch_dgidb_api
    and fetch_chembl_api), where it limits which genes are queried to avoid
    downloading the full genome-scale database.
    """
    if not frames:
        return pd.DataFrame(columns=UNIFIED_COLS)

    combined = pd.concat(frames, ignore_index=True)
    combined = _enforce_schema(combined)

    # ── Diagnostic logging: show overlap between each source and signature ────
    # This replaces the old filter that incorrectly removed local-file rows.
    if gene_universe:
        gene_set_upper = set(g.upper() for g in gene_universe)

        # Sample a few gene_universe values so the user can spot ID format issues
        sample_universe = sorted(gene_set_upper)[:5]

        for src in combined["source"].unique():
            src_mask   = combined["source"].str.lower() == src.lower()
            src_genes  = set(combined.loc[src_mask, "gene"].str.upper())
            overlap    = src_genes & gene_set_upper
            n_src      = int(src_mask.sum())
            n_genes    = len(src_genes)
            n_overlap  = len(overlap)
            sample_src = sorted(src_genes)[:5]

            print(f"[drug_db] {src}: {n_src:,} rows | "
                  f"{n_genes:,} unique genes | "
                  f"{n_overlap:,} overlap with signature")
            if n_overlap == 0 and src != "curated":
                # Diagnose a format mismatch: are genes ENSG IDs vs symbols?
                ensg_like_src = sum(
                    1 for g in src_genes if g.startswith("ENSG")
                )
                ensg_like_univ = sum(
                    1 for g in gene_set_upper if g.startswith("ENSG")
                )
                print(f"[drug_db]   ⚠  Zero overlap for '{src}'.")
                print(f"[drug_db]   Sample {src} genes    : {sample_src}")
                print(f"[drug_db]   Sample universe genes : {sample_universe}")
                if ensg_like_univ > len(gene_set_upper) * 0.3:
                    print(f"[drug_db]   ↳ gene_universe contains ENSG IDs "
                          f"({ensg_like_univ}/{len(gene_set_upper)}).")
                    print(f"[drug_db]     This means R-based DEG ran on the "
                          f"original ENSG expression matrix.")
                    print(f"[drug_db]     The signature genes are ENSG IDs; "
                          f"DGIdb uses HGNC symbols → no overlap.")
                    print(f"[drug_db]     Drug ranking will still work: "
                          f"all {n_src:,} DGIdb rows are kept.")
                    print(f"[drug_db]     For better scoring, ensure gene ID "
                          f"mapping runs before DEG analysis.")
                elif ensg_like_src > len(src_genes) * 0.3:
                    print(f"[drug_db]   ↳ {src} genes appear to be ENSG IDs "
                          f"({ensg_like_src}/{n_genes}) — expected HGNC symbols.")
                else:
                    print(f"[drug_db]   ↳ Both use symbol format but no genes match.")
                    print(f"[drug_db]     Check that gene ID mapping completed "
                          f"successfully before DEG.")

    # ── Source confidence hierarchy for conflict resolution ───────────────────
    source_rank = {
        "lincs": 5, "lincs_api": 5,
        "drugbank": 4,
        "chembl": 3, "chembl_api": 3,
        "dgidb": 2,  "dgidb_api": 2,
        "pharmgkb": 2,
        "curated": 1,
    }
    combined["_src_rank"] = combined["source"].str.lower().map(
        lambda s: max((v for k, v in source_rank.items() if k in s), default=1)
    )

    # Sort so highest-rank / highest-|z_score| comes first
    combined["_abs_z"] = combined["z_score"].abs()
    combined = combined.sort_values(
        ["_src_rank", "_abs_z"], ascending=[False, False]
    )

    # Deduplicate on (drug_name, gene) — keep first (= highest priority)
    deduped = combined.drop_duplicates(subset=["drug_name", "gene"], keep="first")
    deduped = (
        deduped.drop(columns=["_src_rank", "_abs_z"])
               .sort_values(["drug_name", "gene"])
               .reset_index(drop=True)
    )
    n_removed = len(combined) - len(deduped)
    if n_removed:
        logger.info("[drug_db] Dedup removed %d duplicate (drug, gene) pairs "
                    "(kept highest-priority source)", n_removed)
    return deduped


def save_unified_db(df: pd.DataFrame, path: str | Path) -> None:
    """Save the unified drug database to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[drug_db] Saved {len(df):,} associations → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Source loaders
# ══════════════════════════════════════════════════════════════════════════════

def load_lincs(path: str | Path) -> pd.DataFrame:
    """
    Parse LINCS L1000 signatures into the unified Novagen schema.

    Supported formats
    -----------------
    Format A  (wide / aggregated):
        Required columns: pert_iname (or drug_name), up_genes, dn_genes
        Gene lists: comma, pipe, semicolon, or space-separated HGNC symbols.
        Source:  Novagen template, clue.io Level-5, GEO GSE92742 supplementary.
        RECOMMENDED format — easiest to create and most reliable.

    Format B  (long / per-gene):
        Required columns: pert_iname (or drug_name), pr_gene_symbol (or gene),
                          z_score (or modz or score)
        Source:  LINCS GCTX exports, clue.io long-format downloads.

    File types:  .csv, .tsv, .txt, .gz (any of the above compressed)
    Comment lines beginning with '#' are automatically skipped.

    MVP-compatible input format (create your own)
    ----------------------------------------------
    The simplest way to add LINCS data without the full download:

        python scripts/download_drug_databases.py --lincs-template

    This creates data/drug_databases/lincs_signatures_TEMPLATE.csv with
    example rows. Fill in HGNC gene symbols, rename to lincs_signatures.csv.

    Real LINCS download
    -------------------
    Full Level-5 aggregated signatures (~100 MB) are available at:
        https://clue.io/releases/data-dashboard  (free registration required)
    GEO alternative (no registration):
        GSE92742 (Phase I) or GSE70138 (Phase II) supplementary files.
    WARNING: GEO LINCS files may use Entrez IDs instead of gene symbols in
    up_genes/dn_genes columns. Convert to HGNC symbols before use.
    """
    import gzip as _gzip

    path = Path(path)
    print(f"[lincs] Loading: {path.name}  ({path.stat().st_size / 1024:.0f} KB)")

    # ── Read file, skipping comment lines, handling .gz ───────────────────────
    suffix      = path.suffix.lower()
    is_gz       = suffix == ".gz"
    real_suffix = Path(path.stem).suffix.lower() if is_gz else suffix
    sep = "\t" if real_suffix in (".tsv", ".txt", ".gct") else ","

    try:
        if is_gz:
            with _gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
                df_raw = pd.read_csv(f, sep=sep, low_memory=False, comment="#")
        else:
            df_raw = pd.read_csv(path, sep=sep, low_memory=False, comment="#")
    except Exception as exc:
        print(f"[lincs] ✗ Failed to read {path.name}: {exc}")
        return pd.DataFrame(columns=UNIFIED_COLS)

    df_raw.columns = df_raw.columns.str.lower().str.strip()
    print(f"[lincs] {len(df_raw):,} rows × {len(df_raw.columns)} columns | "
          f"cols: {list(df_raw.columns[:6])}")

    if df_raw.empty:
        print("[lincs] ✗ File is empty after skipping comment lines.")
        return pd.DataFrame(columns=UNIFIED_COLS)

    # ── Format A: up_genes / dn_genes (wide format) ───────────────────────────
    if "up_genes" in df_raw.columns or "dn_genes" in df_raw.columns:
        print("[lincs] Detected Format A (wide: up_genes / dn_genes)")
        drug_col = _find_col(df_raw, ["pert_iname", "pert_id", "sig_id",
                                       "drug_name", "drug", "compound", "name"])

        # ── Entrez ID detection ───────────────────────────────────────────────
        # Real GEO LINCS files (GSE92742/GSE70138) sometimes store Entrez IDs
        # (pure integers like "7157,672,1956") in up_genes/dn_genes instead of
        # HGNC symbols ("TP53,BRCA1,EGFR"). Entrez IDs produce zero overlap with
        # the drug-gene scoring step which expects HGNC symbols.
        sample_col = "up_genes" if "up_genes" in df_raw.columns else "dn_genes"
        sample_val = str(df_raw[sample_col].dropna().iloc[0]) if len(df_raw) > 0 else ""
        # A value is likely Entrez IDs if all tokens are numeric
        sample_tokens = [t.strip() for t in re.split(r"[,|;\s]+", sample_val)
                         if t.strip()][:10]
        _uses_entrez = (
            len(sample_tokens) > 0
            and all(t.isdigit() for t in sample_tokens)
        )
        if _uses_entrez:
            print(f"[lincs] ⚠  Gene lists appear to contain Entrez IDs "
                  f"(sample: '{sample_val[:60]}').")
            print("[lincs]    Drug scoring requires HGNC gene symbols (TP53, ERBB2, ...).")
            print("[lincs]    Convert Entrez IDs to symbols before loading, or use")
            print("[lincs]    the Novagen template format:")
            print("[lincs]    python scripts/download_drug_databases.py --lincs-template")
            print("[lincs]    Loading anyway — overlap with disease signature may be zero.")

        # Fully vectorised expansion using pandas explode
        frames_ab: list[pd.DataFrame] = []

        for direction, col_name, z_val in [("up", "up_genes", 2.0),
                                            ("down", "dn_genes", -2.0)]:
            if col_name not in df_raw.columns:
                continue

            # Build a slim 2-column frame: drug | gene_list_string
            slim = df_raw[[drug_col, col_name]].copy()
            slim.columns = ["drug_name", "gene_list"]
            slim = slim.dropna(subset=["drug_name"])
            slim = slim[slim["drug_name"].astype(str).str.strip().str.lower() != "nan"]

            # Split the gene list string into a Python list per row.
            # Uses _split_gene_list which handles comma, pipe, semicolon, space, JSON.
            slim["gene"] = (
                slim["gene_list"]
                .fillna("")
                .astype(str)
                .apply(_split_gene_list)
            )
            # Explode: one row per gene
            slim = slim.explode("gene").dropna(subset=["gene"])
            slim = slim[slim["gene"] != ""]

            if slim.empty:
                continue

            slim["effect"]     = direction
            slim["z_score"]    = z_val
            slim["source"]     = "lincs"
            slim["confidence"] = "high"
            slim["mechanism"]  = ""
            frames_ab.append(slim[UNIFIED_COLS])

        if frames_ab:
            result = pd.concat(frames_ab, ignore_index=True)
        else:
            result = pd.DataFrame(columns=UNIFIED_COLS)

        # Uppercase gene symbols to match the rest of the pipeline
        if not result.empty:
            result["gene"] = result["gene"].str.upper()

        print(f"[lincs] Format A → {len(result):,} gene-drug rows, "
              f"{result['drug_name'].nunique() if not result.empty else 0} drugs")
        return result

    # ── Format B: long format with z_score ────────────────────────────────────
    z_candidates = ["z_score", "zscore", "modz", "value", "score"]
    if any(c in df_raw.columns for c in z_candidates):
        print("[lincs] Detected Format B (long: one gene per row with z_score)")
        drug_col = _find_col(df_raw, ["pert_iname", "pert_id", "drug_name",
                                       "drug", "compound", "name"])
        gene_col = _find_col(df_raw, ["pr_gene_symbol", "gene_symbol", "gene",
                                       "symbol", "target"])
        z_col    = _find_col(df_raw, z_candidates)
        dir_col  = _find_col(df_raw, ["direction", "effect", "pert_type"],
                              required=False)

        # Vectorised: build effect from z_score sign
        drugs   = df_raw[drug_col].astype(str).str.strip()
        genes   = df_raw[gene_col].astype(str).str.strip()
        zscores = pd.to_numeric(df_raw[z_col], errors="coerce")

        if dir_col:
            effects = df_raw[dir_col].astype(str).map(_parse_dir)
        else:
            effects = zscores.apply(lambda z: "up" if (not np.isnan(z) and z > 0)
                                    else "down")

        valid = (drugs != "") & (drugs.str.lower() != "nan") &                 (genes != "") & (genes.str.lower() != "nan")

        rows = [
            _make_row(d, g, e, z, "lincs", "high", "")
            for d, g, e, z in zip(
                drugs[valid], genes[valid], effects[valid], zscores[valid]
            )
        ]
        result = pd.DataFrame(rows) if rows else pd.DataFrame(columns=UNIFIED_COLS)
        print(f"[lincs] Format B → {len(result):,} gene-drug rows, "
              f"{result['drug_name'].nunique() if not result.empty else 0} drugs")
        return result

    # ── Format C: generic fallback ────────────────────────────────────────────
    print("[lincs] Trying generic parser (unknown column layout)")
    return _parse_generic(df_raw, source="lincs")


def load_drugbank(path: str | Path) -> pd.DataFrame:
    """
    Parse DrugBank drug–target interaction file.

    Handles:
    - drug_target_identifiers.csv  (from DrugBank full database download)
    - drug_links.csv               (simplified links file)
    - Custom export with columns: name, gene_name, action/mechanism
    """
    path   = Path(path)
    sep    = "\t" if path.suffix in (".tsv", ".txt") else ","
    df_raw = pd.read_csv(path, sep=sep, low_memory=False)
    df_raw.columns = df_raw.columns.str.lower().str.replace(" ", "_")

    drug_col = _find_col(df_raw, ["name", "drug_name", "drug", "compound",
                                   "generic_name", "common_name"])
    gene_col = _find_col(df_raw, ["gene_name", "gene", "target", "symbol",
                                   "hgnc_symbol", "genesymbol"])
    action_col = _find_col(df_raw, ["pharmacological_action", "action",
                                     "mechanism", "interaction_type",
                                     "general_function"], required=False)

    rows = []
    for _, row in df_raw.iterrows():
        drug = str(row.get(drug_col, "")).strip()
        gene = str(row.get(gene_col, "")).strip()
        if not drug or not gene or drug.lower() == "nan" or gene.lower() == "nan":
            continue
        action_text = str(row.get(action_col, "")) if action_col else ""
        effect, conf, z = _action_to_effect(action_text)
        rows.append(_make_row(drug, gene, effect, z, "drugbank", conf, action_text))

    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=UNIFIED_COLS)


def load_dgidb(path: str | Path) -> pd.DataFrame:
    """
    Parse a DGIdb interactions file (TSV or CSV) into the unified Novagen schema.

    Supported column layouts
    ------------------------
    Real DGIdb download (dgidb.org/downloads → "Interactions"):
        gene_claim_name, gene_concept_id, gene_name,
        interaction_source_db_name, interaction_source_db_version,
        interaction_type, interaction_score,
        drug_claim_name, drug_concept_id, drug_name,
        approved, immunotherapy, anti_neoplastic

    DGIdb v4 legacy:
        gene_name, drug_name, interaction_claim_source, interaction_types, pmids

    DGIdb v5 API format:
        gene_name, drug_name, drug_concept_id, interaction_score,
        interaction_types, sources

    All layouts are handled automatically by column-name detection.
    The column used for each role is logged so you can verify it.

    How to get the file
    -------------------
    1. Go to  https://dgidb.org/downloads
    2. Click "Interactions TSV" — save as  interactions.tsv
    3. Place in  data/drug_databases/dgidb_interactions.tsv
    OR run:  python scripts/download_drug_databases.py --dgidb
    """
    path = Path(path)
    size_bytes = path.stat().st_size
    size_kb    = size_bytes // 1024
    print(f"[dgidb] Loading: {path.name}  ({size_kb:,} KB)")

    # ── Step 1: Pre-read sanity check — detect HTML / wrong file type ─────────
    # When users download the DGIdb *web page* instead of the TSV, or when a
    # network redirect returns an HTML error page, pd.read_csv silently parses
    # the HTML tags as column names and gives a confusing "gene_name not found"
    # error. We detect this before pandas ever sees the file.
    if size_bytes == 0:
        print(f"[dgidb] ✗ File is empty (0 bytes). Check the download.")
        return pd.DataFrame(columns=UNIFIED_COLS)

    try:
        with open(path, "rb") as fh:
            first_512 = fh.read(512).decode("utf-8", errors="replace")
    except Exception as exc:
        print(f"[dgidb] ✗ Cannot open {path.name}: {exc}")
        return pd.DataFrame(columns=UNIFIED_COLS)

    stripped = first_512.lstrip()
    if stripped.startswith("<!") or stripped.startswith("<html") \
            or "<html" in first_512.lower()[:200]:
        print(f"[dgidb] ✗ File appears to be an HTML page, not a TSV.")
        print(f"[dgidb]   This usually means the download was a login/redirect page.")
        print(f"[dgidb]   Fix: download the actual TSV file:")
        print(f"[dgidb]     1. Go to https://dgidb.org/downloads")
        print(f"[dgidb]     2. Click 'Interactions TSV' to download the data file")
        print(f"[dgidb]     3. Save as data/drug_databases/dgidb_interactions.tsv")
        print(f"[dgidb]   OR run: python scripts/download_drug_databases.py --dgidb")
        print(f"[dgidb]   First 120 chars of file: {first_512[:120]!r}")
        return pd.DataFrame(columns=UNIFIED_COLS)

    # ── Step 2: Auto-detect separator ─────────────────────────────────────────
    # Prefer explicit suffix, but sniff the first data line as a fallback.
    # This handles files renamed without the correct extension.
    suffix = path.suffix.lower()
    if suffix in (".tsv", ".txt"):
        sep = "\t"
    elif suffix == ".csv":
        sep = ","
    else:
        # Sniff from the first content line
        first_line = first_512.splitlines()[0] if first_512.strip() else ""
        sep = "\t" if first_line.count("\t") > first_line.count(",") else ","
        print(f"[dgidb] Auto-detected separator: "
              f"{'TAB' if sep == chr(9) else 'COMMA'} "
              f"(tabs={first_line.count(chr(9))}, "
              f"commas={first_line.count(',')})")

    # ── Step 3: Read file ──────────────────────────────────────────────────────
    # IMPORTANT: do NOT include "NA", "N/A", "null", "NULL" in na_values.
    # DGIdb drug_name values such as bare "NA" would be silently converted to
    # NaN and then dropped by the valid-row filter, losing real data.
    # We only treat the empty string as a missing value.
    try:
        df_raw = pd.read_csv(
            path,
            sep       = sep,
            low_memory = False,
            na_values  = [""],      # only empty string → NaN; NOT "NA", "NULL" etc.
            keep_default_na = False, # prevent pandas from auto-treating "NA", "N/A" etc.
        )
    except Exception as exc:
        print(f"[dgidb] ✗ pd.read_csv failed: {exc}")
        print(f"[dgidb]   Separator used: {'TAB' if sep == chr(9) else 'COMMA'}")
        print(f"[dgidb]   First 200 chars: {first_512[:200]!r}")
        return pd.DataFrame(columns=UNIFIED_COLS)

    # ── Step 4: Normalise column names ────────────────────────────────────────
    df_raw.columns = df_raw.columns.str.lower().str.strip()

    print(f"[dgidb] File read: {len(df_raw):,} rows × {len(df_raw.columns)} columns")
    print(f"[dgidb] Columns detected: {list(df_raw.columns)}")

    if df_raw.empty:
        print("[dgidb] ✗ File parsed but contains zero rows.")
        return pd.DataFrame(columns=UNIFIED_COLS)

    # ── Step 5: Column mapping ─────────────────────────────────────────────────
    # The real DGIdb download has 'gene_name', 'drug_name', 'interaction_type'
    # (singular), and 'interaction_score'. All are detected by the search lists.
    try:
        gene_col = _find_col(df_raw, [
            "gene_name",          # real DGIdb download, v4, v5 API
            "gene",               # generic
            "symbol",
            "hgnc_symbol",
        ])
        drug_col = _find_col(df_raw, [
            "drug_name",          # real DGIdb download, v4, v5 API
            "drug",
            "compound",
            "drug_claim_name",    # present in real DGIdb file (secondary preference)
            "name",
        ])
    except ValueError as exc:
        print(f"[dgidb] ✗ Required column not found: {exc}")
        print(f"[dgidb]   Available columns: {list(df_raw.columns)}")
        print(f"[dgidb]   Expected at least 'gene_name' and 'drug_name'.")
        return pd.DataFrame(columns=UNIFIED_COLS)

    # Optional columns — 'interaction_type' (real file) or 'interaction_types' (v5 API)
    type_col = _find_col(df_raw, [
        "interaction_type",       # real DGIdb download (singular)
        "interaction_types",      # v5 API format (plural)
        "type",
        "action",
    ], required=False)

    score_col = _find_col(df_raw, [
        "interaction_score",      # real DGIdb download and v5 API
        "score",
    ], required=False)

    # Verify score_col is actually numeric before using it
    if score_col:
        numeric_check = pd.to_numeric(df_raw[score_col], errors="coerce")
        if numeric_check.notna().sum() == 0:
            print(f"[dgidb] Note: '{score_col}' column has no numeric values — ignoring")
            score_col = ""

    print(f"[dgidb] Column mapping:")
    print(f"[dgidb]   gene         → '{gene_col}'")
    print(f"[dgidb]   drug_name    → '{drug_col}'")
    print(f"[dgidb]   effect/type  → '{type_col or 'not found — defaulting to down'}'")
    print(f"[dgidb]   score        → '{score_col or 'not found'}'")

    # ── Step 6: Build valid-row mask ───────────────────────────────────────────
    # Use fillna("") before astype(str) so that real NaN cells become ""
    # rather than the float NaN object, which behaves unexpectedly with
    # .str accessor comparisons (NaN != "nan" at Python level but str NaN
    # is truthy for != comparisons via pandas .str methods).
    genes_s = df_raw[gene_col].fillna("").astype(str).str.strip()
    drugs_s = df_raw[drug_col].fillna("").astype(str).str.strip()

    # Use drug_name preferentially but fall back to drug_claim_name if blank.
    # The real DGIdb download always has drug_claim_name; drug_name can be empty
    # for uncommon/unverified compounds.
    if "drug_claim_name" in df_raw.columns and drug_col == "drug_name":
        claim_s = df_raw["drug_claim_name"].fillna("").astype(str).str.strip()
        # where(cond, other): keep original when cond is True, fill with other when False
        # We want: fill from claim when drug_name is blank
        drugs_s = drugs_s.where(drugs_s != "", other=claim_s)
        n_filled = (drugs_s == claim_s).sum()
        if n_filled > 0:
            print(f"[dgidb] Note: {n_filled:,} blank 'drug_name' values "
                  f"filled from 'drug_claim_name'")

    valid = (genes_s != "") & (drugs_s != "")
    n_total   = len(df_raw)
    n_valid   = int(valid.sum())
    n_skipped = n_total - n_valid

    if n_skipped > 0:
        print(f"[dgidb] Skipped {n_skipped:,} rows "
              f"({n_skipped/n_total*100:.1f}%) with missing gene or drug name")

    if n_valid == 0:
        print(f"[dgidb] ✗ No valid rows after filtering. "
              f"Detected gene col='{gene_col}', drug col='{drug_col}'.")
        print(f"[dgidb]   First 3 raw rows:")
        print(df_raw[[gene_col, drug_col]].head(3).to_string())
        return pd.DataFrame(columns=UNIFIED_COLS)

    df_valid = df_raw[valid].copy()
    genes_v  = genes_s[valid].values
    drugs_v  = drugs_s[valid].values

    # ── Step 7: Interaction type and score ────────────────────────────────────
    itypes_v: list | np.ndarray
    if type_col:
        itypes_v = df_valid[type_col].fillna("").astype(str).values
    else:
        itypes_v = [""] * len(df_valid)

    if score_col:
        scores_v = pd.to_numeric(df_valid[score_col], errors="coerce").values
    else:
        scores_v = np.full(len(df_valid), np.nan)

    # ── Step 8: Build output rows ─────────────────────────────────────────────
    rows: list[dict] = []
    for gene, drug, raw_type, score in zip(genes_v, drugs_v, itypes_v, scores_v):
        gene = str(gene).strip()
        drug = str(drug).strip()
        if not gene or not drug:   # fillna already handled NaN → ""
            continue
        itype_str = _normalise_interaction_type(raw_type)
        effect, conf, z = _action_to_effect(itype_str)
        if not np.isnan(score) and score > 0:
            z = -abs(score) if effect == "down" else abs(score)
        rows.append(_make_row(drug, gene, effect, z, "dgidb", conf, itype_str))

    result = pd.DataFrame(rows) if rows else pd.DataFrame(columns=UNIFIED_COLS)
    n_drugs = result["drug_name"].nunique() if not result.empty else 0
    n_genes = result["gene"].nunique()      if not result.empty else 0
    print(f"[dgidb] ✓ Parsed {len(result):,} associations | "
          f"{n_drugs:,} drugs | {n_genes:,} genes")
    return result


def _normalise_interaction_type(raw) -> str:
    """
    Normalise DGIdb interaction_types field to a single plain string.

    The field varies across DGIdb versions:
      v4 file:  "inhibitor"  or  "inhibitor,antagonist"
      v5 file:  '["inhibitor","antagonist"]'  or  "inhibitor|antagonist"
      API v2:   list object  ["inhibitor", "antagonist"]
    Returns the first recognisable term (inhibitor wins over activator).
    """
    if isinstance(raw, list):
        terms = [str(t).strip().lower() for t in raw if t]
    else:
        s = str(raw).strip()
        if not s or s.lower() in ("nan", "none", ""):
            return ""
        # Strip JSON-like brackets
        s = s.strip("[]").replace('"', "").replace("'", "")
        # Split on comma, pipe, or semicolon
        terms = [t.strip().lower() for t in re.split(r"[,|;]", s) if t.strip()]

    if not terms:
        return ""

    # Inhibitor terms take precedence (conservative direction assignment)
    for t in terms:
        if any(kw in t for kw in ("inhibitor", "antagonist", "blocker",
                                   "suppressor", "inactivator")):
            return t
    return terms[0]


def load_chembl_file(path: str | Path) -> pd.DataFrame:
    """
    Parse ChEMBL drug–target mechanism file (exported CSV/TSV).

    Expected columns: molecule_name (or pref_name), target_gene_symbol,
                      action_type, mechanism_of_action
    """
    path   = Path(path)
    sep    = "\t" if path.suffix in (".tsv", ".txt") else ","
    df_raw = pd.read_csv(path, sep=sep, low_memory=False)
    df_raw.columns = df_raw.columns.str.lower().str.strip()

    drug_col = _find_col(df_raw, ["molecule_name", "pref_name", "drug_name",
                                   "name", "compound_name"])
    gene_col = _find_col(df_raw, ["target_gene_symbol", "gene_symbol",
                                   "gene", "target", "symbol"])
    mech_col = _find_col(df_raw, ["mechanism_of_action", "action_type",
                                   "action", "mechanism"], required=False)

    rows = []
    for _, row in df_raw.iterrows():
        drug = str(row.get(drug_col, "")).strip()
        gene = str(row.get(gene_col, "")).strip()
        if not drug or not gene:
            continue
        mech = str(row.get(mech_col, "")) if mech_col else ""
        effect, conf, z = _action_to_effect(mech)
        rows.append(_make_row(drug, gene, effect, z, "chembl", conf, mech))

    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=UNIFIED_COLS)


def load_pharmgkb(path: str | Path) -> pd.DataFrame:
    """
    Parse PharmGKB relationships.tsv.

    Key columns: Entity1_id, Entity1_type, Entity2_id, Entity2_type,
                 Evidence, Association, PK, PD
    We extract Gene–Drug associations only.
    """
    path   = Path(path)
    sep    = "\t" if path.suffix in (".tsv", ".txt") else ","
    df_raw = pd.read_csv(path, sep=sep, low_memory=False, comment="#")
    df_raw.columns = df_raw.columns.str.lower().str.strip()

    rows = []
    for _, row in df_raw.iterrows():
        e1_type = str(row.get("entity1_type", "")).lower()
        e2_type = str(row.get("entity2_type", "")).lower()

        # Extract gene and drug (may appear in either order)
        if "gene" in e1_type and "chemical" in e2_type:
            gene = str(row.get("entity1_name", row.get("entity1_id", ""))).strip()
            drug = str(row.get("entity2_name", row.get("entity2_id", ""))).strip()
        elif "chemical" in e1_type and "gene" in e2_type:
            drug = str(row.get("entity1_name", row.get("entity1_id", ""))).strip()
            gene = str(row.get("entity2_name", row.get("entity2_id", ""))).strip()
        else:
            continue

        if not gene or not drug:
            continue

        assoc = str(row.get("association", "")).lower()
        evidence = str(row.get("evidence", "")).lower()
        conf = "high" if "1a" in evidence or "1b" in evidence else \
               "medium" if "2a" in evidence or "2b" in evidence else "low"
        effect, _, z = _action_to_effect(assoc)
        rows.append(_make_row(drug, gene, effect, z, "pharmgkb", conf, assoc))

    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=UNIFIED_COLS)


# ══════════════════════════════════════════════════════════════════════════════
# REST API fetchers
# ══════════════════════════════════════════════════════════════════════════════

# ── DGIdb GraphQL query (v5 API, preferred) ──────────────────────────────────
_DGIDB_GRAPHQL_URL = "https://dgidb.org/api/graphql"
_DGIDB_GRAPHQL_QUERY = """
query getInteractions($genes: [String!]!) {
  genes(names: $genes) {
    name
    interactions {
      drug { name conceptId }
      interactionScore
      interactionTypes { type directionality }
    }
  }
}
"""

def fetch_dgidb_api(genes: list[str]) -> pd.DataFrame:
    """
    Query DGIdb for drug–gene interactions.

    Strategy
    --------
    1. Try DGIdb v5 GraphQL API (https://dgidb.org/api/graphql)
       - Supports batch queries of any size
       - Returns structured interaction types with directionality
       - Current production API as of 2024

    2. Fall back to DGIdb v2 REST API (https://dgidb.org/api/v2/interactions.json)
       - Deprecated but still functional
       - Returns matchedTerms with interactions list

    Both paths convert to the unified Novagen schema.
    All network errors are caught and logged — never crashes the pipeline.

    Parameters
    ----------
    genes : list of HGNC gene symbols to query

    Returns
    -------
    pd.DataFrame in unified schema, or empty DataFrame on failure.
    """
    if not genes:
        return pd.DataFrame(columns=UNIFIED_COLS)

    try:
        import requests
    except ImportError:
        print("[dgidb_api] ✗ requests not installed — skipping DGIdb API")
        return pd.DataFrame(columns=UNIFIED_COLS)

    print(f"[dgidb_api] Querying {len(genes)} genes via DGIdb API …")
    print("[dgidb_api] Attempt 1: GraphQL v5 (https://dgidb.org/api/graphql)")

    # ── Attempt 1: GraphQL v5 ─────────────────────────────────────────────────
    rows = _fetch_dgidb_graphql(genes, requests)
    if rows is not None:
        result = pd.DataFrame(rows) if rows else pd.DataFrame(columns=UNIFIED_COLS)
        print(f"[dgidb_api] ✓ GraphQL v5: {len(result):,} interactions "
              f"({result['drug_name'].nunique() if not result.empty else 0} drugs)")
        if result.empty:
            print("[dgidb_api] ⚠  GraphQL returned 0 results for these genes.")
            print("[dgidb_api]    This can happen when genes are not in DGIdb.")
            print("[dgidb_api]    Consider downloading the full file instead:")
            print("[dgidb_api]    python scripts/download_drug_databases.py --dgidb")
        return result

    # ── Attempt 2: REST v2 fallback ───────────────────────────────────────────
    print("[dgidb_api] GraphQL unavailable — trying REST v2 fallback …")
    rows = _fetch_dgidb_rest_v2(genes, requests)
    if rows is not None:
        result = pd.DataFrame(rows) if rows else pd.DataFrame(columns=UNIFIED_COLS)
        print(f"[dgidb_api] ✓ REST v2: {len(result):,} interactions "
              f"({result['drug_name'].nunique() if not result.empty else 0} drugs)")
        return result

    print("[dgidb_api] ✗ Both DGIdb API endpoints failed.")
    print("[dgidb_api]   Most likely cause: no network access.")
    print("[dgidb_api]   Fix: download the interactions file manually:")
    print("[dgidb_api]     python scripts/download_drug_databases.py --dgidb")
    print("[dgidb_api]   Or download from: https://dgidb.org/downloads")
    print("[dgidb_api]   Save as: data/drug_databases/dgidb_interactions.tsv")
    return pd.DataFrame(columns=UNIFIED_COLS)


def _fetch_dgidb_graphql(genes: list[str], requests) -> list[dict] | None:
    """
    Query DGIdb v5 GraphQL endpoint. Returns list of row dicts or None on error.
    Batches up to 200 genes per request to avoid gateway timeouts.
    """
    rows: list[dict] = []
    batch_size = 200

    for batch_start in range(0, len(genes), batch_size):
        batch = genes[batch_start: batch_start + batch_size]

        for attempt in range(_RETRIES):
            wait = 2 ** attempt
            try:
                resp = requests.post(
                    _DGIDB_GRAPHQL_URL,
                    json={"query": _DGIDB_GRAPHQL_QUERY,
                          "variables": {"genes": batch}},
                    headers={"Content-Type": "application/json"},
                    timeout=_TIMEOUT,
                )
                if resp.status_code == 429:
                    logger.debug("[dgidb_api] GraphQL rate limited, waiting %ds", wait)
                    time.sleep(wait)
                    continue
                if resp.status_code >= 500:
                    logger.debug("[dgidb_api] GraphQL server error %d", resp.status_code)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()

                payload = resp.json()
                if "errors" in payload:
                    err_msg = str(payload["errors"][:1])
                    # Schema/query errors are permanent — fall back to REST v2
                    # Network/timeout errors are transient — already handled above
                    logger.debug("[dgidb_api] GraphQL errors: %s", err_msg)
                    print(f"[dgidb_api] GraphQL returned errors: {err_msg[:120]}")
                    print("[dgidb_api] Falling back to REST v2 …")
                    return None   # triggers REST v2 fallback

                for gene_node in payload.get("data", {}).get("genes", []):
                    gene = str(gene_node.get("name", "")).strip().upper()
                    for iact in gene_node.get("interactions", []):
                        drug = str((iact.get("drug") or {}).get("name", "")).strip()
                        if not drug or not gene:
                            continue
                        score = _safe_float(iact.get("interactionScore", np.nan))

                        # interactionTypes is a list of {type, directionality}
                        itypes = iact.get("interactionTypes") or []
                        directionality = ""
                        itype_label    = ""
                        for t in itypes:
                            if isinstance(t, dict):
                                itype_label    = str(t.get("type", "")).lower()
                                directionality = str(t.get("directionality", "")).lower()
                                break

                        # Map directionality to effect
                        if "inhibitory" in directionality or "negative" in directionality:
                            effect, conf = "down", "high"
                            z = -abs(score) if not np.isnan(score) else -2.0
                        elif "stimulatory" in directionality or "positive" in directionality:
                            effect, conf = "up", "high"
                            z = abs(score) if not np.isnan(score) else 2.0
                        else:
                            effect, conf, z = _action_to_effect(itype_label)
                            if not np.isnan(score):
                                z = -abs(score) if effect == "down" else abs(score)

                        rows.append(_make_row(drug, gene, effect, z,
                                              "dgidb_api", conf, itype_label))
                break  # successful chunk

            except Exception as exc:
                if attempt == _RETRIES - 1:
                    logger.debug("[dgidb_api] GraphQL chunk failed after %d attempts: %s",
                                 _RETRIES, exc)
                    return None
                time.sleep(wait)

    return rows


def _fetch_dgidb_rest_v2(genes: list[str], requests) -> list[dict] | None:
    """
    Query DGIdb v2 REST API (deprecated but still functional fallback).
    Returns list of row dicts or None if endpoint is unreachable.
    """
    rows: list[dict] = []

    for i in range(0, len(genes), 100):
        chunk = genes[i: i + 100]

        for attempt in range(_RETRIES):
            wait = 2 ** attempt
            try:
                resp = requests.get(
                    _DGIDB_URL,
                    params={"genes": ",".join(chunk)},
                    timeout=_TIMEOUT,
                )
                if resp.status_code == 429:
                    time.sleep(wait); continue
                if resp.status_code >= 500:
                    time.sleep(wait); continue
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception as exc:
                if attempt == _RETRIES - 1:
                    logger.debug("[dgidb_api] REST v2 chunk failed: %s", exc)
                    return None
                time.sleep(wait)
        else:
            continue

        for match in data.get("matchedTerms", []):
            gene = str(match.get("geneName", "")).strip().upper()
            for interaction in match.get("interactions", []):
                drug = str(interaction.get("drugName", "")).strip()
                if not drug or not gene:
                    continue
                # interactionTypes is a list in the API response
                itypes_raw = interaction.get("interactionTypes", [])
                itype_str  = _normalise_interaction_type(itypes_raw)
                effect, conf, z = _action_to_effect(itype_str)
                rows.append(_make_row(drug, gene, effect, z,
                                      "dgidb_api", conf, itype_str))

    return rows


def fetch_chembl_api(
    genes:     list[str],
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """
    Query ChEMBL REST API for drug mechanism-of-action data.

    Approach (two-step)
    -------------------
    Step 1: GET /target_component.json?targets__gene_symbol=GENE
            Returns target_chembl_id values for human single-protein targets.
            This is the correct way to map gene symbols to ChEMBL targets.

    Step 2: GET /mechanism.json?target_chembl_id=CHEMBLXXXX&limit=200
            Returns all drug mechanisms (molecule_name, mechanism_of_action)
            for that target.

    Why not the one-step approach?
    The single-step filter ?target_component_synonyms=GENE uses a single
    underscore, which is NOT a valid ChEMBL REST filter parameter. The
    correct Django ORM filter would need double underscores. The two-step
    approach is slower but reliable and well-documented.

    Features
    --------
    - Disk cache (data/cache/chembl_cache.json.gz): genes already fetched
      are served from disk — no repeated API calls across pipeline runs.
    - Per-gene retry with exponential back-off (3 attempts per request).
    - Progress logging every 10 genes.
    - Never crashes the pipeline: all network errors return partial results.

    Parameters
    ----------
    genes     : list of HGNC gene symbols (e.g. ["TP53", "BRCA1", "ERBB2"])
    cache_dir : directory for the disk cache. Default: data/cache/

    Returns
    -------
    pd.DataFrame in unified schema, or empty DataFrame on failure.
    """
    if not genes:
        return pd.DataFrame(columns=UNIFIED_COLS)

    try:
        import requests
    except ImportError:
        print("[chembl_api] ✗ requests not installed — skipping ChEMBL API")
        return pd.DataFrame(columns=UNIFIED_COLS)

    # ── Cache setup ───────────────────────────────────────────────────────────
    if cache_dir is None:
        cache_dir = Path(__file__).resolve().parent.parent / "data" / "cache"
    cache_dir  = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "chembl_cache.json.gz"
    cache: dict[str, list[dict]] = _load_json_gz_cache(cache_path)

    rows: list[dict] = []
    genes_to_fetch = [g for g in genes if g.upper() not in cache]
    cached_hits    = [g for g in genes if g.upper() in cache]

    # Serve cached results first
    for gene in cached_hits:
        rows.extend(cache[gene.upper()])

    if not genes_to_fetch:
        result = pd.DataFrame(rows) if rows else pd.DataFrame(columns=UNIFIED_COLS)
        print(f"[chembl_api] All {len(genes)} genes served from cache "
              f"→ {len(result):,} rows")
        return result

    print(f"[chembl_api] Querying ChEMBL for {len(genes_to_fetch)} genes "
          f"({len(cached_hits)} already cached) …")
    print(f"[chembl_api] Using two-step approach: "
          f"gene symbol → target ID → drug mechanisms")

    n_success, n_fail, n_no_target = 0, 0, 0

    for idx, gene in enumerate(genes_to_fetch):
        gene_upper = gene.upper()
        gene_rows: list[dict] = []

        # ── Step 1: gene symbol → ChEMBL target IDs ──────────────────────────
        # CORRECT endpoint: /target.json with target_synonym param.
        # The old /target_component.json with targets__gene_symbol is a Django
        # ORM double-underscore filter that does NOT work in the public REST API
        # — it returned empty results for every gene, causing 0 drugs to load.
        #
        # We try two strategies and merge results:
        #   A) target_synonym=GENE  (matches gene name in synonym list)
        #   B) target_components__accession lookup is not needed since A covers it.
        target_ids: list[str] = []
        for attempt in range(_RETRIES):
            wait = 2 ** attempt
            try:
                resp = requests.get(
                    f"{_CHEMBL_URL}/target.json",
                    params={
                        "target_synonym":  gene,          # correct param name
                        "organism":        "Homo sapiens",
                        "target_type":     "SINGLE PROTEIN",
                        "limit":           10,
                        "format":          "json",
                    },
                    timeout=_TIMEOUT,
                )
                if resp.status_code == 429:
                    time.sleep(wait); continue
                if resp.status_code >= 500:
                    time.sleep(wait); continue
                resp.raise_for_status()

                # Response structure: {"targets": [{"target_chembl_id": "...", ...}]}
                for tgt in resp.json().get("targets", []):
                    tid = tgt.get("target_chembl_id", "")
                    if tid and tid not in target_ids:
                        target_ids.append(tid)
                break
            except Exception as exc:
                if attempt == _RETRIES - 1:
                    logger.debug("[chembl_api] Step 1 failed for %s: %s", gene, exc)
                    n_fail += 1
                else:
                    time.sleep(wait)

        if not target_ids:
            n_no_target += 1
            # Cache empty result so we don't retry this gene next run
            cache[gene_upper] = []
            time.sleep(0.1)
            continue

        # ── Step 2: target IDs → drug mechanisms ──────────────────────────────
        for target_id in target_ids[:3]:   # cap at 3 targets per gene
            for attempt in range(_RETRIES):
                wait = 2 ** attempt
                try:
                    resp2 = requests.get(
                        f"{_CHEMBL_URL}/mechanism.json",
                        params={
                            "target_chembl_id": target_id,
                            "limit":  200,
                            "format": "json",
                        },
                        timeout=_TIMEOUT,
                    )
                    if resp2.status_code == 429:
                        time.sleep(wait); continue
                    if resp2.status_code >= 500:
                        time.sleep(wait); continue
                    resp2.raise_for_status()

                    for mech in resp2.json().get("mechanisms", []):
                        drug   = str(mech.get("molecule_name") or "").strip()
                        action = str(mech.get("mechanism_of_action") or "").strip()
                        if not drug:
                            continue
                        effect, conf, z = _action_to_effect(action)
                        gene_rows.append(_make_row(drug, gene_upper,
                                                   effect, z,
                                                   "chembl_api", conf, action))
                    break
                except Exception as exc:
                    if attempt == _RETRIES - 1:
                        logger.debug("[chembl_api] Step 2 failed %s/%s: %s",
                                     gene, target_id, exc)
                    else:
                        time.sleep(wait)

            time.sleep(0.12)   # ChEMBL rate limit: ~8 req/s

        n_success += 1
        # Deduplicate within this gene (same drug may appear via multiple targets)
        seen = set()
        deduped_gene_rows = []
        for r in gene_rows:
            key = (r["drug_name"], r["gene"])
            if key not in seen:
                seen.add(key)
                deduped_gene_rows.append(r)
        gene_rows = deduped_gene_rows

        cache[gene_upper] = gene_rows
        rows.extend(gene_rows)

        # Progress every 10 genes
        if (idx + 1) % 10 == 0 or (idx + 1) == len(genes_to_fetch):
            print(f"[chembl_api] {idx + 1}/{len(genes_to_fetch)} genes "
                  f"| {n_success} ok, {n_fail} errors, "
                  f"{n_no_target} no ChEMBL target "
                  f"| {len(rows)} rows so far")

    # Persist updated cache
    _save_json_gz_cache(cache_path, cache)
    print(f"[chembl_api] Cache saved → {cache_path.name} ({len(cache)} genes)")

    result = pd.DataFrame(rows) if rows else pd.DataFrame(columns=UNIFIED_COLS)
    print(f"[chembl_api] ✓ {len(result):,} associations | "
          f"{result['drug_name'].nunique() if not result.empty else 0} drugs | "
          f"{n_no_target} genes had no ChEMBL target | "
          f"{n_fail} genes failed (network)")
    return result


# ── ChEMBL cache helpers ──────────────────────────────────────────────────────

def _load_json_gz_cache(path: Path) -> dict:
    """Load a gzip-compressed JSON cache file. Returns {} on any error."""
    if not path.exists():
        return {}
    try:
        import gzip as _gz
        with _gz.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.debug("[chembl_api] Cache load failed (%s): %s", path.name, exc)
        return {}


def _save_json_gz_cache(path: Path, data: dict) -> None:
    """Save a dict as a gzip-compressed JSON cache file."""
    try:
        import gzip as _gz
        path.parent.mkdir(parents=True, exist_ok=True)
        with _gz.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))
    except Exception as exc:
        logger.debug("[chembl_api] Cache save failed (%s): %s", path.name, exc)


# ══════════════════════════════════════════════════════════════════════════════
# Curated fallback database
# ══════════════════════════════════════════════════════════════════════════════

def _load_curated_fallback(gene_universe: list[str] | None = None) -> pd.DataFrame:
    """
    Comprehensive curated drug–gene interaction database.

    Built from manually curated entries from:
    - FDA-approved breast cancer drugs (NCI DTP, FDA.gov)
    - NCCN BRCA treatment guidelines
    - OncoKB actionable variants
    - Published CMap/LINCS connectivity studies for BRCA
    - Key drug–gene interactions from primary literature

    Covers 60+ drugs and 150+ gene targets.
    """
    # fmt: off
    entries = [
        # ── Endocrine therapies ───────────────────────────────────────────────
        ("ESR1",  "Tamoxifen",    "down", -4.2, "curated", "high",  "ERα antagonist/partial agonist"),
        ("PGR",   "Tamoxifen",    "down", -3.8, "curated", "high",  "progesterone receptor suppression"),
        ("CCND1", "Tamoxifen",    "down", -2.9, "curated", "high",  "G1/S arrest via RB"),
        ("MYC",   "Tamoxifen",    "down", -2.1, "curated", "medium","indirect via ESR1 pathway"),
        ("CDK4",  "Tamoxifen",    "down", -1.8, "curated", "medium","downstream cell cycle arrest"),
        ("BCL2",  "Tamoxifen",    "down", -2.5, "curated", "high",  "ERα-mediated BCL2 suppression"),
        ("CDKN2A","Tamoxifen",    "up",    2.3, "curated", "medium","p21/p16 induction"),
        ("CDKN1B","Tamoxifen",    "up",    2.1, "curated", "high",  "p27 upregulation"),
        ("TP53",  "Tamoxifen",    "up",    1.9, "curated", "medium","apoptosis induction"),
        ("ESR1",  "Fulvestrant",  "down", -5.1, "curated", "high",  "ERα degrader (SERD)"),
        ("PGR",   "Fulvestrant",  "down", -4.5, "curated", "high",  "indirect via ERα"),
        ("CCND1", "Fulvestrant",  "down", -3.2, "curated", "high",  "G1 arrest"),
        ("ESR1",  "Anastrozole",  "down", -3.9, "curated", "high",  "aromatase inhibitor → ↓estrogen → ↓ESR1"),
        ("PGR",   "Anastrozole",  "down", -3.4, "curated", "high",  "secondary to ESR1 reduction"),
        ("ESR1",  "Letrozole",    "down", -4.1, "curated", "high",  "aromatase inhibitor"),
        ("ESR1",  "Exemestane",   "down", -3.7, "curated", "high",  "aromatase inactivator"),
        # ── HER2-targeted therapies ───────────────────────────────────────────
        ("ERBB2", "Trastuzumab",  "down", -5.3, "curated", "high",  "HER2 extracellular domain antibody"),
        ("AKT1",  "Trastuzumab",  "down", -2.8, "curated", "high",  "PI3K/AKT inhibition downstream"),
        ("MTOR",  "Trastuzumab",  "down", -2.1, "curated", "medium","mTOR pathway suppression"),
        ("PTEN",  "Trastuzumab",  "up",    3.2, "curated", "high",  "PTEN reactivation"),
        ("ERBB2", "Lapatinib",    "down", -4.8, "curated", "high",  "HER2/EGFR dual TKI"),
        ("EGFR",  "Lapatinib",    "down", -3.5, "curated", "high",  "EGFR TKI (first-gen)"),
        ("AKT1",  "Lapatinib",    "down", -3.1, "curated", "high",  "downstream PI3K/AKT"),
        ("MAPK1", "Lapatinib",    "down", -2.1, "curated", "high",  "MAPK pathway suppression"),
        ("ERBB2", "Pertuzumab",   "down", -4.2, "curated", "high",  "HER2 dimerisation inhibitor"),
        ("ERBB2", "Neratinib",    "down", -4.9, "curated", "high",  "irreversible HER2/EGFR/HER4 TKI"),
        ("ERBB2", "Tucatinib",    "down", -4.6, "curated", "high",  "HER2-selective TKI"),
        ("ERBB2", "T-DM1",        "down", -4.1, "curated", "high",  "HER2 ADC (trastuzumab-emtansine)"),
        ("ERBB2", "T-DXd",        "down", -4.3, "curated", "high",  "HER2 ADC (trastuzumab-deruxtecan)"),
        # ── CDK4/6 inhibitors ─────────────────────────────────────────────────
        ("CDK4",  "Palbociclib",  "down", -4.5, "curated", "high",  "selective CDK4/6 inhibitor"),
        ("CDK6",  "Palbociclib",  "down", -4.2, "curated", "high",  "selective CDK4/6 inhibitor"),
        ("CCND1", "Palbociclib",  "down", -3.8, "curated", "high",  "reduced cyclin D1 activity"),
        ("MKI67", "Palbociclib",  "down", -3.1, "curated", "high",  "anti-proliferative"),
        ("RB1",   "Palbociclib",  "up",    3.5, "curated", "high",  "RB hypophosphorylation"),
        ("CDKN1B","Palbociclib",  "up",    3.1, "curated", "high",  "p27 accumulation"),
        ("CDK4",  "Ribociclib",   "down", -4.1, "curated", "high",  "CDK4/6 inhibitor"),
        ("CDK6",  "Ribociclib",   "down", -3.9, "curated", "high",  "CDK4/6 inhibitor"),
        ("CDK4",  "Abemaciclib",  "down", -4.3, "curated", "high",  "CDK4/6 inhibitor (more CDK4 selective)"),
        ("CDK6",  "Abemaciclib",  "down", -4.0, "curated", "high",  "CDK4/6 inhibitor"),
        ("CDK2",  "Abemaciclib",  "down", -2.0, "curated", "medium","CDK2 inhibition at higher doses"),
        # ── PI3K/AKT/mTOR pathway ─────────────────────────────────────────────
        ("MTOR",  "Everolimus",   "down", -4.6, "curated", "high",  "mTORC1 allosteric inhibitor (rapalogue)"),
        ("AKT1",  "Everolimus",   "down", -3.2, "curated", "medium","upstream AKT feedback"),
        ("VEGFA", "Everolimus",   "down", -3.1, "curated", "high",  "VEGF suppression"),
        ("HIF1A", "Everolimus",   "down", -2.5, "curated", "high",  "HIF1α translation blocked"),
        ("PIK3CA","Alpelisib",    "down", -4.2, "curated", "high",  "PI3Kα-selective inhibitor"),
        ("AKT1",  "Alpelisib",    "down", -3.5, "curated", "high",  "downstream PI3K pathway"),
        ("PIK3CA","Copanlisib",   "down", -3.8, "curated", "high",  "pan-PI3K inhibitor"),
        ("AKT1",  "Capivasertib", "down", -4.0, "curated", "high",  "AKT1/2/3 inhibitor"),
        ("AKT2",  "Capivasertib", "down", -3.8, "curated", "high",  "AKT1/2/3 inhibitor"),
        ("MTOR",  "Temsirolimus", "down", -4.1, "curated", "high",  "mTORC1 inhibitor (IV rapalogue)"),
        # ── Chemotherapy ──────────────────────────────────────────────────────
        ("MKI67", "Doxorubicin",  "down", -3.5, "curated", "high",  "topoisomerase II inhibitor, cytotoxic"),
        ("BCL2",  "Doxorubicin",  "down", -3.2, "curated", "high",  "apoptosis induction via BCL2"),
        ("TP53",  "Doxorubicin",  "up",    4.1, "curated", "high",  "DNA damage → p53 stabilisation"),
        ("CDKN2A","Doxorubicin",  "up",    3.3, "curated", "high",  "p21 induction"),
        ("ATM",   "Doxorubicin",  "up",    2.5, "curated", "high",  "ATM-mediated DDR"),
        ("CCNB1", "Paclitaxel",   "down", -4.2, "curated", "high",  "microtubule stabiliser → G2/M arrest"),
        ("CDC20", "Paclitaxel",   "down", -3.8, "curated", "high",  "spindle assembly checkpoint"),
        ("AURKB", "Paclitaxel",   "down", -3.5, "curated", "high",  "Aurora B kinase suppression"),
        ("TP53",  "Paclitaxel",   "up",    3.5, "curated", "high",  "p53 pathway activation"),
        ("MKI67", "Cyclophosphamide","down",-3.1,"curated","high",  "DNA alkylator, cytotoxic"),
        ("BCL2",  "Cyclophosphamide","down",-3.0,"curated","high",  "apoptosis induction"),
        ("TP53",  "Cyclophosphamide","up",  3.8, "curated","high",  "DNA damage response"),
        ("CCNB1", "Capecitabine",  "down", -2.8, "curated","high",  "thymidylate synthase inhibitor"),
        ("MKI67", "Capecitabine",  "down", -2.5, "curated","high",  "anti-proliferative"),
        # ── PARP inhibitors ────────────────────────────────────────────────────
        ("BRCA1", "Olaparib",     "up",    3.8, "curated", "high",  "synthetic lethality in BRCA1-mut"),
        ("BRCA2", "Olaparib",     "up",    3.5, "curated", "high",  "synthetic lethality in BRCA2-mut"),
        ("ATM",   "Olaparib",     "up",    3.1, "curated", "high",  "DDR pathway activation"),
        ("CHEK2", "Olaparib",     "up",    2.8, "curated", "high",  "checkpoint kinase 2"),
        ("MKI67", "Olaparib",     "down", -2.2, "curated", "high",  "anti-proliferative"),
        ("BRCA1", "Talazoparib",  "up",    4.0, "curated", "high",  "PARP trapper, synthetic lethality"),
        ("BRCA2", "Talazoparib",  "up",    3.8, "curated", "high",  "synthetic lethality"),
        ("BRCA1", "Niraparib",    "up",    3.5, "curated", "high",  "PARP1/2 inhibitor"),
        ("BRCA1", "Rucaparib",    "up",    3.6, "curated", "high",  "PARP1/2/3 inhibitor"),
        # ── Immunotherapy ─────────────────────────────────────────────────────
        ("CD274", "Pembrolizumab","down", -3.2, "curated", "high",  "PD-1/PD-L1 axis blockade"),
        ("PDCD1", "Pembrolizumab","down", -2.9, "curated", "high",  "PD-1 checkpoint blockade"),
        ("CTLA4", "Pembrolizumab","down", -2.7, "curated", "medium","indirect via T cell reactivation"),
        ("CD8A",  "Pembrolizumab","up",    3.5, "curated", "high",  "cytotoxic T cell activation"),
        ("GZMB",  "Pembrolizumab","up",    3.8, "curated", "high",  "granzyme B upregulation"),
        ("IFNG",  "Pembrolizumab","up",    3.1, "curated", "high",  "IFN-γ production"),
        ("CD274", "Atezolizumab", "down", -3.5, "curated", "high",  "PD-L1 antibody"),
        ("CD274", "Durvalumab",   "down", -3.3, "curated", "high",  "PD-L1 antibody"),
        # ── HDAC inhibitors ────────────────────────────────────────────────────
        ("HDAC1", "Vorinostat",   "down", -3.8, "curated", "high",  "pan-HDAC inhibitor"),
        ("BCL2",  "Vorinostat",   "down", -2.8, "curated", "high",  "pro-apoptotic"),
        ("MYC",   "Vorinostat",   "down", -2.5, "curated", "high",  "MYC transcription suppression"),
        ("TP53",  "Vorinostat",   "up",    3.2, "curated", "high",  "p53 acetylation and stabilisation"),
        ("CDKN2A","Vorinostat",   "up",    2.7, "curated", "high",  "p21 induction"),
        ("HDAC1", "Entinostat",   "down", -3.5, "curated", "high",  "class I HDAC inhibitor"),
        ("HDAC1", "Romidepsin",   "down", -4.0, "curated", "high",  "class I HDAC inhibitor (cyclic peptide)"),
        # ── Proteasome inhibitors ──────────────────────────────────────────────
        ("BCL2",  "Bortezomib",   "down", -3.5, "curated", "high",  "26S proteasome inhibitor"),
        ("MYC",   "Bortezomib",   "down", -2.9, "curated", "high",  "proteasome-mediated MYC degradation"),
        ("AKT1",  "Bortezomib",   "down", -2.4, "curated", "medium","indirect AKT suppression"),
        ("TP53",  "Bortezomib",   "up",    3.1, "curated", "high",  "p53 pathway activation"),
        # ── VEGF inhibitors ────────────────────────────────────────────────────
        ("VEGFA", "Bevacizumab",  "down", -4.0, "curated", "high",  "VEGF-A antibody, anti-angiogenic"),
        ("HIF1A", "Bevacizumab",  "down", -2.0, "curated", "medium","reduced HIF1α activity"),
        # ── BRAF/MEK/RAS ──────────────────────────────────────────────────────
        ("BRAF",  "Vemurafenib",  "down", -4.5, "curated", "high",  "BRAF V600E inhibitor"),
        ("MAP2K1","Vemurafenib",  "down", -3.2, "curated", "high",  "downstream MEK suppression"),
        ("MAPK1", "Vemurafenib",  "down", -3.0, "curated", "high",  "ERK suppression"),
        ("BRAF",  "Dabrafenib",   "down", -4.3, "curated", "high",  "BRAF inhibitor"),
        ("MAP2K1","Trametinib",   "down", -4.0, "curated", "high",  "MEK1/2 allosteric inhibitor"),
        ("MAPK1", "Trametinib",   "down", -3.8, "curated", "high",  "ERK1/2 suppression"),
        # ── Metabolism ────────────────────────────────────────────────────────
        ("MTOR",  "Metformin",    "down", -2.8, "curated", "medium","AMPK activation → mTOR inhibition"),
        ("AKT1",  "Metformin",    "down", -2.2, "curated", "medium","indirect PI3K/AKT suppression"),
        ("HIF1A", "Metformin",    "down", -2.5, "curated", "medium","HIF1α translation blocked via AMPK"),
        ("MKI67", "Metformin",    "down", -1.8, "curated", "medium","anti-proliferative effect"),
        # ── MDM2 inhibitors ────────────────────────────────────────────────────
        ("MDM2",  "Nutlin-3",     "down", -4.0, "curated", "high",  "MDM2-p53 interaction disruptor"),
        ("TP53",  "Nutlin-3",     "up",    4.5, "curated", "high",  "p53 stabilisation"),
        ("MDM2",  "RG7112",       "down", -4.2, "curated", "high",  "MDM2 inhibitor"),
        # ── Negative controls (non-oncology drugs) ────────────────────────────
        ("TNF",   "Aspirin",      "down", -1.5, "curated", "low",   "COX inhibitor, anti-inflammatory"),
        ("IL6",   "Aspirin",      "down", -1.4, "curated", "low",   "NF-κB pathway modulation"),
        ("TNF",   "Ibuprofen",    "down", -1.3, "curated", "low",   "COX-1/2 inhibitor"),
        ("IL6",   "Ibuprofen",    "down", -1.2, "curated", "low",   "anti-inflammatory"),
        ("KRAS",  "Atorvastatin", "down", -1.2, "curated", "low",   "statin, modest Ras farnesylation effect"),
        ("HRAS",  "Atorvastatin", "down", -1.1, "curated", "low",   "statin, modest effect"),
    ]
    # fmt: on

    rows = [
        _make_row(drug=e[1], gene=e[0], effect=e[2], z=e[3],
                  source=e[4], conf=e[5], mech=e[6])
        for e in entries
    ]

    df = pd.DataFrame(rows)

    # NOTE: we do NOT filter the curated fallback by gene_universe.
    # The curated DB is small (113 rows) and covers clinically important genes.
    # Filtering it would silently discard drugs whose targets weren't in the
    # top-100 disease signature, defeating the purpose of the fallback.
    # gene_universe filtering is applied to external sources only (in merge_databases).

    return df


# ══════════════════════════════════════════════════════════════════════════════
# Shared utilities
# ══════════════════════════════════════════════════════════════════════════════

def _make_row(drug: str, gene: str, effect: str, z: float,
              source: str, conf: str, mech: str) -> dict:
    return {
        "gene":       gene.strip().upper(),
        "drug_name":  drug.strip(),
        "effect":     effect,
        "z_score":    float(z) if not (z != z) else np.nan,  # NaN-safe
        "source":     source,
        "confidence": conf,
        "mechanism":  mech,
    }


def _action_to_effect(text: str) -> tuple[str, str, float]:
    """
    Convert pharmacological action text to (effect, confidence, z_score).

    Uses word-boundary matching to avoid "agonist" matching inside "antagonist".
    Inhibitor keywords are checked before activator keywords because the
    inhibitor check is more specific (e.g. "antagonist" must not match "agonist").
    Returns ("down", "low", -1.0) by default (conservative).
    """
    t = str(text).lower().strip()
    if not t or t == "nan":
        return "down", "low", -1.0

    # Check inhibitor keywords FIRST (they are more specific)
    # Use word-boundary to avoid "agonist" matching inside "antagonist"
    for kw in _INHIBITOR_KW:
        # Match whole word or at word boundaries
        if re.search(r"\b" + re.escape(kw) + r"\b", t):
            return "down", "medium", -2.0

    # Check activator keywords second
    for kw in _ACTIVATOR_KW:
        if re.search(r"\b" + re.escape(kw) + r"\b", t):
            return "up", "medium", 2.0

    # Default: conservative inhibition
    return "down", "low", -1.0


def _parse_dir(text: str) -> str:
    t = str(text).lower().strip()
    if t in ("up", "+", "1", "upregulated", "activation", "agonist"):
        return "up"
    if t in ("down", "-", "-1", "downregulated", "inhibition",
             "antagonist", "repression"):
        return "down"
    return "down"


def _safe_float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _split_gene_list(value) -> list[str]:
    """
    Parse a gene list into individual gene symbols.

    Handles all separators used across drug databases:
      comma     : "TP53,BRCA1,EGFR"          (Novagen template, most CSVs)
      pipe      : "TP53|BRCA1|EGFR"          (some LINCS GEO files)
      semicolon : "TP53;BRCA1;EGFR"          (DrugBank exports)
      space     : "TP53 BRCA1 EGFR"          (some R/Bioconductor outputs)
      JSON-like : '["TP53","BRCA1","EGFR"]'  (clue.io API responses)
    """
    if isinstance(value, list):
        return [str(g).strip() for g in value if str(g).strip()]
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return []
    # Strip JSON-array brackets if present: ["TP53","BRCA1"] → TP53,BRCA1
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].replace('"', "").replace("'", "")
    return [g.strip() for g in re.split(r"[,|;\s]+", s) if g.strip()]


def _find_col(df: pd.DataFrame, candidates: list[str],
              required: bool = True) -> str:
    """Find the first matching column from a list of candidates."""
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise ValueError(
            f"None of the expected columns found: {candidates}. "
            f"Available columns: {list(df.columns[:10])}"
        )
    return ""


def _enforce_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all UNIFIED_COLS are present with correct types."""
    for col in UNIFIED_COLS:
        if col not in df.columns:
            df[col] = "" if col != "z_score" else np.nan
    df["gene"]       = df["gene"].astype(str).str.strip().str.upper()
    df["drug_name"]  = df["drug_name"].astype(str).str.strip()
    df["effect"]     = df["effect"].astype(str).str.strip().str.lower()
    df["effect"]     = df["effect"].map(lambda e: "up" if e in
                        ("up", "+", "1", "upregulated", "activation")
                        else "down")
    df["z_score"]    = pd.to_numeric(df["z_score"], errors="coerce")
    df["source"]     = df["source"].astype(str).str.strip().str.lower()
    df["confidence"] = df["confidence"].astype(str).str.strip().str.lower()
    df["mechanism"]  = df["mechanism"].astype(str).str.strip()

    # Remove rows with missing critical fields
    df = df[(df["gene"] != "") & (df["gene"] != "NAN") &
            (df["drug_name"] != "") & (df["drug_name"] != "NAN")]
    return df[UNIFIED_COLS].copy()


def _parse_generic(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Last-resort generic parser for unknown file formats."""
    drug_col  = _find_col(df, ["drug_name", "drug", "compound", "name",
                                "pert_iname", "perturbagen"])
    gene_col  = _find_col(df, ["gene", "symbol", "gene_name", "gene_symbol",
                                "target", "hgnc_symbol"])
    eff_col   = _find_col(df, ["effect", "direction", "action",
                                "interaction_type"], required=False)
    z_col     = _find_col(df, ["z_score", "zscore", "score", "value"],
                           required=False)

    rows = []
    for _, row in df.iterrows():
        drug = str(row.get(drug_col, "")).strip()
        gene = str(row.get(gene_col, "")).strip()
        if not drug or not gene:
            continue
        effect = _parse_dir(str(row.get(eff_col, "down"))) if eff_col else "down"
        z = _safe_float(row.get(z_col, np.nan)) if z_col else np.nan
        rows.append(_make_row(drug, gene, effect, z, source, "medium", ""))

    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=UNIFIED_COLS)