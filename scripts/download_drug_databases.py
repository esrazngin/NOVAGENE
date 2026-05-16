#!/usr/bin/env python3
"""
download_drug_databases.py
==========================
Novagen helper — Drug Database Download Guide and Auto-Downloader

Usage
-----
    python scripts/download_drug_databases.py           # show instructions + status
    python scripts/download_drug_databases.py --check   # check which files exist
    python scripts/download_drug_databases.py --dgidb   # auto-download DGIdb
    python scripts/download_drug_databases.py --lincs-template  # create LINCS template
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE   = Path(__file__).resolve().parent
_ROOT   = _HERE.parent
_DB_DIR = _ROOT / "data" / "drug_databases"

EXPECTED_FILES = {
    "dgidb": {
        "filename":      "dgidb_interactions.tsv",
        "description":   "DGIdb drug–gene interactions (~6–20 MB, free, public)",
        "download_url":  "https://dgidb.org/data/monthly_tsvs/interactions.tsv",
        "manual_url":    "https://dgidb.org/downloads",
        "auto_download": True,
        "notes": [
            "Click 'Interactions' on the downloads page.",
            "Save as: data/drug_databases/dgidb_interactions.tsv",
        ],
    },
    "lincs": {
        "filename":      "lincs_signatures.csv",
        "description":   "LINCS L1000 drug perturbation signatures",
        "download_url":  None,
        "manual_url":    "https://clue.io/releases/data-dashboard",
        "auto_download": False,
        "notes": [
            "Requires free registration at clue.io.",
            "Download 'MODZ scores' level-5 data → export to CSV.",
            "Required columns: pert_iname, up_genes, dn_genes",
            "  OR:             pert_iname, pr_gene_symbol, z_score",
            "Run --lincs-template to create a pre-filled example.",
        ],
    },
    "drugbank": {
        "filename":      "drugbank_targets.csv",
        "description":   "DrugBank drug–target database (requires free account)",
        "download_url":  None,
        "manual_url":    "https://go.drugbank.com/releases/latest",
        "auto_download": False,
        "notes": [
            "Register for free at drugbank.ca.",
            "Download 'Drug Target Identifiers' CSV.",
            "Rename to: drugbank_targets.csv",
            "Place in:  data/drug_databases/",
        ],
    },
    "pharmgkb": {
        "filename":      "pharmgkb_relationships.tsv",
        "description":   "PharmGKB gene–drug relationships (free download)",
        "download_url":  "https://api.pharmgkb.org/v1/download/file/data/relationships.zip",
        "manual_url":    "https://www.pharmgkb.org/downloads",
        "auto_download": False,
        "notes": [
            "Download relationships.zip from pharmgkb.org/downloads.",
            "Extract relationships.tsv from inside the ZIP.",
            "Rename to: pharmgkb_relationships.tsv",
            "Place in:  data/drug_databases/",
        ],
    },
}


def show_instructions() -> None:
    sep = "═" * 70
    print(f"\n{sep}")
    print("  NOVAGEN — Drug Database Setup Guide")
    print(sep)
    print(f"\n  Target directory: {_DB_DIR}\n")

    for name, info in EXPECTED_FILES.items():
        path   = _DB_DIR / info["filename"]
        status = "✓ PRESENT" if path.exists() else "✗ MISSING"
        print(f"  [{status}]  {name.upper()}  —  {info['description']}")
        print(f"    File : {info['filename']}")
        print(f"    URL  : {info['manual_url']}")
        if info["auto_download"]:
            print(f"    Auto : python scripts/download_drug_databases.py --dgidb")
        for note in info["notes"]:
            print(f"    Note : {note}")
        print()

    print("  ChEMBL is fetched automatically via REST API — no file needed.")
    print("  The pipeline works with only the curated fallback, but more sources")
    print("  = more drugs scored = more meaningful candidates.")
    print(f"\n{sep}\n")


def check_status() -> None:
    _DB_DIR.mkdir(parents=True, exist_ok=True)
    present, missing = [], []
    for name, info in EXPECTED_FILES.items():
        path = _DB_DIR / info["filename"]
        if path.exists():
            size_kb = path.stat().st_size // 1024
            present.append(f"  ✓  {name:<12}  {info['filename']}  ({size_kb:,} KB)")
        else:
            missing.append(f"  ✗  {name:<12}  {info['filename']}")

    print(f"\nDirectory: {_DB_DIR}")
    if present:
        print(f"\nPresent ({len(present)}):")
        print("\n".join(present))
    if missing:
        print(f"\nMissing ({len(missing)}):")
        print("\n".join(missing))
    print()


def _is_html(content: bytes) -> bool:
    """Return True if the content looks like an HTML page rather than TSV data."""
    head = content[:512].lstrip()
    return (
        head.startswith(b"<!") or
        head.lower().startswith(b"<html") or
        b"<html" in head[:300].lower()
    )


def _validate_tsv_header(content: bytes) -> tuple[bool, str]:
    """
    Check that the first non-empty line looks like a DGIdb TSV header.

    A valid DGIdb interactions file must contain at least gene_name and
    drug_name (or drug_claim_name) in the header, separated by tabs.

    Returns (is_valid, message).
    """
    # Decode first 2 KB to extract the header line
    try:
        text = content[:2048].decode("utf-8", errors="replace")
    except Exception:
        return False, "Cannot decode file as UTF-8"

    # Find first non-empty line
    header_line = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            header_line = stripped
            break

    if not header_line:
        return False, "File appears to be empty"

    cols = [c.strip().lower() for c in header_line.split("\t")]

    # Must be tab-separated with at least 3 columns
    if len(cols) < 3:
        return False, (
            f"Header has only {len(cols)} tab-separated column(s). "
            f"Expected a TSV with at least gene_name, drug_name, interaction_type. "
            f"First line: {header_line[:120]!r}"
        )

    # Must contain gene identifier and drug identifier columns
    has_gene = any(c in cols for c in ("gene_name", "gene", "gene_claim_name"))
    has_drug = any(c in cols for c in ("drug_name", "drug_claim_name", "drug"))
    has_itype = any(c in cols for c in (
        "interaction_type", "interaction_types", "interaction_score"
    ))

    if not has_gene:
        return False, (
            f"Missing gene column (expected 'gene_name'). "
            f"Found columns: {cols[:8]}"
        )
    if not has_drug:
        return False, (
            f"Missing drug column (expected 'drug_name'). "
            f"Found columns: {cols[:8]}"
        )
    if not has_itype:
        return False, (
            f"Missing interaction column (expected 'interaction_type' or 'interaction_score'). "
            f"Found columns: {cols[:8]}"
        )

    return True, f"Header OK — {len(cols)} columns: {cols[:6]}"


def download_dgidb() -> None:
    """
    Download the real DGIdb interactions TSV file to data/drug_databases/.

    Tries multiple known DGIdb download URLs in order, with correct HTTP
    headers. Validates that the response is a real TSV (not an HTML redirect).
    Deletes any previously invalid file before writing. Never leaves a bad
    file in place.
    """
    out_path = _DB_DIR / "dgidb_interactions.tsv"
    _DB_DIR.mkdir(parents=True, exist_ok=True)

    try:
        import requests
    except ImportError:
        print("[dgidb] ERROR: install requests first:  pip install requests")
        sys.exit(1)

    # ── Candidate URLs ────────────────────────────────────────────────────────
    # DGIdb serves its monthly TSV dumps from a stable path. We try multiple
    # forms because the URL has changed across DGIdb versions.
    CANDIDATE_URLS = [
        # Current DGIdb v5 monthly TSV dump (most likely to work)
        "https://dgidb.org/data/monthly_tsvs/interactions.tsv",
        # Alternate path used in some DGIdb releases
        "https://dgidb.org/data/interactions.tsv",
        # GraphQL-exported bulk download (v5 API)
        "https://dgidb.org/api/v2/interactions.tsv",
    ]

    # HTTP headers that tell the server we want the raw file, not a web page.
    # Without Accept: text/tab-separated-values, some servers return HTML.
    HEADERS = {
        "Accept":          "text/tab-separated-values, text/plain, */*",
        "Accept-Encoding": "identity",          # disable gzip so we see raw bytes
        "User-Agent":      (
            "Mozilla/5.0 (compatible; Novagen/0.7; "
            "+https://github.com/novagen-pipeline)"
        ),
    }

    # ── Remove existing invalid file before attempting download ───────────────
    if out_path.exists():
        existing_bytes = out_path.read_bytes()
        if _is_html(existing_bytes):
            print(f"[dgidb] Existing file is HTML (invalid). Deleting it.")
            out_path.unlink()
        else:
            size_kb = out_path.stat().st_size // 1024
            print(f"[dgidb] File already present and appears valid: "
                  f"{out_path.name} ({size_kb:,} KB)")
            print("[dgidb] Delete it manually to force re-download.")
            return

    # ── Try each URL ──────────────────────────────────────────────────────────
    last_error = ""
    for url in CANDIDATE_URLS:
        print(f"\n[dgidb] Trying: {url}")

        # ── Phase 1: send HEAD request to check availability ──────────────────
        try:
            head_resp = requests.head(url, headers=HEADERS, timeout=15,
                                      allow_redirects=True)
            content_type = head_resp.headers.get("Content-Type", "")
            if "html" in content_type.lower():
                print(f"[dgidb]   HEAD response Content-Type is HTML ({content_type})")
                print(f"[dgidb]   Skipping this URL.")
                last_error = f"Content-Type was HTML at {url}"
                continue
        except Exception as exc:
            print(f"[dgidb]   HEAD request failed: {exc} — trying GET anyway")

        # ── Phase 2: GET the file ─────────────────────────────────────────────
        print("[dgidb]   Downloading (may take 1–3 minutes, ~6–20 MB)…")
        try:
            resp = requests.get(
                url,
                headers  = HEADERS,
                timeout  = (15, 180),   # (connect timeout, read timeout)
                stream   = True,
            )
            resp.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            print(f"[dgidb]   HTTP {exc.response.status_code}: {exc}")
            last_error = str(exc)
            continue
        except Exception as exc:
            print(f"[dgidb]   Request failed: {exc}")
            last_error = str(exc)
            continue

        # ── Phase 3: Stream to a temp file, checking for HTML as we go ───────
        import tempfile
        tmp_path = out_path.with_suffix(".tmp")
        try:
            total_bytes = 0
            first_chunk = b""
            with open(tmp_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 16):  # 64 KB
                    if not chunk:
                        continue
                    # Check the very first chunk for HTML before writing more
                    if not first_chunk:
                        first_chunk = chunk
                        if _is_html(first_chunk):
                            break           # abort this URL
                    fh.write(chunk)
                    total_bytes += len(chunk)
                    if total_bytes % (4 << 20) == 0:   # progress every 4 MB
                        print(f"[dgidb]   {total_bytes // (1 << 20)} MB…")
        except Exception as exc:
            print(f"[dgidb]   Stream error: {exc}")
            if tmp_path.exists():
                tmp_path.unlink()
            last_error = str(exc)
            continue

        # ── Phase 4: Validate the downloaded content ──────────────────────────
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            print(f"[dgidb]   Download produced an empty file.")
            last_error = "empty file"
            continue

        raw = tmp_path.read_bytes()

        if _is_html(raw):
            print(f"[dgidb]   ✗ Response is an HTML page, not a TSV file.")
            print(f"[dgidb]   First 200 chars: {raw[:200].decode('utf-8', errors='replace')!r}")
            tmp_path.unlink()
            last_error = f"HTML response from {url}"
            continue

        is_valid, msg = _validate_tsv_header(raw)
        if not is_valid:
            print(f"[dgidb]   ✗ TSV header validation failed: {msg}")
            tmp_path.unlink()
            last_error = msg
            continue

        # ── Phase 5: Commit the file ──────────────────────────────────────────
        tmp_path.rename(out_path)
        size_kb = out_path.stat().st_size // 1024

        print(f"\n[dgidb] ✓ SUCCESS")
        print(f"[dgidb]   Saved : {out_path}")
        print(f"[dgidb]   Size  : {size_kb:,} KB")
        print(f"[dgidb]   Header: {msg}")
        print(f"[dgidb]   Next  : python novagen.py --auto-deg")
        return

    # ── All URLs failed ───────────────────────────────────────────────────────
    print(f"\n[dgidb] ✗ All download attempts failed.")
    print(f"[dgidb]   Last error: {last_error}")
    print(f"[dgidb]")
    print(f"[dgidb]   Manual download instructions:")
    print(f"[dgidb]   1. Open https://dgidb.org/downloads in your browser")
    print(f"[dgidb]   2. Right-click 'Interactions TSV' → 'Save link as…'")
    print(f"[dgidb]      (Do NOT just click — that may open a web page)")
    print(f"[dgidb]   3. Save as:  {out_path}")
    print(f"[dgidb]   4. Verify:   python scripts/download_drug_databases.py --check")
    sys.exit(1)


def create_lincs_template() -> None:
    out_path = _DB_DIR / "lincs_signatures_TEMPLATE.csv"
    _DB_DIR.mkdir(parents=True, exist_ok=True)

    content = (
        "# Novagen LINCS-compatible format\n"
        "# Columns:\n"
        "#   pert_iname : drug / perturbagen name\n"
        "#   up_genes   : comma-separated HGNC symbols upregulated by this drug\n"
        "#   dn_genes   : comma-separated HGNC symbols downregulated by this drug\n"
        "#\n"
        "# Populate with real LINCS Level-5 data from clue.io or GEO GSE92742.\n"
        "# Rename to lincs_signatures.csv when ready.\n"
        "#\n"
        "pert_iname,up_genes,dn_genes\n"
        'Tamoxifen,"CDKN1B,PTEN,RB1","ESR1,CCND1,MYC,BCL2"\n'
        'Lapatinib,"PTEN,RB1,CDKN1B","ERBB2,AKT1,MAPK1,MYC"\n'
        'Paclitaxel,"TP53,CDKN2A,ATM","CCNB1,CDC20,AURKB,MKI67"\n'
        'Palbociclib,"RB1,CDKN1B,CDKN2A","CDK4,CDK6,CCND1,MKI67"\n'
        'Olaparib,"BRCA1,BRCA2,ATM,CHEK2","MKI67,CDK4,BCL2"\n'
        'Vorinostat,"TP53,CDKN2A,CDKN1B","HDAC1,BCL2,MYC,CCND1"\n'
        'Trastuzumab,"PTEN,CDKN1B","ERBB2,AKT1,MTOR,GRB7"\n'
        'Everolimus,"PTEN,HIF1A","MTOR,AKT1,VEGFA,MYC"\n'
    )
    out_path.write_text(content, encoding="utf-8")
    print(f"[lincs] Template → {out_path}")
    print("[lincs] Fill with real data, rename to lincs_signatures.csv")


def main() -> None:
    p = argparse.ArgumentParser(description="Novagen drug database helper")
    p.add_argument("--check",          action="store_true")
    p.add_argument("--dgidb",          action="store_true")
    p.add_argument("--lincs-template", action="store_true")
    args = p.parse_args()

    if args.check:
        check_status()
    elif args.dgidb:
        download_dgidb()
    elif args.lincs_template:
        create_lincs_template()
    else:
        show_instructions()
        check_status()


if __name__ == "__main__":
    main()