#!/usr/bin/env python3
"""
Download raw LINCS files from GEO.

Usage:
    python scripts/download_lincs_raw.py
    python scripts/download_lincs_raw.py --phase1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = ROOT / "data" / "drug_databases" / "lincs_raw"

PHASE2_FILES = {
    "GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz",
    "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz",
    "GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz",
    "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz",
    "GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz",
}

PHASE1_FILES = {
    "GSE92742_Broad_LINCS_Level5_COMPZ.MODZ_n473647x12328.gctx.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_Level5_COMPZ.MODZ_n473647x12328.gctx.gz",
    "GSE92742_Broad_LINCS_sig_info.txt.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_sig_info.txt.gz",
    "GSE92742_Broad_LINCS_gene_info.txt.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_gene_info.txt.gz",
    "GSE92742_Broad_LINCS_pert_info.txt.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_pert_info.txt.gz",
    "GSE92742_Broad_LINCS_cell_info.txt.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_cell_info.txt.gz",
}

def download_file(url: str, out_path: Path) -> None:
    if out_path.exists():
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[skip] {out_path.name} already exists ({size_mb:.1f} MB)")
        return

    print(f"[download] {out_path.name}")
    with requests.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with open(out_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = 100 * downloaded / total
                    print(f"  {downloaded / (1024*1024):8.1f} / {total / (1024*1024):8.1f} MB  ({pct:5.1f}%)", end="\r")
                else:
                    print(f"  {downloaded / (1024*1024):8.1f} MB", end="\r")

    print()
    print(f"[done] {out_path}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Download raw LINCS GEO files")
    parser.add_argument(
        "--phase1",
        action="store_true",
        help="Also download GSE92742 (Phase I) files; much larger",
    )
    args = parser.parse_args()

    files = dict(PHASE2_FILES)
    if args.phase1:
        files.update(PHASE1_FILES)

    print(f"Target directory: {OUT_DIR}")
    for name, url in files.items():
        download_file(url, OUT_DIR / name)

    print("\nFinished.")
    print("Next step: convert these raw LINCS files into a flat lincs_signatures.csv for Novagen.")

if __name__ == "__main__":
    main()
