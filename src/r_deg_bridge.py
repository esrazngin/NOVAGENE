"""
r_deg_bridge.py
===============
Python bridge that invokes the R DEG analysis script (run_deg.R) as a
subprocess and loads the results back into the Novagen Python pipeline.

Architecture
------------
  Python pipeline
      │
      ├─ r_deg_bridge.run_r_deg()
      │       │
      │       ├─ validate R + packages are available
      │       ├─ subprocess.run("Rscript run_deg.R --method deseq2 ...")
      │       │       │
      │       │       └─ writes deg_results.csv
      │       │
      │       └─ load_deg_results()  →  normalise column names
      │
      └─ returns pd.DataFrame in the same format as
         differential_expression.run_differential_expression()
         so ALL downstream modules are completely unchanged.

Column mapping (R output → Python internal names)
--------------------------------------------------
  R column        Python column
  ──────────────  ──────────────
  gene            gene
  log2FoldChange  log2fc
  pvalue          p_value
  padj            p_adj
  mean_tumor      mean_tumor
  mean_normal     mean_normal
  baseMean        baseMean       (kept as extra info)
  stat            t_stat
  method          deg_method     (kept as extra info)

The returned DataFrame is drop-in compatible with the output of
differential_expression.run_differential_expression().
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ── Constants ─────────────────────────────────────────────────────────────────

# Path to run_deg.R relative to this file (src/ → ../r/run_deg.R)
_R_SCRIPT = Path(__file__).parent.parent / "r" / "run_deg.R"

VALID_METHODS = ("deseq2", "edger", "limma_trend")
DEFAULT_METHOD = "deseq2"


# ── Custom exceptions ─────────────────────────────────────────────────────────

class RNotFoundError(RuntimeError):
    """Raised when Rscript is not on PATH."""

class RScriptError(RuntimeError):
    """Raised when the R script exits with a non-zero status."""

class RPackageMissingError(RuntimeError):
    """Raised when a required R package is not installed."""


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

def run_r_deg(
    counts_path:   str | Path,
    metadata_path: str | Path,
    output_path:   str | Path,
    method:        str  = DEFAULT_METHOD,
    ref:           str  = "normal",
    contrast:      str  = "tumor",
    fdr:           float = 0.05,
    min_count:     int   = 10,
    lfc_shrink:    bool  = True,
    r_script_path: str | Path | None = None,
    timeout:       int  = 600,
) -> pd.DataFrame:
    """
    Run the R DEG analysis and return results as a pandas DataFrame.

    The returned DataFrame is column-compatible with the output of
    differential_expression.run_differential_expression(), so no downstream
    code needs to change.

    Parameters
    ----------
    counts_path   : path to expression_matrix.csv
    metadata_path : path to metadata.csv
    output_path   : where to write deg_results.csv (can be a temp file)
    method        : "deseq2" | "edger" | "limma_trend"
    ref           : reference group label in metadata (default: "normal")
    contrast      : contrast group label in metadata (default: "tumor")
    fdr           : FDR threshold for log reporting (default: 0.05)
    min_count     : minimum rowSum count filter applied in R (default: 10)
    lfc_shrink    : apply lfcShrink in DESeq2 (default: True)
    r_script_path : override path to run_deg.R (uses default if None)
    timeout       : subprocess timeout in seconds (default: 600)

    Returns
    -------
    pd.DataFrame — same schema as differential_expression output
    """
    method = method.lower().strip()
    if method not in VALID_METHODS:
        raise ValueError(
            f"Unknown DEG method '{method}'. "
            f"Choose from: {VALID_METHODS}"
        )

    counts_path   = Path(counts_path)
    metadata_path = Path(metadata_path)
    output_path   = Path(output_path)
    script_path   = Path(r_script_path) if r_script_path else _R_SCRIPT

    # ── Pre-flight checks ─────────────────────────────────────────────────────
    _check_rscript()
    _check_r_script_exists(script_path)
    _check_input_files(counts_path, metadata_path)
    _check_r_packages(method)

    # ── Build Rscript command ─────────────────────────────────────────────────
    cmd = _build_command(
        script_path   = script_path,
        counts_path   = counts_path,
        metadata_path = metadata_path,
        output_path   = output_path,
        method        = method,
        ref           = ref,
        contrast      = contrast,
        fdr           = fdr,
        min_count     = min_count,
        lfc_shrink    = lfc_shrink,
    )

    print(f"[r_bridge] Method   : {method.upper()}")
    print(f"[r_bridge] Command  : {' '.join(str(c) for c in cmd)}")

    # ── Execute R ─────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    _execute_r(cmd, timeout=timeout)
    elapsed = time.perf_counter() - t0
    print(f"[r_bridge] R script completed in {elapsed:.1f}s")

    # ── Load & normalise results ──────────────────────────────────────────────
    return load_deg_results(output_path)


def load_deg_results(csv_path: str | Path) -> pd.DataFrame:
    """
    Load a deg_results.csv written by run_deg.R and normalise column names
    to match the Python pipeline's internal schema.

    Can also be called directly to reload a previously computed result.

    Parameters
    ----------
    csv_path : path to deg_results.csv

    Returns
    -------
    pd.DataFrame with columns:
        gene, log2fc, p_value, p_adj, mean_tumor, mean_normal,
        neg_log10_p, t_stat, baseMean, deg_method
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"DEG results file not found: {csv_path}\n"
            "The R script may have failed — check stderr output above."
        )

    df = pd.read_csv(csv_path)

    # ── Column rename: R names → Python internal names ────────────────────────
    rename_map = {
        "log2FoldChange": "log2fc",
        "pvalue":         "p_value",
        "padj":           "p_adj",
        "stat":           "t_stat",
        "method":         "deg_method",
    }
    df = df.rename(columns=rename_map)

    # ── Fill NA values defensively ────────────────────────────────────────────
    df["p_value"]  = df["p_value"].fillna(1.0)
    df["p_adj"]    = df["p_adj"].fillna(1.0)
    df["log2fc"]   = df["log2fc"].fillna(0.0)
    df["t_stat"]   = df.get("t_stat", pd.Series(0.0, index=df.index)).fillna(0.0)

    # ── Derived column ────────────────────────────────────────────────────────
    df["neg_log10_p"] = -np.log10(df["p_value"].clip(lower=1e-300))

    # ── Sort descending by log2fc — consistent with Python DE output ──────────
    df = df.sort_values("log2fc", ascending=False).reset_index(drop=True)

    # ── Report ────────────────────────────────────────────────────────────────
    method_label = df["deg_method"].iloc[0] if "deg_method" in df.columns else "unknown"
    n_sig = (df["p_adj"] < 0.05).sum()
    print(f"[r_bridge] Loaded {len(df)} genes from {csv_path.name} "
          f"[method={method_label}]")
    print(f"[r_bridge] {n_sig} genes pass FDR < 0.05")

    return df


# ══════════════════════════════════════════════════════════════════════════════
# Pre-flight helpers
# ══════════════════════════════════════════════════════════════════════════════

def _check_rscript() -> None:
    """Verify Rscript is on PATH."""
    if shutil.which("Rscript") is None:
        raise RNotFoundError(
            "Rscript not found on PATH.\n"
            "Install R from https://cran.r-project.org/ then re-run.\n"
            "  macOS:   brew install r\n"
            "  Ubuntu:  sudo apt-get install r-base\n"
            "  Windows: download from https://cran.r-project.org/bin/windows/base/"
        )


def _check_r_script_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"R script not found at: {path}\n"
            "Expected location: novagen/r/run_deg.R"
        )


def _check_input_files(*paths: Path) -> None:
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Input file not found: {p}")


def _check_r_packages(method: str) -> None:
    """
    Quick R one-liner to check required packages are installed.
    Raises RPackageMissingError with install instructions if any are missing.
    """
    # Packages required per method
    method_pkgs = {
        "deseq2":      ["DESeq2", "ashr", "optparse"],
        "edger":       ["edgeR", "optparse"],
        "limma_trend": ["limma", "edgeR", "optparse"],
    }
    pkgs = method_pkgs.get(method, ["optparse"])

    check_code = (
        "missing <- Filter(function(p) !requireNamespace(p, quietly=TRUE), "
        f"c({', '.join(repr(p) for p in pkgs)})); "
        "if (length(missing) > 0) { "
        "cat('MISSING:', paste(missing, collapse=', '), '\\n'); "
        "quit(status=1) }"
    )

    result = subprocess.run(
        ["Rscript", "--vanilla", "-e", check_code],
        capture_output=True,
        text=True,
        timeout=30,
    )

    if result.returncode != 0:
        missing_line = result.stdout.strip()
        missing_pkgs = missing_line.replace("MISSING:", "").strip() if missing_line else "unknown"
        raise RPackageMissingError(
            f"Required R packages are not installed: {missing_pkgs}\n"
            f"Fix: Rscript r/install_r_packages.R\n"
            f"Or in R console:\n"
            f"  install.packages('BiocManager')\n"
            f"  BiocManager::install(c('DESeq2', 'edgeR', 'limma', 'ashr'))\n"
            f"  install.packages('optparse')"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Command builder + executor
# ══════════════════════════════════════════════════════════════════════════════

def _build_command(
    script_path:   Path,
    counts_path:   Path,
    metadata_path: Path,
    output_path:   Path,
    method:        str,
    ref:           str,
    contrast:      str,
    fdr:           float,
    min_count:     int,
    lfc_shrink:    bool,
) -> list[str]:
    cmd = [
        "Rscript", "--vanilla",
        str(script_path),
        "--counts",   str(counts_path),
        "--metadata", str(metadata_path),
        "--output",   str(output_path),
        "--method",   method,
        "--ref",      ref,
        "--contrast", contrast,
        "--fdr",      str(fdr),
        "--min-count", str(min_count),
    ]
    if lfc_shrink:
        cmd.append("--lfc-shrink")
    return cmd


def _execute_r(cmd: list[str], timeout: int) -> None:
    """Run Rscript subprocess, stream stdout/stderr, raise on failure."""
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,   # merge stderr → stdout for clean log
            text=True,
            bufsize=1,
        )

        # Stream output line-by-line so the user sees progress in real time
        output_lines = []
        for line in process.stdout:  # type: ignore[union-attr]
            stripped = line.rstrip()
            print(f"[R] {stripped}")
            output_lines.append(stripped)

        process.wait(timeout=timeout)

        if process.returncode != 0:
            raise RScriptError(
                f"R script exited with code {process.returncode}.\n"
                f"Last lines of R output:\n"
                + "\n".join(f"  {l}" for l in output_lines[-20:])
            )

    except subprocess.TimeoutExpired:
        process.kill()  # type: ignore[union-attr]
        raise RScriptError(
            f"R script timed out after {timeout}s. "
            "DESeq2 can be slow on large datasets — increase timeout if needed."
        )


# ══════════════════════════════════════════════════════════════════════════════
# Convenience: R availability check (for verify_env.py integration)
# ══════════════════════════════════════════════════════════════════════════════

def check_r_environment(method: str = "deseq2") -> dict[str, bool | str]:
    """
    Non-raising check of the R environment. Returns a status dict.

    Used by verify_env.py and the --check-r flag in main.py.
    """
    status: dict[str, bool | str] = {
        "rscript_found":    False,
        "r_version":        "",
        "packages_ok":      False,
        "r_script_exists":  _R_SCRIPT.exists(),
        "error":            "",
    }

    # Check Rscript
    rscript = shutil.which("Rscript")
    if not rscript:
        status["error"] = "Rscript not found on PATH"
        return status
    status["rscript_found"] = True

    # Get R version
    try:
        ver_result = subprocess.run(
            ["Rscript", "--version"],
            capture_output=True, text=True, timeout=10
        )
        # R version string appears on stderr
        ver_line = (ver_result.stderr or ver_result.stdout or "").strip()
        status["r_version"] = ver_line.split("\n")[0]
    except Exception:
        pass

    # Check packages
    try:
        _check_r_packages(method)
        status["packages_ok"] = True
    except RPackageMissingError as exc:
        status["error"] = str(exc).split("\n")[0]

    return status