#!/usr/bin/env Rscript
# =============================================================================
# install_r_packages.R
# Novagen — R dependency installer
#
# Installs all packages required by run_deg.R.
# Safe to re-run: skips packages that are already installed.
#
# Usage
# -----
#   Rscript install_r_packages.R
#   Rscript install_r_packages.R --repos https://cloud.r-project.org
# =============================================================================

# ── Parse optional --repos argument ──────────────────────────────────────────
args  <- commandArgs(trailingOnly = TRUE)
repos <- "https://cloud.r-project.org"
for (i in seq_along(args)) {
  if (args[i] == "--repos" && i < length(args)) {
    repos <- args[i + 1]
  }
}

cat("=============================================================\n")
cat("  Novagen — R Package Installer\n")
cat("=============================================================\n\n")
cat(sprintf("CRAN mirror : %s\n\n", repos))

# ── Helper ────────────────────────────────────────────────────────────────────

install_if_missing <- function(pkg, source = "CRAN", bioc_ver = NULL) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    cat(sprintf("  Installing %-30s [%s] ...\n", pkg, source))
    if (source == "Bioconductor") {
      BiocManager::install(pkg, ask = FALSE, update = FALSE, version = bioc_ver)
    } else {
      install.packages(pkg, repos = repos, quiet = TRUE)
    }
    if (requireNamespace(pkg, quietly = TRUE)) {
      cat(sprintf("  ✓  %-30s installed OK\n", pkg))
    } else {
      cat(sprintf("  ✗  %-30s FAILED — check errors above\n", pkg))
    }
  } else {
    ver <- tryCatch(
      as.character(packageVersion(pkg)),
      error = function(e) "?"
    )
    cat(sprintf("  ✓  %-30s already installed (v%s)\n", pkg, ver))
  }
}


# ── Step 1: CRAN base packages ────────────────────────────────────────────────
cat("── Step 1: CRAN packages ────────────────────────────────────\n")
cran_pkgs <- c(
  "optparse",   # CLI argument parsing used by run_deg.R
  "remotes"     # useful for future GitHub installs
)
for (pkg in cran_pkgs) install_if_missing(pkg, source = "CRAN")
cat("\n")


# ── Step 2: BiocManager ───────────────────────────────────────────────────────
cat("── Step 2: BiocManager ──────────────────────────────────────\n")
install_if_missing("BiocManager", source = "CRAN")

# Print current Bioconductor version
bioc_ver <- tryCatch(BiocManager::version(), error = function(e) "unknown")
cat(sprintf("  Bioconductor version: %s\n\n", bioc_ver))


# ── Step 3: Bioconductor packages ─────────────────────────────────────────────
cat("── Step 3: Bioconductor packages ────────────────────────────\n")
bioc_pkgs <- c(
  "DESeq2",    # Gold standard: negative binomial model for raw counts
  "edgeR",     # Quasi-likelihood F-test, also for raw counts
  "limma",     # Linear models; limma-trend for log-normalised data
  "ashr"       # Adaptive shrinkage (used by DESeq2 lfcShrink)
)
for (pkg in bioc_pkgs) install_if_missing(pkg, source = "Bioconductor")
cat("\n")


# ── Step 4: Verify all imports work ───────────────────────────────────────────
cat("── Step 4: Verification ─────────────────────────────────────\n")
all_pkgs <- c(cran_pkgs, "BiocManager", bioc_pkgs)
all_ok   <- TRUE

for (pkg in all_pkgs) {
  ok <- requireNamespace(pkg, quietly = TRUE)
  if (ok) {
    ver <- tryCatch(as.character(packageVersion(pkg)), error = function(e) "?")
    cat(sprintf("  ✓  %-20s v%s\n", pkg, ver))
  } else {
    cat(sprintf("  ✗  %-20s NOT AVAILABLE\n", pkg))
    all_ok <- FALSE
  }
}

cat("\n")
if (all_ok) {
  cat("=============================================================\n")
  cat("  All packages installed and verified. Ready to run.\n")
  cat("=============================================================\n")
} else {
  cat("=============================================================\n")
  cat("  WARNING: Some packages failed. Check output above.\n")
  cat("=============================================================\n")
  quit(status = 1)
}