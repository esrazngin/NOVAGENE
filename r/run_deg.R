#!/usr/bin/env Rscript
# =============================================================================
# run_deg.R
# Novagen — Production-grade Differential Expression Analysis
# =============================================================================
#
# Supports three analysis engines selectable via --method:
#
#   deseq2       (DEFAULT) DESeq2 — gold standard for raw RNA-seq counts.
#                Negative binomial model, shrinkage estimators, lfcShrink.
#                Use when input is integer raw counts.
#
#   edger        edgeR (quasi-likelihood F-test) — also for raw counts.
#                Faster than DESeq2; good for very small sample sizes.
#                Uses TMM normalisation + glmQLFit.
#
#   limma_trend  limma-trend — for log-normalised or microarray-like data.
#                Uses voom-style mean-variance trend correction.
#                Use when input is already CPM/TPM/log-normalised.
#
# Usage
# -----
#   Rscript run_deg.R \
#     --counts   path/to/expression_matrix.csv \
#     --metadata path/to/metadata.csv \
#     --output   path/to/deg_results.csv \
#     --method   deseq2 \
#     --ref      normal \
#     --contrast tumor \
#     --fdr      0.05
#
# Input formats
# -------------
#   expression_matrix.csv : gene (rownames) × sample (colnames) integer counts
#   metadata.csv          : columns [sample_id, sample_type]
#
# Output
# ------
#   deg_results.csv with columns:
#     gene, log2FoldChange, pvalue, padj, mean_tumor, mean_normal,
#     baseMean (or equivalent), stat, method
# =============================================================================

suppressPackageStartupMessages({
  library(optparse)
})

# ── CLI argument definitions ──────────────────────────────────────────────────

option_list <- list(
  make_option(c("--counts"),
    type    = "character",
    default = NULL,
    help    = "Path to expression matrix CSV (genes × samples) [required]"),

  make_option(c("--metadata"),
    type    = "character",
    default = NULL,
    help    = "Path to metadata CSV (sample_id, sample_type) [required]"),

  make_option(c("--output"),
    type    = "character",
    default = "deg_results.csv",
    help    = "Output CSV path [default: deg_results.csv]"),

  make_option(c("--method"),
    type    = "character",
    default = "deseq2",
    help    = "Analysis method: deseq2 | edger | limma_trend [default: deseq2]"),

  make_option(c("--ref"),
    type    = "character",
    default = "normal",
    help    = "Reference group in sample_type column [default: normal]"),

  make_option(c("--contrast"),
    type    = "character",
    default = "tumor",
    help    = "Contrast group in sample_type column [default: tumor]"),

  make_option(c("--fdr"),
    type    = "double",
    default = 0.05,
    help    = "FDR threshold to report in log [default: 0.05]"),

  make_option(c("--min-count"),
    type    = "integer",
    default = 10L,
    help    = "Minimum total count for pre-filtering [default: 10]"),

  make_option(c("--lfc-shrink"),
    action  = "store_true",
    default = TRUE,
    help    = "Apply lfcShrink (DESeq2 only) [default: TRUE]")
)

opt <- parse_args(OptionParser(
  option_list  = option_list,
  prog         = "run_deg.R",
  description  = "Novagen flexible differential expression analysis"
))


# ── Input validation ──────────────────────────────────────────────────────────

stop_if_null <- function(val, name) {
  if (is.null(val) || val == "") {
    stop(sprintf("[run_deg.R] ERROR: --%s is required.", name), call. = FALSE)
  }
}

stop_if_null(opt$counts,   "counts")
stop_if_null(opt$metadata, "metadata")

valid_methods <- c("deseq2", "edger", "limma_trend")
method <- tolower(trimws(opt$method))
if (!method %in% valid_methods) {
  stop(sprintf(
    "[run_deg.R] ERROR: Unknown method '%s'. Choose from: %s",
    method, paste(valid_methods, collapse = " | ")
  ), call. = FALSE)
}


# ── Logging helper ─────────────────────────────────────────────────────────────

log_msg <- function(...) {
  cat(sprintf("[run_deg.R] %s\n", paste0(...)))
}


# ── Load & validate data ──────────────────────────────────────────────────────

log_msg("Loading data ...")
log_msg("  Counts   : ", opt$counts)
log_msg("  Metadata : ", opt$metadata)
log_msg("  Method   : ", toupper(method))

counts_raw <- read.csv(opt$counts, row.names = 1, check.names = FALSE)
meta_raw   <- read.csv(opt$metadata,               check.names = FALSE)

# Align samples — only keep intersection
common_samples <- intersect(colnames(counts_raw), meta_raw$sample_id)
if (length(common_samples) == 0) {
  stop("[run_deg.R] ERROR: No common sample IDs between count matrix and metadata.",
       call. = FALSE)
}
if (length(common_samples) < ncol(counts_raw)) {
  log_msg(sprintf("  WARNING: %d sample(s) in matrix not in metadata — dropped.",
                  ncol(counts_raw) - length(common_samples)))
}

counts <- counts_raw[, common_samples, drop = FALSE]
meta   <- meta_raw[meta_raw$sample_id %in% common_samples, ]
meta   <- meta[match(common_samples, meta$sample_id), ]  # same order as counts

# Validate groups
if (!opt$ref      %in% meta$sample_type) stop(sprintf("[run_deg.R] ERROR: ref group '%s' not found in sample_type.", opt$ref), call. = FALSE)
if (!opt$contrast %in% meta$sample_type) stop(sprintf("[run_deg.R] ERROR: contrast group '%s' not found in sample_type.", opt$contrast), call. = FALSE)

n_ref      <- sum(meta$sample_type == opt$ref)
n_contrast <- sum(meta$sample_type == opt$contrast)
n_genes    <- nrow(counts)

log_msg(sprintf("  Samples  : %d %s (ref) + %d %s (contrast)",
                n_ref, opt$ref, n_contrast, opt$contrast))
log_msg(sprintf("  Genes    : %d (before filtering)", n_genes))

# Pre-filter low-count genes (all methods benefit from this)
keep        <- rowSums(counts) >= opt[["min-count"]]
counts      <- counts[keep, , drop = FALSE]
n_kept      <- sum(keep)
log_msg(sprintf("  Filtered : %d genes kept (rowSum >= %d)", n_kept, opt[["min-count"]]))

# Force integer matrix (required by DESeq2 and edgeR)
counts_int <- round(as.matrix(counts))
storage.mode(counts_int) <- "integer"

# Condition factor — reference level set explicitly
condition <- factor(meta$sample_type,
                    levels = c(opt$ref, opt$contrast))


# =============================================================================
# METHOD DISPATCH — switch on analysis engine
# =============================================================================

results_df <- switch(method,

  # ── DESeq2 ─────────────────────────────────────────────────────────────────
  "deseq2" = {
    suppressPackageStartupMessages(library(DESeq2))
    log_msg("Running DESeq2 ...")

    col_data <- data.frame(
      condition = condition,
      row.names = colnames(counts_int)
    )

    dds <- DESeqDataSetFromMatrix(
      countData = counts_int,
      colData   = col_data,
      design    = ~ condition
    )

    # DESeq() runs: estimateSizeFactors → estimateDispersions → nbinomWaldTest
    dds <- DESeq(dds, quiet = TRUE)

    # LFC shrinkage (ashr) — reduces noise on low-count genes
    contrast_name <- resultsNames(dds)
    # resultsNames gives e.g. "condition_tumor_vs_normal"
    coef_name <- contrast_name[grep(opt$contrast, contrast_name)]

    if (opt[["lfc-shrink"]] && length(coef_name) == 1) {
      log_msg("  Applying lfcShrink (ashr) ...")
      suppressPackageStartupMessages(library(ashr))
      res <- lfcShrink(dds, coef = coef_name, type = "ashr", quiet = TRUE)
    } else {
      res <- results(dds,
                     contrast  = c("condition", opt$contrast, opt$ref),
                     alpha     = opt$fdr)
    }

    res_df <- as.data.frame(res)

    # Compute per-group means from normalised counts
    norm_counts   <- counts(dds, normalized = TRUE)
    idx_ref       <- meta$sample_type == opt$ref
    idx_contrast  <- meta$sample_type == opt$contrast
    mean_ref      <- rowMeans(norm_counts[, idx_ref,      drop = FALSE])
    mean_contrast <- rowMeans(norm_counts[, idx_contrast, drop = FALSE])

    data.frame(
      gene           = rownames(res_df),
      log2FoldChange = res_df$log2FoldChange,
      pvalue         = res_df$pvalue,
      padj           = res_df$padj,
      mean_tumor     = mean_contrast,
      mean_normal    = mean_ref,
      baseMean       = res_df$baseMean,
      stat           = res_df$stat,
      method         = "DESeq2",
      stringsAsFactors = FALSE
    )
  },

  # ── edgeR ───────────────────────────────────────────────────────────────────
  "edger" = {
    suppressPackageStartupMessages(library(edgeR))
    log_msg("Running edgeR (quasi-likelihood F-test) ...")

    y <- DGEList(counts = counts_int, group = condition)

    # TMM normalisation
    y <- calcNormFactors(y, method = "TMM")

    # Design matrix
    design <- model.matrix(~ condition)

    # Estimate dispersions: common → trended → tagwise
    y <- estimateDisp(y, design, robust = TRUE)

    # Quasi-likelihood F-test (more robust than LRT for small n)
    fit  <- glmQLFit(y, design, robust = TRUE)
    qlf  <- glmQLFTest(fit, coef = ncol(design))  # last coef = contrast group
    res  <- topTags(qlf, n = Inf, sort.by = "none")$table

    # Normalised CPM for group means
    cpms          <- cpm(y, normalized.lib.sizes = TRUE, log = FALSE)
    idx_ref       <- meta$sample_type == opt$ref
    idx_contrast  <- meta$sample_type == opt$contrast
    mean_ref      <- rowMeans(cpms[, idx_ref,      drop = FALSE])
    mean_contrast <- rowMeans(cpms[, idx_contrast, drop = FALSE])

    data.frame(
      gene           = rownames(res),
      log2FoldChange = res$logFC,
      pvalue         = res$PValue,
      padj           = res$FDR,
      mean_tumor     = mean_contrast[rownames(res)],
      mean_normal    = mean_ref[rownames(res)],
      baseMean       = rowMeans(cpms[rownames(res), , drop = FALSE]),
      stat           = res$F,
      method         = "edgeR",
      stringsAsFactors = FALSE
    )
  },

  # ── limma-trend ─────────────────────────────────────────────────────────────
  "limma_trend" = {
    suppressPackageStartupMessages({
      library(limma)
      library(edgeR)   # for cpm() and calcNormFactors()
    })
    log_msg("Running limma-trend (log-CPM + mean-variance trend) ...")

    # TMM normalise then log2-CPM transform
    y        <- DGEList(counts = counts_int, group = condition)
    y        <- calcNormFactors(y, method = "TMM")
    log_cpm  <- cpm(y, log = TRUE, prior.count = 2)

    design   <- model.matrix(~ condition)

    # Fit with trend = TRUE (equivalent to limma-trend)
    fit      <- lmFit(log_cpm, design)
    fit      <- eBayes(fit, trend = TRUE, robust = TRUE)
    res      <- topTable(fit, coef = ncol(design), number = Inf, sort.by = "none")

    idx_ref       <- meta$sample_type == opt$ref
    idx_contrast  <- meta$sample_type == opt$contrast
    mean_ref      <- rowMeans(log_cpm[, idx_ref,      drop = FALSE])
    mean_contrast <- rowMeans(log_cpm[, idx_contrast, drop = FALSE])

    data.frame(
      gene           = rownames(res),
      log2FoldChange = res$logFC,
      pvalue         = res$P.Value,
      padj           = res$adj.P.Val,
      mean_tumor     = mean_contrast[rownames(res)],
      mean_normal    = mean_ref[rownames(res)],
      baseMean       = rowMeans(log_cpm[rownames(res), , drop = FALSE]),
      stat           = res$t,
      method         = "limma_trend",
      stringsAsFactors = FALSE
    )
  }
)


# ── Post-process results ──────────────────────────────────────────────────────

# Replace NA padj with 1.0 (unadjusted genes, e.g. outliers flagged by DESeq2)
results_df$padj[is.na(results_df$padj)]   <- 1.0
results_df$pvalue[is.na(results_df$pvalue)] <- 1.0

# Sort by log2FoldChange descending (consistent with Python pipeline expectation)
results_df <- results_df[order(results_df$log2FoldChange, decreasing = TRUE), ]
rownames(results_df) <- NULL


# ── Write output ──────────────────────────────────────────────────────────────

out_dir <- dirname(opt$output)
if (nchar(out_dir) > 0 && out_dir != ".") dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

write.csv(results_df, file = opt$output, row.names = FALSE, quote = FALSE)

# Summary stats
n_sig <- sum(results_df$padj < opt$fdr, na.rm = TRUE)
n_up  <- sum(results_df$padj < opt$fdr & results_df$log2FoldChange > 0, na.rm = TRUE)
n_dn  <- sum(results_df$padj < opt$fdr & results_df$log2FoldChange < 0, na.rm = TRUE)

log_msg(sprintf("Done. Results written to: %s", opt$output))
log_msg(sprintf("  Total genes tested : %d", nrow(results_df)))
log_msg(sprintf("  Significant (FDR < %.2f) : %d  [%d up, %d down]",
                opt$fdr, n_sig, n_up, n_dn))