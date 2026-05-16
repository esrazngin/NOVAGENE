# Novagen — RNA-seq Drug Repurposing Pipeline

A portfolio-scale computational biology project demonstrating an end-to-end
RNA-seq drug repurposing workflow built in Python and R.

> **Portfolio note:** Novagen is a research-grade engineering project, not a
> clinical decision tool. All outputs are exploratory and hypothesis-generating.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Pipeline Architecture](#3-pipeline-architecture)
4. [Methods](#4-methods)
5. [Validation and Debugging](#5-validation-and-debugging)
6. [Real Dataset Findings](#6-real-dataset-findings)
7. [Key Strengths](#7-key-strengths)
8. [Limitations](#8-limitations)
9. [Example Commands](#9-example-commands)
10. [Why This Project Matters](#10-why-this-project-matters)

---

## 1. Project Overview

Novagen takes an RNA-seq count matrix and sample metadata as input and produces
a ranked list of candidate drugs whose transcriptomic effects may reverse the
observed disease signature.

The pipeline runs locally and integrates:

- differential gene expression analysis
- ENSG to HGNC gene ID mapping
- LINCS L1000 drug signatures
- DGIdb drug-gene interactions
- GSEA-like reversal scoring
- optional LLM-based interpretation with safe fallback behavior

**Stack:** Python · R · pandas · NumPy · SciPy  
**Input:** count matrix + metadata CSV  
**Output:** ranked drug candidates, DEG results, audit summaries, optional LLM summary

---

## 2. Problem Statement

A common transcriptomic drug repurposing strategy is to identify compounds whose
gene-expression effects oppose a disease signature. This requires:

1. a disease signature from differential expression
2. a drug-response reference database
3. a scoring method that measures reversal rather than simple overlap

Many public tools provide only part of this workflow or rely heavily on hosted
services. Novagen implements the full local pipeline with explicit validation,
debugging, and result-auditing steps.

---

## 3. Pipeline Architecture

```text
count matrix + metadata
        │
        ▼
data loading
        │
        ▼
gene ID mapping (ENSG → HGNC)
        │
        ▼
dataset diagnostics
        │
        ▼
DEG method selection
        │
        ▼
differential expression (edgeR / DESeq2 / limma / NB-GLM)
        │
        ▼
disease signature extraction
        │
        ▼
drug database integration (LINCS + DGIdb + curated)
        │
        ▼
drug reversal scoring (wCS + NES / reversal_score)
        │
        ▼
confidence tiering + source attribution
        │
        ▼
optional LLM interpretation / rule-based fallback
