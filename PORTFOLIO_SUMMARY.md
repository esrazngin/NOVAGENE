# Novagen — Portfolio Summary

**RNA-seq Drug Repurposing Pipeline · Python · R · Computational Biology**

---

## What Novagen does

Novagen is an end-to-end transcriptomics-based drug repurposing pipeline. It
takes an RNA-seq count matrix and sample metadata, identifies disease
differential expression, maps genes to HGNC symbols, integrates drug-response
databases, and produces a ranked list of candidate compounds whose
transcriptomic effects may reverse the disease signature.

This is a **portfolio project** built to demonstrate computational biology,
bioinformatics engineering, statistical debugging, and scientific software
design. It is **not** a clinical decision tool, and all outputs are
**exploratory** rather than therapeutic recommendations.

---

## Technical stack

| Layer | Technologies |
|---|---|
| Languages | Python, R |
| DEG analysis | edgeR, DESeq2, limma-trend, custom Python NB-GLM |
| Gene ID mapping | MyGene.info, Ensembl REST, bundled reference mapping |
| Drug databases | LINCS L1000, DGIdb, curated fallback |
| Scoring | Weighted Connectivity Score, GSEA-like NES, BH FDR |
| Scientific output | confidence tiers, source attribution, forensic audit |
| Optional AI layer | Gemini / Anthropic / OpenAI with rule-based fallback |

---

## What was built from scratch

- A modular multi-step pipeline from RNA-seq counts to ranked drug candidates
- A custom Python NB-GLM fallback for DEG analysis
- GSEA-like reversal scoring and connectivity-based drug ranking
- ENSG → HGNC resolution logic integrated into the DEG workflow
- Drug database merging across LINCS, DGIdb, and curated sources
- Confidence-tier labeling for ranked candidates
- A forensic audit layer to explain **why** specific top hits rank highly
- LLM interpretation with graceful fallback when API access is unavailable

---

## Debugging and validation work

A major part of this project was not just building the pipeline, but debugging
it rigorously.

Key issues identified and fixed during development included:

- **Gene ID propagation into the R DEG step**  
  ENSG→HGNC mapping was initially applied only in memory; the R step still read
  the unmapped file from disk. This was fixed by writing a temporary mapped
  matrix before the R subprocess call.

- **LINCS duplicate-gene inflation**  
  Raw LINCS signatures contained repeated `(signature × gene)` rows, inflating
  overlap and scoring. Deduplication was added before scoring so each gene
  contributes once.

- **Confidence-tier inconsistency under permutation testing**  
  A bug in the sentinel logic caused some drugs to be labeled `STRONG` even
  when permutation-based significance was not actually supporting that label.
  This was traced, reproduced, and fixed.

- **Top-hit audit consistency**  
  The audit script was corrected so it uses the real DEG output and stays
  aligned with the actual Novagen pipeline rather than an inconsistent fallback path.

This project therefore demonstrates not just implementation, but
**validation-driven development** and **root-cause debugging of scientific code**.

---

## Real dataset findings

Novagen was run successfully end-to-end on a real local RNA-seq dataset.

The final forensic audit showed:

- the top-ranked drugs were **strongly LINCS-dominated**
- after applying a stricter minimum-overlap threshold, top hits were **no longer primarily driven by low-overlap artifacts**
- DGIdb and curated sources contributed relatively little additional support at the chosen threshold
- the overall reversal signal remained **modest**, so results should be interpreted as **exploratory candidate rankings**

This is an important outcome scientifically: the pipeline is technically
working, but the biological strength of the results remains dataset-dependent.

---

## What this project demonstrates

This project shows that I can:

- build a non-trivial computational biology pipeline from scratch
- combine Python and R in a practical scientific workflow
- work with real RNA-seq data and drug-response resources
- debug statistical and bioinformatics issues using evidence rather than guesswork
- validate ranking behavior and investigate failure modes
- present exploratory scientific results honestly rather than overclaiming

---

## Recommended demo command

```bash
python Novagen.py --auto-deg --no-llm --n-permutations 0 --min-overlap 10 --deg-output results/final_deg.csv
