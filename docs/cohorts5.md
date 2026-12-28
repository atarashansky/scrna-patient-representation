<!-- Fifth pass, 2026-12-26 night, written by an agent while converting. Running log: updated after every decision. Counts come from files opened here; nothing is from memory. -->
# Patient-level scRNA-seq outcome cohorts, fifth pass (search and conversion)

Bar for this pass: 20+ patients, 8+ per class, per-patient label in a public file, raw integer counts, readable without R.
Uniform rules: one sample per patient (rule fixed without the label), samples under 50 cells dropped, 2,000 cells per sample (seed 0),
duplicate gene symbols summed, inclusion decided per sample and never per cell.

How to rebuild: h5ad cohorts use `python3 -P prep/h5ad_cohort5.py prep/configs/<cohort>.json` (add `--dry` to print the sample table and the
batch x label tables without reading the matrix); the others have their own `prep/<cohort>.py`. Downloads of this pass: `prep/queue_downloads6.sh`
(log `raw/queue6.log`) and later queue files named below.

Note on `audit_prep.py <cohort>`: it rewrites `results/audit_prep.csv` with only the cohorts named on the command line. During this pass
the previous rows were put back after each run and the new row appended, so the file keeps every cohort.

## 1. Candidates examined

| Accession / file | Paper | Disease | Label | Patients per class | Tissue | Timing | Decision | Reason |
|---|---|---|---|---|---|---|---|---|
| Zenodo 14007626 (`raw/taurus/taurus.h5ad`, already on disk) | Thomas 2024, Nat Immunol, doi:10.1038/s41590-024-01994-8 | Crohn's disease, ulcerative colitis; adalimumab | Remission vs non-remission | 16 / 20 | Gut biopsy | Pre-treatment | **Converted** `ibd_taurus_thomas_2024` | Batch 1 is 1 / 7; see section 2 |
| GEO GSE207422 (on disk) | Hu 2023 (PMID 36869384, from cohorts.md) | NSCLC, neoadjuvant anti-PD-1 + chemo | MPR / pCR vs NMPR | 15 scRNA patients in `GSE207422_NSCLC_scRNAseq_metadata.xlsx` (3 pre-treatment, 12 post) | Tumour | Mixed | Rejected | 15 patients, below 20 |
| GEO GSE243572 (on disk) | Kim 2024, Nat Med (from cohorts2.md) | HCC, regorafenib + nivolumab | Long vs short PFS | not derivable | PBMC | Baseline and day 15 | Rejected | Libraries are pools of four patients (`filelist.txt`: only GEX `raw_feature_bc_matrix.h5` and TCR files); no cell-to-patient table is deposited, so patients would have to be demultiplexed here |
| GEO GSE161195 (on disk) | Cohen 2021 (from cohorts.md) | Myeloma | none in open files | - | Marrow plasma cells | - | Rejected | `GSE161195_metadata_s.txt.gz` has plate and well columns only; no response column |
| CELLxGENE `zatzman_osimertinib.h5ad`, `li_lbcl_atlas.h5ad`, `ra_progression.h5ad`, `kidney_injury.h5ad`, `reichart_heart.h5ad` (on disk) | see cohorts.md, cohorts2.md | - | - | - | - | - | Not converted | No outcome column (osimertinib: treatment state only; LBCL atlas: diagnosis only; RA: `subject.progressionGroup` is 58 = all at-risk and early-RA subjects vs 31 = all controls, so it is the disease group, not conversion); kidney and heart are disease vs control and were left for last |

## 2. Converted cohorts

### ibd_taurus_thomas_2024

- Source: Zenodo 14007626, `TAURUS_raw_counts_annotated_final.h5ad` (12.7 GB, on disk since 2026-12-25). Paper read at Europe PMC (PMC11519010).
- 36 patients (16 Crohn's, 20 ulcerative colitis), one pre-treatment gut biopsy each; remission 16, non-remission 20; 71,013 cells.
- Label: obs `Remission_status` (Remission = 1, Non_Remission = 0; 2 patients `Not_avail` and 3 healthy donors dropped). Criteria in the paper's Methods.
- Timing: obs `Treatment` = Pre; patients were biologic-naive and about to start adalimumab.
- One biopsy per patient by fixed site priority (rectum, sigmoid, descending, ascending, terminal ileum), then most cells; 27 of 36 are rectal.
- Caveats: `Batch_1` (the only 10x v3 batch) holds 1 remission and 7 non-remission patients; remission rate differs by disease (CD 10 / 6, UC 6 / 14).
- Overlap check: no cohort in `docs/COHORTS.md` comes from this study; the IMID atlas (`imid_jimenez_gracia_2026`) is PBMC from a different centre.
- Audit: integer counts, no duplicate symbols, median 3,504 UMIs per cell, smallest sample 1,013 cells.
