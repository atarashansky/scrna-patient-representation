<!-- Literature and repository check by a research agent, 2026-12-24. Entries marked 'not confirmed' or 'from memory' are unverified. -->
# Patient-level scRNA-seq outcome cohorts: verification report

I verified most of the list against GEO records, GEO file listings, the CELLxGENE and Zenodo APIs and paper data-availability statements. Where a per-patient label was confirmed, it was in GEO sample fields or in the curated ICB resource's own table. No h5ad or metadata table was opened (no data files downloaded), so label locations inside files are flagged as unconfirmed throughout.

## Corrections to your candidate list

- **Cohen 2021 is not GSE161801.** GSE161801 is the refractory-myeloma study with PMID 34845188 (Tirier et al., from memory), 20 patients. Cohen 2021 (KYDAR trial, 41 patients) is GSE161195.
- **Jerby-Arnon 2018 (GSE115978)** has no responder/non-responder label. The label is untreated versus post-ICI resistant, so it is weak for response prediction.
- **Martin 2019 (GSE134809)**: the anti-TNF association was made in separate bulk cohorts (n=441), not per scRNA patient. Drop it for drug response.
- **Zhang 2022 ovarian (GSE165897)**: 11 patients, only pre/post-chemotherapy labels in GEO. Too small and has no response label in the repository.
- **Perez 2022 lupus**: GSE174188 has no supplementary files and points to dbGaP, but the processed h5ad is open on CELLxGENE.
- **Caushi 2021**: GEO holds 16 patients (110 samples), each with MPR / non-MPR in the sample fields.
- **Krishna 2021 and Bi 2021** are small (about 6 to 8 patients each) and awkward to download.

## Drug-response cohorts, ranked

Sizes are as shown on GEO, CELLxGENE or Zenodo. All are open access unless flagged.

| # | Cohort (DOI) | Disease / treatment | Outcome label and where it lives | Patients / samples / cells | Tissue, tech | Processed download (size) | Annotations |
|---|---|---|---|---|---|---|---|
| 1 | Gondal 2025 curated ICB resource (10.1038/s41597-025-04381-6) | 8 ICB studies, 9 cancer types: Bassez, Yost, Pozniak, Bi, Jerby-Arnon, Tirosh, Alvarez-Breckenridge, Ma | R/NR or E/NE per patient, curated in the paper's Table 1; obs column names not inspected | 223 patients per paper; h5ad has 167 donors, 355,941 cells | Tumour; 10x and Smart-seq2 | `https://datasets.cellxgene.cziscience.com/c1d02236-6709-4feb-b7d6-30e2a203e8d1.h5ad` (3.06 GB); per-study RDS on Zenodo 10.5281/zenodo.14511579 (1.3 to 14.6 GB each, CC-BY-4.0) | Yes |
| 2 | Liu 2025, Cell (10.1016/j.cell.2025.03.018) | NSCLC, neoadjuvant anti-PD-1 + chemo | Major pathological response (MPR); not in GEO sample fields, presumably in the metadata CSV (not confirmed) | 234 patients / 243 GEO samples; cell count not confirmed | Post-treatment tumour, immune cells only; 10x | GSE243013: `GSE243013_NSCLC_immune_scRNA_counts.mtx.gz` (6.6 GB), `..._metadata.csv.gz` (39 MB), barcodes (6.4 MB), genes (112 KB) | Yes (metadata) |
| 3 | Li 2023, Cancer Cell (10.1016/j.ccell.2023.08.015) | LBCL, axi-cel CAR-T infusion products | 3-month PET/CT responder vs non-responder (per abstract); obs column not confirmed | 59 donors / 417,167 cells | Infusion product; 10x 5' | `https://datasets.cellxgene.cziscience.com/d4ef92c4-19e6-468e-925f-52943000e482.h5ad` (5.44 GB) | Yes |
| 4 | Thomas 2024, TAURUS (10.1038/s41590-024-01994-8) | Crohn's / UC, adalimumab | Remission vs non-remission; location in h5ad not confirmed | 41 subjects / 216 biopsies / about 1M cells | Gut biopsies, pre and post; 10x (not confirmed) | Zenodo 10.5281/zenodo.14007626: `TAURUS_raw_counts_annotated_final.h5ad` (12.7 GB), CC-BY-4.0 | Yes |
| 5 | Sade-Feldman 2018 (PMID 30388456) | Melanoma, anti-PD-1 / CTLA-4 | Responder / Non-responder per sample, in GEO sample fields and the patient-ID file | 48 samples (32 patients from memory) / 16,291 cells | Tumour CD45+; Smart-seq2 | GSE120575: `..._TPM_GEO.txt.gz` (121 MB), `..._patient_ID_single_cells.txt.gz` (81 KB). TPM only, no counts | Clusters in paper supplement only |
| 6 | Liu 2022 (PMID 35121991) | NSCLC, anti-PD-1 + chemo | Responsive / non-responsive; GEO sample fields give only pre/on-treatment, so the label must come from the metadata TSV or paper (not confirmed) | 36 patients / 47 samples | Tumour, T cells only; 10x | GSE179994: `..._all.Tcell.rawCounts.rds.gz` (421 MB), `..._Tcell.metadata.tsv.gz` (914 KB) | Yes |
| 7 | Bassez 2021 (10.1038/s41591-021-01323-8) | Breast, anti-PD-1 | T-cell expansion E / NE (a surrogate, not clinical response) | 29 + 11 patients, paired pre/on | Tumour; 10x | Included in #1. Author site `biokey.lambrechtslab.org` returned 403 to me; raw data on EGA EGAS00001004809 is **controlled access** | Yes |
| 8 | Haradhvala 2022 (10.1038/s41591-022-01959-0) | LBCL, axi-cel / tisa-cel | Response is not in GEO sample fields; paper supplement (not confirmed) | 32 patients / 109 GEO samples | PBMC + infusion product; 10x | GSE197268: `GSE197268_RAW.tar` (3.0 GB), per-sample files | Not confirmed |
| 9 | Luoma 2022 (10.1016/j.cell.2022.06.018) | Oral cancer, neoadjuvant anti-PD-1 ± CTLA-4 | Pathological response; not in GEO sample fields | 30 patients / 204 GEO samples (incl. TCR and bulk) | Tumour + PBMC; 10x | GSE200996: `RAW.tar` (1.5 GB) plus 8 metadata text files (0.3 to 3.5 MB) | Yes |
| 10 | Cohen 2021 (10.1038/s41591-021-01232-w) | Relapsed/refractory myeloma, DARA-KRD | Response not in GEO fields (only refractory vs relapse cohort and time point); paper supplement | 41 patients / 213 GEO samples | Bone-marrow plasma cells; MARS-seq (from memory) | GSE161195: `RAW.tar` (153 MB), `..._metadata_s.txt.gz` (1.4 MB) | Plasma cells only |
| 11 | Deng 2020 (10.1038/s41591-020-1061-7) | LBCL, axi-cel infusion products | "3mo pet/ct" CR/PR/PD/NE in GEO sample fields | 24 patients / 133,405 cells | Infusion product; 10x 5' | `https://datasets.cellxgene.cziscience.com/25735b46-c216-43fb-8cae-5b890090b714.h5ad` (1.69 GB); GSE151511 `RAW.tar` (1.1 GB) | Yes |
| 12 | Hu 2023 (PMID 36869384) | NSCLC, neoadjuvant anti-PD-1 + chemo | `pathologic_response` (MPR / NMPR / pCR) in GEO sample fields | 39 GEO samples from 36 patients, bulk included; scRNA subset size not confirmed | Tumour; 10x | GSE207422: `..._scRNAseq_UMI_matrix.txt.gz` (175 MB), `..._scRNAseq_metadata.xlsx` (11 KB) | Not confirmed |
| 13 | Shiao 2024 (10.1016/j.ccell.2023.12.012) | TNBC, pembrolizumab + radiotherapy | Responder / non-responder; location not confirmed | Trial enrolled 50; scRNA patient count not confirmed | Tumour biopsies; 10x | GSE246613: three h5ad.gz files (1.0 GB, 1.4 GB, 377 MB) | Yes |
| 14 | Chen 2024 (PMID 38981439) | Colorectal, neoadjuvant anti-PD-1 | Response not in GEO fields | 22 patients / 169 samples | Tumour, normal, blood; 10x | GSE236581: `counts.mtx.gz` (3.9 GB), metadata (13 MB) | Yes |
| 15 | Zhang 2021 (PMID 34653365) | TNBC, paclitaxel ± atezolizumab | Response not in GEO fields; paper supplement | 22 patients / 83 samples | Tumour + blood CD45+; 10x | GSE169246: `TNBC_RNA.counts.mtx.gz` (1.9 GB) plus barcodes and features; no cell metadata file on GEO | No |
| 16 | Endometrial pembrolizumab trial (PMID 36301137) | MMRd endometrial cancer | "mmrd group" NR / mutR / epiR in GEO sample fields | 22 patients / 104 samples | PBMC; 10x | GSE212217: Seurat RDS is 24 GB; lighter route is `RAW.tar` (753 MB) + metadata (7.0 MB) | Yes |
| 17 | Caushi 2021 (PMID 34290408) | NSCLC, neoadjuvant nivolumab | MPR / non-MPR in GEO sample fields | 16 patients / 110 samples | Tumour, normal, blood T cells; 10x | GSE176021: `RAW.tar` (4.1 GB), annotation RDS files (13 MB, 5.5 MB) | T cells |
| 18 | Yost 2019 (10.1038/s41591-019-0522-3) | BCC / SCC, anti-PD-1 | Response in paper supplement; curated in #1 | Patient count not confirmed here | Tumour; 10x | GSE123813: BCC counts (100 MB) + metadata (1.3 MB); SCC counts (45 MB) + metadata (639 KB) | Yes |
| 19 | Magen 2023 (PMID 37322116) | HCC, neoadjuvant cemiplimab | Response; possibly in the sample-annotation CSV (4.9 KB), not confirmed | 16 patient IDs in GEO fields | Tumour, liver, node, blood; 10x | GSE206325: `..._SingleCellExperiment_object.Rda.gz` (2.3 GB) | Yes |
| 20 | Li 2023 colorectal (PMID 37172580) | dMMR CRC, neoadjuvant PD-1 | pCR not in GEO fields | 19 patients / 40 samples | Tumour + normal; 10x | GSE205506: `RAW.tar` (1.5 GB) | No |
| 21 | Bladder atezolizumab PBMC (PMID 32405063) | Bladder cancer | Responder / Nonresponder in GEO sample fields | 10 patients (5 R, 5 NR) | Baseline PBMC; 10x | GSE145281: `..._responder_nonresponder_raw_matrix.txt.gz` (110 MB) | No |

Other drug-response entries:
- **Pozniak 2024** (10.1016/j.cell.2023.11.037): available via #1 as cancer cells only (28 samples, 9,201 cells; listed there as CC-BY-NC-SA-4.0). The original accession was not verified.
- **Bi 2021** (10.1016/j.ccell.2021.02.015): Single Cell Portal SCP1288, also in #1. Raw data on dbGaP phs002065 is controlled access.
- **Krishna 2021** (10.1016/j.ccell.2021.03.007): Seurat object as SRA analysis SRZ190804.
- **Lin 2026, Cancer Cell** (10.1016/j.ccell.2026.08.007): a 241-patient, 441-sample longitudinal ICI atlas. Data availability was not verified; worth checking.
- **Li 2025 LBCL atlas** (10.1016/j.ccell.2025.06.002): 227 donors, 598,289 nuclei, 6.51 GB on CELLxGENE. Clinical-outcome labels in the file were not verified.
- **Zatzman 2026 osimertinib resistance** (10.1016/j.ccell.2026.11.005): 73 donors, 4.94 GB on CELLxGENE. Labels not verified.

## Non-drug outcome cohorts

All are single open h5ad files on CELLxGENE unless noted. Outcome column names inside the files were not inspected.

| Cohort (DOI) | Outcome | Donors / cells | Tissue, tech | Download (size) |
|---|---|---|---|---|
| Perez 2022 lupus (10.1126/science.abf1970) | SLE vs healthy | 261 / 1,263,676 | PBMC; 10x 3' v2 | `https://datasets.cellxgene.cziscience.com/c55dc602-d168-4d15-acc1-5de4f2f5d551.h5ad` (12.22 GB) |
| Ren 2021 COVID (10.1016/j.cell.2021.01.053) | Severity (mild/moderate, severe, convalescent, control) | 196 individuals, 284 samples / 1,462,702 | PBMC, BALF, sputum; 10x | `https://datasets.cellxgene.cziscience.com/481a2da9-2e61-424a-87e4-171e940006a4.h5ad` (13.97 GB); or GSE158055 mtx (7.6 GB) + `sample_metadata.xlsx` (49 KB) |
| COMBAT 2022 (10.1016/j.cell.2022.01.012) | COVID severity, flu, sepsis, healthy | 124 / 836,148 | Blood; 10x 5' CITE-seq | `https://datasets.cellxgene.cziscience.com/0225d93a-1406-4bef-981a-4a72c699d294.h5ad` (5.6 GB); Zenodo 10.5281/zenodo.6120249 `COMBAT-CITESeq-DATA.h5ad` (6.4 GB, CC-BY-4.0) |
| Stephenson 2021 (10.1038/s41591-021-01329-2) | COVID severity | 120 / 647,366 | PBMC; 10x 3' CITE-seq | `https://datasets.cellxgene.cziscience.com/fe2e847c-1602-4f1b-86a4-112e4dc7a8e3.h5ad` (7.06 GB) |
| IFN-autoantibody COVID cohort (10.1126/scitranslmed.abh2624) | COVID vs control | 80 / 600,929 | Blood; 10x 5' | `https://datasets.cellxgene.cziscience.com/d8c1db06-c05d-4412-ae76-1c500ac6a025.h5ad` (6.31 GB) |
| Fatal COVID time course (10.1016/j.cell.2021.02.018) | Fatal vs survived (per title) | 46 / 246,964 | Blood; 10x 5' | `https://datasets.cellxgene.cziscience.com/3c83c0d9-af52-4f4b-96cf-a4d20ebdfb63.h5ad` (1.74 GB) |
| Reichart 2022 cardiomyopathy (10.1126/science.abo1984) | DCM / ACM / normal, genotype | 79 / 881,081 nuclei | Heart; 10x | `https://datasets.cellxgene.cziscience.com/6d0b8b8a-2b22-4578-b8ee-8ca4ab893594.h5ad` (6.89 GB) |
| RA progression in at-risk people (10.1126/scitranslmed.adt7214) | Converted to RA vs not | 89 / 2,029,864 | Blood; 10x | `https://datasets.cellxgene.cziscience.com/498b1730-9e9e-4901-87ad-2532d94ebe90.h5ad` (18.06 GB) |
| TB memory T cells (GSE158769) | Former TB progressor vs non-progressor | 259 / 500,089 | Memory T cells; CITE-seq | `GSE158769_exprs_raw.tsv.gz` (747 MB) + `..._meta_data.txt.gz` (21 MB) |
| Kong 2023 Crohn's (10.1016/j.immuni.2023.01.002) | Crohn's vs normal | 42 (ileum immune) / 201,072; six files in total | Ileum, colon; 10x | e.g. `https://datasets.cellxgene.cziscience.com/c2f4e272-b36c-4794-a215-711d84d3112a.h5ad` (0.78 GB) |
| Kidney injury atlas (10.1038/s41586-023-05769-3) | AKI / CKD / normal | 67 / 304,652 | Kidney; 10x | `https://datasets.cellxgene.cziscience.com/4cd166f1-ef51-4137-869d-0a3688bc2bc8.h5ad` (2.96 GB) |
| IPF Cell Atlas (GSE136831) | IPF / COPD / control | 78 samples | Lung; 10x | `..._RawCounts_Sparse.mtx.gz` (2.0 GB) + metadata table (4.1 MB) |

Also on CELLxGENE and used by the benchmarks below:
- Human Lung Cell Atlas: 484 donors, 21.86 GB.
- OneK1K: 981 donors, 4.43 GB, healthy only.
- SEA-AD Alzheimer's: 50 datasets; donor count not pulled.

Not verified this session (not found on CELLxGENE by DOI, no time to check elsewhere):
- Su 2020 COVID.
- Schulte-Schrepping 2020 COVID.
- Chaffin 2022 cardiomyopathy.
- Mathys 2019 / ROSMAP. From memory this is Synapse **controlled access**; treat as unconfirmed.

## Benchmarks and method papers

| Name | Citation | Cohorts used | Code |
|---|---|---|---|
| SPARE (a benchmark) | Shitov, Dehkordi, Luecken. LMRL workshop at ICLR 2025, OpenReview `IoRv5afWtb` | Synthetic, COPD, COMBAT, Stephenson, HLCA, OneK1K (from the repo README); 8 methods incl. pseudobulk, composition, scPoli, GloScope, MOFA, MrVI, PILOT | `github.com/lueckenlab/SPARE`; `patpy` package |
| PILOT | Joodaki et al., Mol Syst Biol 2024, 10.1038/s44320-023-00003-8 | "12 public single-cell and pathomics datasets"; individual cohorts not extracted | `github.com/CostaLab/PILOT` |
| GloScope | Wang et al., Genome Biol 2024, 10.1186/s13059-024-03398-1 | Not verified | Not verified |
| scPoli | De Donno et al., Nat Methods 2023, 10.1038/s41592-023-02035-2 | Not verified | `github.com/theislab/scPoli_reproduce`; part of scArches |
| MrVI | Boyeau et al., Nat Methods 2025, 10.1038/s41592-025-02808-x | Not verified | Not verified |
| PaSCient | Liu et al., Cell Syst 2026, 10.1016/j.cels.2026.101570 (bioRxiv 10.1101/2024.11.18.624166) | Not verified | Not verified |
| CloudPred | He et al., Pac Symp Biocomput 2022, PMID 34890161 (no DOI indexed) | Not verified | Not verified |
| ProtoCell4P | Xiong et al., Bioinformatics 2023, 10.1093/bioinformatics/btad493 | Not verified | Not verified |
| ScRAT | Mao et al., Bioinformatics 2024, 10.1093/bioinformatics/btae067 | Three public COVID datasets (per search summary) | Not verified |
| MultiMIL | Litinetskaya et al., bioRxiv 2024, 10.1101/2024.07.29.605625 | Not verified; includes a pipeline comparing sample-level prediction methods | Not verified |
| scMILD | Jeong et al., iScience 2026, 10.1016/j.isci.2026.115284 | COVID, lupus (per search summary) | Not verified |
| Hierarchical MIL | Do & Lähdesmäki, Bioinformatics 2025, 10.1093/bioinformatics/btaf241 | Not verified; compares against four prior methods | Not verified |
| PILOT-GM-VAE | Joodaki et al., Brief Bioinform 2025, 10.1093/bib/bbaf547 | Not verified | Not verified |
| PULSAR | Pang et al., bioRxiv 2025, 10.1101/2025.11.24.685470 | Not verified | Not verified |

SPARE is the only standalone benchmark I found, and none of its datasets is a drug-response cohort. A NeurIPS 2025 paper ("Domain-Invariant Feature Learning for Patient-Level Phenotype Prediction from Single-Cell Data") and a singleDeep preprint (10.1101/2024.12.03.626549) also exist; I did not verify their details.

## Recommended first 10 to download

1. Gondal curated ICB h5ad: 3.06 GB
2. Liu 2025 NSCLC, GSE243013 (mtx, metadata, barcodes, genes): about 6.65 GB
3. Li 2023 CAR-T atlas h5ad: 5.44 GB
4. TAURUS raw-counts h5ad: 12.71 GB
5. Sade-Feldman, GSE120575: 0.12 GB
6. Liu 2022 NSCLC, GSE179994 (counts and metadata): 0.42 GB
7. Deng 2020 CAR-T h5ad: 1.69 GB
8. Stephenson COVID h5ad: 7.06 GB
9. COMBAT h5ad (CELLxGENE): 5.60 GB
10. Perez lupus h5ad: 12.22 GB

Total is about 55 GB. Good small additions with labels directly in GEO fields are GSE207422 (175 MB) and GSE145281 (110 MB).

## What I could not do

- GEO, PMC and OpenReview pages blocked the page reader, so I read GEO records and file listings as text and papers through Europe PMC / NCBI E-utilities.
- Per-patient label columns inside h5ad, CSV and RDS files are unconfirmed for every cohort where the label is not in GEO sample fields (rows 2, 3, 4, 6, 8, 9, 10, 13, 14, 15, 19, 20).
- For row 1, the paper's table gives responder counts for Pozniak, Yost, Bassez, Bi and Alvarez-Breckenridge; the other studies are untreated vs resistant or have no response split.
- First-author names for PMIDs 34845188, 36301137, 32405063 and 36869384, and the scTransl Med COVID and RA cohorts, are from memory or omitted; the PMIDs and DOIs themselves are verified.

Sources:
- [GEO series records](https://www.ncbi.nlm.nih.gov/geo/) and [GEO file listings](https://ftp.ncbi.nlm.nih.gov/geo/series/)
- [CELLxGENE curation API](https://api.cellxgene.cziscience.com/curation/v1/collections)
- [Gondal 2025 Zenodo record](https://zenodo.org/record/14511579) and [paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11754430/)
- [COMBAT Zenodo record](https://zenodo.org/records/6120249)
- [TAURUS paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11519010)
- [SPARE repository](https://github.com/lueckenlab/SPARE) and [patpy tutorial](https://patpy.readthedocs.io/en/latest/tutorials/notebooks/benchmarking_sample_representation_methods.html)
- [Bi 2021 SCP1288](https://singlecell.broadinstitute.org/single_cell/study/SCP1288)
- [Liu 2025 Cell](https://pubmed.ncbi.nlm.nih.gov/40147443/)
- [Lin 2026 ICI atlas preprint](https://www.biorxiv.org/content/10.1101/2024.06.30.601413.full.pdf)
- [PILOT](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10883279/), [GloScope](https://link.springer.com/article/10.1186/s13059-024-03398-1), [scPoli](https://www.nature.com/articles/s41592-023-02035-2), [ScRAT](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10902676/), [MultiMIL](https://www.biorxiv.org/content/10.1101/2024.07.29.605625.full.pdf)
