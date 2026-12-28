<!-- Repository and literature check by a research agent, 2026-12-25. Third pass; complements cohorts.md and cohorts2.md. Entries marked 'not confirmed' or 'unverified' were not read on an opened page. -->
# Patient-level scRNA-seq outcome cohorts, third pass

## Headline

- **Two new cohorts clear the bar (30+ labelled patients, named regimen, open non-R files):** Yan 2026 TNBC neoadjuvant chemotherapy (pre-treatment tumour, pCR 50 / RD 39) and a Zenodo NSCLC anti-PD-(L)1 PBMC set (73 patients, CB 33 / NCB 40).
- **Non-immunotherapy drug response remains thin.** No open cohort with 30+ labelled patients was found for autoimmune biologics, AML / CLL / lymphoma regimens, targeted therapy or transplant rejection. The candidates found are small, R-only, controlled, or carry treatment status instead of response.
- The largest survival cohort found (MMRF immune atlas, 263 + 74 myeloma patients with PFS) is **controlled access**.
- The sweep was narrower than planned: NCBI name resolution failed intermittently, HTAN, Synapse, figshare and Single Cell Portal were not searched, and bioRxiv / medRxiv were only reached through Europe PMC.

## How this was checked

- GEO: E-utilities keyword sweeps (responder, pCR / RECIST, biologics, haematology drugs, targeted and endocrine therapy, survival / relapse, CAR-T, solid-tumour immunotherapy, autoimmune / infection / transplant, leukaemia / myeloma / lymphoma) restricted to human series from 2019 on with at least 20 to 45 samples. About 50 series had their sample fields tabulated from the GEO text records. File sizes come from the GEO FTP listing.
- CELLxGENE: all 415 collections and 2,311 datasets from the curation API; every human disease collection with 30+ donors whose DOI is not in the earlier files was listed (50), and 18 had their obs schema read through the explorer schema endpoint. This gives column names and classes, not per-donor counts.
- Zenodo: REST API keyword searches, then the record pages. One 7 KB patient metadata sheet (record 24585234) was read in memory to tabulate labels. No expression matrix, h5ad or RDS was opened or downloaded.
- Papers: Europe PMC full text for Yan 2026, Pilcher 2026 and Cappuyns 2025; abstracts only for the rest.
- `.../<id>.h5ad` stands for `https://datasets.cellxgene.cziscience.com/<id>.h5ad`. GEO files sit under `https://ftp.ncbi.nlm.nih.gov/geo/series/GSExxxnnn/GSExxxxxx/suppl/`. Zenodo files sit under `https://zenodo.org/records/<id>`.
- GEO states no licence. CELLxGENE files are h5ad with author annotation; the raw-count layer was not checked per dataset.

## 1. Drug-response cohorts

Ranked by labelled patients, label in open files, and format.

| # | Cohort | Disease / treatment | Timing | Outcome label, classes, counts | Where the label lives | Patients / samples / cells | Tissue, tech | Processed download (size), format | Counts / annotation | Access |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Yan 2026, Nature, 10.1038/s41586-026-10469-9, PMID 42129561 | TNBC, neoadjuvant chemotherapy (doxorubicin + cyclophosphamide, then paclitaxel-based) | **Pre-treatment**, treatment-naive | pCR 50, RD 39, no response data 19 (paper text, 108 patients) | obs `pCR_status`: Excluded / RD / pCR (confirmed via schema). Per-donor counts in the file not visible | 101 donors / 427,823 cells in the file | Breast tumour; 10x 3' v2 and v3 | `.../e94bd3cc-6271-424a-baac-12f8eb320a0e.h5ad` (4.52 GB). Collection `ceef2841-5333-46ac-92ef-ccbe0c20fe55` (the paper cites collection id `0a117356-...`, not checked). Raw reads SRA PRJNA1041570 | Annotation yes (`author_cell_type`, `cell_state` with 61 states) | Open |
| 2 | Zenodo 10.5281/zenodo.24585234, "Progenitor-exhausted T cell dynamics and tumor immune architecture distinguish immunotherapy outcomes in NSCLC"; paper not located | NSCLC, anti-PD-(L)1: pembrolizumab 38, atezolizumab 26, nivolumab 9 | **Not stated in the record** | `response`: CB 33, NCB 40 (clinical benefit) | `NSCLC_PBMC_patient_metadata.xlsx`, columns `patient`, `response`, `sex`, `therapy`, `age`, `histology` (confirmed, tabulated) | 73 patients; samples and cells not stated | PBMC; scRNA + TCR | `NSCLC_PBMC_GEX.h5ad.gz` (5.17 GB), contig annotations (70 MB), metadata xlsx (7 KB) | Described as "processed"; raw counts and annotation not confirmed | Open, CC-BY-4.0 |
| 3 | Mulè 2024, Immunity, 10.1016/j.immuni.2024.04.009, PMID 38697118 | Healthy adults, influenza vaccination (high vs low antibody responders, per title and preprint title) | Baseline and post-vaccination (not confirmed) | Responder classes and counts **not confirmed** | Not inspected | Not confirmed | PBMC; CITE-seq | Zenodo 10.5281/zenodo.10546916: `flu_single_cell_data_2023_11_05.zip` (3.17 GB) holding `flu_vacc_CITEseq_combinedassay.h5ad` and a Seurat v4 rds. Docs `https://niaid.github.io/fsc/` | Not confirmed | Open, CC-BY-4.0 |
| 4 | GSE347367, public 2026-10-07, no PMID | Kidney transplant recipients, mRNA-1273 or BNT162b2 vaccination; antibody responder vs non-responder | **Pre-vaccination** and later (ID0 to ID3) | R / NR. Counts not derivable from GEO: libraries are hashed pools and the field lists the mix per pool | GEO field `treatment` (pool level, confirmed); per-sample label presumably in the per-sample files, not inspected | 77 participant/timepoint samples: 43 discovery (mRNA-1273), 14 booster, 20 independent BNT162b2 cohort. Distinct participants not confirmed | PBMC; 10x CITE-seq with hashing | `RAW.tar` (2.8 GB) holding 88 per-sample RDS files. **R-only** | Not confirmed | Open; raw reads withheld |
| 5 | GSE205335, PMID 39514276 (authors not read) | Lung cancer (ADC 21, SQ 5, SCLC 5, NUT 2 samples), immune checkpoint inhibitors | Not in fields | `recist`: PR 11, SD 5, PD 9, NE 8 (samples) | GEO fields `recist`, `patient` (confirmed) | 26 patients / 33 samples | Tumour, mostly lymph node; 10x 3' and 5' | GSE205335: `Lung_IO_UMI_matrix.rds.gz` (499 MB, **R-only**), `Lung_IO_CellIdentity.txt.gz` (719 KB) | UMI counts; annotation yes (by file name) | Open |
| 6 | Zenodo 10.5281/zenodo.23947326, "Circulating immune dynamics during neoadjuvant chemoimmunotherapy in early TNBC"; paper not located | Early TNBC, pembrolizumab-based neoadjuvant chemo-immunotherapy | **Baseline** | Pathological response (per description); classes and counts not confirmed | "sample metadata" inside the zip, not inspected | 22 patients with scRNA / 135,271 cells (64 patients have flow cytometry) | PBMC | `ScRNAseq_DATA.zip` (1.03 GB): count matrices, sample metadata, post-QC h5ad | Counts yes (per description) | Open, CC-BY-4.0. Below 30 patients |
| 7 | Cámara-Peña 2025, bioRxiv 10.1101/2025.10.11.681788 (CAR-T functional atlas) | CAR-T products from 13 studies, patients and healthy donors | Infusion products | "links infusion product composition with clinical response" (abstract). Response column **not confirmed** | Not inspected | Over 1 million cells; donors not confirmed | CAR-T cells; mixed | Zenodo 10.5281/zenodo.22903018: `Atlas_integ_scArches_FINAL_V5.h5ad.gz` (2.7 GB), `Python_scVI_adata_big_V4_state4.h5ad.gz` (2.4 GB), `scVI_hub_adata.h5ad` (15.5 GB), two more | Not confirmed | Open, CC-BY-4.0. Overlaps Deng, Haradhvala, Li and other CAR-T cohorts already listed |
| 8 | Zenodo 10.5281/zenodo.15385139, "Single-cell multiomic profiling of response to TNF-alpha inhibitor in axial spondyloarthritis"; paper not located | Axial spondyloarthritis, TNF inhibitor | Not confirmed | Not confirmed | Not inspected | Not confirmed | 10x multiome (RNA + ATAC) | `axSpA_TNFi_multiome.h5mu` (25.1 GB, MuData) | Not confirmed | Open, CC-BY-4.0. May be the same study as GSE277117 (rejected in cohorts2 for about 14 patients) |
| 9 | Zenodo 10.5281/zenodo.15315425, RA synovial fluid | RA, tofacitinib or adalimumab | Pre and post | No response label stated | Not inspected | 106,506 cells; patients not stated | Synovial fluid | `RA_geo.rds` (2.5 GB, **R-only**) | Not confirmed | Open, CC-BY-4.0 |

Response-relevant series whose label is **not** in GEO sample fields (not confirmed in any open file):

| Series | Disease / treatment | Size | Download | Note |
|---|---|---|---|---|
| GSE309595 (no PMID; CITE-seq subseries GSE309593) | Newly diagnosed myeloma, VRd-type induction ± anti-CD38, transplant | 44 subjects / 270 libraries; 26 pre-treatment samples | `RAW.tar` (12 GB) | Fields: `subject id`, `visit`, `days since_first_visit`. PBMC (260) and marrow (10) |
| GSE313642, PMID 41831609 | HCC, sorafenib + nivolumab phase II | 36 patient codes / 97 RNA libraries + 42 healthy-donor libraries | `RAW.tar` | PBMC; fields give regimen and cycle (C1D1 64, C2D1 40) only |
| GSE317605, PMID 42599167 | Biliary cancer, pembrolizumab + GM-CSF | 84 RNA libraries, four time points | `RAW.tar` | PBMC CITE-seq; no patient or response field |
| GSE223844, PMIDs 36706355, 38167262 | AML / MDS, decitabine + ipilimumab | 125 marrow libraries | `RAW.tar` | Fields give treatment stage only |
| GSE266616, PMID 39837850 | Crohn's on biologics | 32 CD + 17 healthy / 85 biopsies | `RAW.tar` | `treatment (biological)`: anti-TNF 23, anti-IL12/23 15, none 47 samples. Treatment status, **not response** |
| GSE311585, PMID 43003903 | UC, vedolizumab / adalimumab trajectories | 44 CITE-seq biopsies | `RAW.tar` | Only `tissue` in fields |
| GSE256141, PMID 40812614 | Paediatric liver transplant, T-cell-mediated rejection | 30 biopsies / 90 libraries | `RAW.tar` | Fields give immunosuppression and rejection treatment; rejecting vs not is derivable (`rejection treatment` none 36 of 90) |
| GSE274199, PMID 41740941 | Lung allograft, acute cellular rejection | 52 RNA libraries; patients not confirmed | `RAW.tar` (3.1 GB) | `disease state`: ISHLT grade A0 47, A1 to A4 13, ALAD 9 (libraries). Raw reads dbGaP |
| GSE185381, PMID 36581735 (Lasry 2023, from memory) | Adult and paediatric AML | 79 libraries | `RAW.tar` | No outcome field |
| Rade 2026, Cancer Cell, 10.1016/j.ccell.2025.10.014, PMID 41349540 | Myeloma, BCMA CAR-T, outcome and toxicity | Not confirmed | Not located | Title and authors only; distinct from Rade 2024 (GSE234261, cohorts2). Worth one more look |
| ImmunoCAR Atlas, bioRxiv 10.64898/2026.11.23.768526 | CAR-T response across cohorts | 584 patients, 1,085 samples, 5.7M cells (abstract) | Portal `https://car-t-atlas.igib.res.in/` | Download route and licence not checked |

## 2. Survival and other-outcome cohorts

| # | Cohort | Outcome label, classes, counts | Where the label lives | Patients / samples / cells | Tissue, tech | Processed download (size), format | Access |
|---|---|---|---|---|---|---|---|
| 1 | Pilcher 2026, Nat Cancer (MMRF immune atlas), 10.1038/s43018-025-01072-4, PMID 41514053 | Progression-free survival, rapid vs non-rapid progression | Clinical data only through MMRF Virtual Lab | 263 discovery + 74 validation, newly diagnosed myeloma | CD138-negative marrow; 10x | Zenodo 10.5281/zenodo.11150168: Seurat object "with limited metadata" (**R-only**) | **Controlled.** Zenodo record is restricted; MMRF VLAB needs a senior-investigator application |
| 2 | GSE232988, PMID 41056512 (first author not confirmed) | `cohort`: healthy 31, MGUS 28, smouldering myeloma 32, active myeloma 32 | GEO sample field `cohort` (confirmed) | 123 individuals | Marrow mononuclear cells; CITE-seq | `Integrated_processed_data.h5ad.gz` (3.9 GB), `RAW.tar` (5.0 GB) | Open. Disease stage, no progression follow-up in fields |
| 3 | Kwok 2023, Nat Immunol, 10.1038/s41590-023-01490-5, PMID 37095375 | Sepsis response signature endotype (SRS1 vs other); GEO `disease state`: sepsis acute 52, sepsis convalescent 18, post cardiac surgery 14, healthy 12 (libraries, RNA + protein) | Zenodo cell-metadata table (151 MB, not opened); GEO field for disease state. Mortality not seen | 39 sepsis patients (Zenodo description); 2,727,993 cells as written there | Whole-blood leukocytes; BD Rhapsody + AbSeq | Zenodo 10.5281/zenodo.7924238: `..._whole-blood_RNA-counts.mtx` (3.5 GB) + barcodes, features, `..._cell-metadata.tsv` (151 MB). GEO GSE216009: Seurat rds (1.1 GB, **R-only**) | Open, CC-BY-4.0 |
| 4 | GSE188172, PMID 36941461 | `group`: critical 31, mild/moderate 16, longitudinal 57, corticosteroid-treated 55, healthy 12 (samples) | GEO sample fields `group`, `cohort` (confirmed) | 171 samples from three Korean centres; patients not confirmed | PBMC | `RAW.tar` (458 MB) | Open. No patient-id field |
| 5 | Liu 2021, Cell, PMID 33713619 | Fatal vs recovered COVID-19 (per title); **not in GEO fields** | Seurat object or paper supplement, not inspected | 33 COVID patients + 14 controls | PBMC; 10x 5' CITE-seq, hashed | GSE161918: `AllBatches_SeuratObj.rds.gz` (5.4 GB, **R-only**), `RAW.tar` (3.1 GB), `allbatches.HTOandTimepointMetadata.csv.gz` (2.5 KB) | Open |
| 6 | Wang 2026, Blood (CTCL atlas), 10.1182/blood.2025032507 | `stage2`: early / late / unknown; `stage1` (IA to IVB); `subtype`: MF / SS / BL / healthy; `LCT` (large-cell transformation) | obs columns (confirmed) | 105 donors / 217 samples / 1,533,956 cells, 13 source accessions | Skin; mixed 10x | `.../5bd6f625-142d-4367-aabc-e60dfbd37686.h5ad` (9.54 GB) | Open |
| 7 | Zaman 2026, MedComm, 10.1002/mco2.71022 | `grade` 2 / 3 / 4; `IDH_status`; `MGMT_Methylation`; `Primary_or_Recurrent`; prior therapy. No survival column | obs columns (confirmed) | 60 donors / 66 samples / 638,930 cells | Glioma; 10x 3' v3, cells and nuclei | `.../b840a9b5-0dbf-4760-969f-8bb73c19b87b.h5ad` (7.25 GB) | Open |
| 8 | Krzak 2026, Nat Genet (IBDverse), 10.1038/s41588-026-02634-7 | `disease_status`: CD / Healthy; `author_inflammation_status` | obs columns (confirmed) | 70 donors / 216,376 cells | Terminal ileum; 10x 3' v3 | `.../8cb948cc-d38f-4f62-940b-4a3d2c1e96c6.h5ad` (3.93 GB) | Open. Companion Alegbe 2026 (10.1038/s41586-026-10627-z, 422 donors) not inspected |
| 9 | Lake 2025, bioRxiv 10.1101/2025.09.26.678707 (kidney atlas v2) | `ConditionCategory`: AKI / CKD / diabetes-resilient / healthy reference; binned baseline eGFR | obs columns (confirmed) | 223 donors / 1,388,643 nuclei | Kidney; 10x 3' v3 and multiome | `.../06b8d9c2-0bde-48bd-88d9-730993fc95e2.h5ad` (13.82 GB) | Open. Probably a superset of the 67-donor kidney atlas in cohorts.md |

## 3. Ranked list to download first

Only the first two meet the 30-patient drug-response bar with the label confirmed. The list has 13 entries because nothing else found is worth a download slot.

| Rank | Cohort | Why | Exact source |
|---|---|---|---|
| 1 | Yan 2026 TNBC chemo | 89 labelled pre-treatment patients, non-immunotherapy, h5ad | `https://datasets.cellxgene.cziscience.com/e94bd3cc-6271-424a-baac-12f8eb320a0e.h5ad` (4.52 GB) |
| 2 | Zenodo NSCLC PBMC anti-PD-(L)1 | 73 labelled patients, label sheet confirmed; check timing first | `https://zenodo.org/records/24585234`: `NSCLC_PBMC_GEX.h5ad.gz` + `NSCLC_PBMC_patient_metadata.xlsx` (5.17 GB) |
| 3 | Mulè 2024 flu vaccine | Only open vaccine-response h5ad found; read the docs for label and n first | `https://zenodo.org/records/10546916`: `flu_single_cell_data_2023_11_05.zip` (3.17 GB) |
| 4 | GSE232988 myeloma stages | 123 individuals, four balanced classes, h5ad | `GSE232988_Integrated_processed_data.h5ad.gz` (3.9 GB) |
| 5 | Kwok 2023 sepsis | 39 sepsis patients, mtx + metadata; third sepsis cohort | `https://zenodo.org/records/7924238`: `Kwok-et-al_2023_BD-Rhapsody_whole-blood_RNA-counts.mtx` + barcodes, features, `..._cell-metadata.tsv` (3.7 GB) |
| 6 | Zenodo TNBC baseline PBMC | Baseline blood, pembrolizumab chemo-immunotherapy; 22 patients | `https://zenodo.org/records/23947326`: `ScRNAseq_DATA.zip` (1.03 GB) |
| 7 | CAR-T functional atlas | Possible harmonised response labels for infusion-product cohorts; inspect obs first | `https://zenodo.org/records/22903018`: `Atlas_integ_scArches_FINAL_V5.h5ad.gz` (2.7 GB) |
| 8 | GSE188172 COVID Korea | Severity classes, small download; needs a patient map | `GSE188172_RAW.tar` (458 MB) |
| 9 | GSE205335 lung ICI | RECIST in GEO fields, 26 patients; R-only | `GSE205335_Lung_IO_UMI_matrix.rds.gz` + `GSE205335_Lung_IO_CellIdentity.txt.gz` (0.5 GB) |
| 10 | GSE347367 transplant vaccine response | Discovery + independent cohort in one series; R-only, hashed | `GSE347367_RAW.tar` (2.8 GB) |
| 11 | CTCL atlas | 105 donors, early vs late stage | `https://datasets.cellxgene.cziscience.com/5bd6f625-142d-4367-aabc-e60dfbd37686.h5ad` (9.54 GB) |
| 12 | IBDverse ileum | Second Crohn's-vs-healthy cohort (pairs with Kong 2023) | `https://datasets.cellxgene.cziscience.com/8cb948cc-d38f-4f62-940b-4a3d2c1e96c6.h5ad` (3.93 GB) |
| 13 | Zaman glioma | 60 donors, grade / IDH / recurrence | `https://datasets.cellxgene.cziscience.com/b840a9b5-0dbf-4760-969f-8bb73c19b87b.h5ad` (7.25 GB) |

Total about 50 GB; ranks 1 to 6 are about 21.6 GB.

## 4. Train / test pairs across the three files

Same disease and treatment class, independent cohorts. "c1", "c2", "c3" give the source file.

| Disease / treatment | Cohort A | Cohort B (and C) | Caveat |
|---|---|---|---|
| NSCLC, neoadjuvant anti-PD-1 + chemo, MPR | Liu 2025 GSE243013, 234 patients (c1) | Zhang 2024 GSE241934, 45 (c2); Hu 2023 GSE207422, 36 (c1); Caushi GSE176021, 16, nivolumab alone (c1) | Liu is immune cells only, post-treatment; label location in its metadata CSV unconfirmed |
| NSCLC, anti-PD-(L)1, blood | Zenodo 24585234, 73 patients, PBMC (c3) | Liu 2022 GSE179994, 36, tumour T cells (c1); GSE205335, 26, tumour (c3) | Different tissue in every cohort; timing of the Zenodo set unknown |
| LBCL, CD19 CAR-T, pre-treatment PBMC | Gurevich-Shapiro GSE267097, 57 (c2) | Cheloni GSE290722, 32 (c2); Haradhvala GSE197268, 32 (c1) | Cleanest pair found so far |
| LBCL, CD19 CAR-T, infusion product | Li 2023 CELLxGENE, 59 donors (c1) | Deng 2020, 24 (c1); Haradhvala, 32 (c1) | The CAR-T atlas (c3) may contain all three; check before treating as independent |
| TNBC, neoadjuvant chemotherapy ± anti-PD-(L)1, tumour | Yan 2026, 89 labelled, chemo only (c3) | Zhang Y 2025 GSE266919, 28 labelled (c2); Zhang 2021 GSE169246, 22 (c1); Shiao 2024 GSE246613 (c1) | Regimens differ (AC-T vs paclitaxel ± atezolizumab vs pembrolizumab + RT); B cohorts are R-only or lack open labels |
| Breast, anti-PD-1 | Bassez 2021 via Gondal (c1) | Zenodo 23947326, 22, baseline PBMC (c3); Shiao 2024 (c1) | Bassez label is T-cell expansion, not clinical response |
| Melanoma, anti-PD-1 | Sade-Feldman GSE120575, 32 patients (c1) | De Biasi GSE166181, 20, blood CD8 (c2); Pozniak via Gondal (c1) | TPM only for Sade-Feldman; tissues differ |
| ESCC / NSCLC chemo-immunotherapy, cross-cancer | Zhao 2026 GSE314906, 52 (c2) | NSCLC neoadjuvant cohorts above | No second ESCC cohort found |
| HCC, anti-PD-1 combinations | Guo 2025 GSE235863, 22 (c2) | Kim 2024 GSE243572 (c2); Magen GSE206325, 16 (c1) | Different partner drugs and tissues |
| Myeloma, CAR-T / T-cell engagers | Rade 2024 GSE234261 (c2) | GSE216571 (c2); Rade 2026 (c3, data not located) | Labels not in open fields for any |
| IBD, anti-TNF | TAURUS, 41 (c1) | None. GSE266616 (c3) has treatment status only | Still no second response cohort |
| COVID-19 severity, PBMC | GSE309086, 355 (c2) | Stephenson, 120 (c1); Ren, 196 (c1); COMBAT, 124 (c1); Yoshida, 75 (c2); GSE188172 (c3) | Severity scales differ; harmonise to WHO-like bins |
| COVID-19 death | GSE309086, death 46 (c2) | Bost GSE157344, dead 8 / alive 12 (c2); fatal time course, 46 donors (c1); Liu 2021 GSE161918 (c3, R-only) | Small positives outside GSE309086 |
| Sepsis vs non-septic critical illness | GSE279452 (c2) | Stier GSE290679, 47 (c2); Kwok Zenodo 7924238, 39 (c3); Reyes SCP548 (c2) | Kwok is whole blood on BD Rhapsody |
| Lupus vs healthy | Perez, 261 (c1) | Nehar-Belaid GSE135779, 56 (c2) | Second is paediatric |
| Crohn's vs healthy, ileum | Kong 2023, 42 (c1) | Krzak IBDverse, 70 (c3) | Diagnosis task |
| Myeloma stage | GSE232988, 123 (c3) | Myeloma atlas GSE305971, 322 (c2); Ledergor 2018 (c2) | 10x CITE-seq vs MARS-seq |
| IPF | IPF Cell Atlas GSE136831 (c1) | Natri 2024, 119 (c2); HLCA (c1) | Diagnosis task |
| Parkinson's | Clarence 2026, 97 (c2) | Kamath GSE178265 (c2) | CELLxGENE also holds `d5d0df8f` (97 donors, 10.1038/s41597-024-04117-y), which may be the same cohort as Clarence |
| Vaccine response | Mulè 2024 flu (c3) | GSE347367 mRNA vaccine in transplant recipients (c3) | Different vaccines and populations; not a true pair |

## 5. Looked at and rejected

**Controlled or restricted access**
- Pilcher 2026 MMRF immune atlas: MMRF VLAB application; Zenodo 11150168 restricted.
- Cappuyns 2025, J Hepatol, 10.1016/j.jhep.2024.12.016 (HCC, atezolizumab + bevacizumab): EGA EGAD50000001227.
- GSE324454 (breast cancer brain metastases, 26 patients): raw data in GHGA; no outcome field.
- Zenodo 25447049 (neoadjuvant pembrolizumab + lenvatinib NSCLC), 21812686 (NSCLC cohorts 1 to 4), 21040229 and 21022120 (PDAC chemo / ICB), 24942651 (LUAD drug-response benchmark): all restricted.

**No response or outcome column in the open file (CELLxGENE schema read)**
- Human Breast Cancer Single Cell Atlas, 10.1093/nargab/lqaf217 (138 donors): `grade` and source study only.
- HPV-negative HNSCC atlas, collection `bc7397a3` (44 donors): T and N stage only.
- Extended GBmap, 10.1101/2022.08.27.505439 (240 donors): `stage` Primary / Recurrent only.
- LuCA extended atlas, 10.1016/j.ccell.2022.10.008 (318 donors): stage and driver mutations.
- Klughammer 2024 HTAN metastatic breast, 10.1038/s41591-024-03215-z (32 donors): receptor status, stage; no response.
- MSK SPECTRUM, 10.1038/s41586-022-05496-1 (41 donors): `author_therapy` is pre-Rx only.
- Human Immune Health Atlas / Sound Life, 10.1038/s41586-025-09686-5 (108 and 234 donors): age group and CMV; no vaccine-response column. The 234-donor file's schema could not be read.
- Pelka 2021, 10.1016/j.cell.2021.08.003 (62 donors): MMR status, grade, stage.
- Guimarães 2024, 10.1038/s41467-024-49916-4 (132 donors): tissue and tumour type only.
- Oliver 2024 gut atlas, 10.1038/s41586-024-07571-1 (308 donors): disease category only.
- HCA kidney, 10.64898/2026.08.12.744548 (133 donors): no transplant-outcome column.
- Jin 2021 COVID portal, 10.1016/j.isci.2021.103115: re-integration of five public sets.

**Too small or wrong design (GEO fields read)**
- GSE130157 (GI cancers, PBMC, 13 patients, responder / non-responder).
- GSE311112 (CLL on ibrutinib, 12 patients, resistant vs sensitive).
- GSE294789 (daratumumab in lupus, 10 patients).
- GSE337086 (myelofibrosis, JAK inhibitor, 12 patients, DNA + protein, no RNA).
- GSE232559 (venetoclax AML, 25 libraries, normalised counts, no response field).
- GSE193695 (one myeloma patient).
- GSE196198 (9 COVID patients), GSE174072 (8 COVID + 6 controls), GSE254176 (6 lupus nephritis patients).
- GSE266079 (12 patients, small-cell bladder / prostate, chemo-immunotherapy).
- GSE207192 (3 LBCL patients), GSE297676 (57 CAR-T products, manufacturer only), GSE197215 (stimulated infusion products, R-only).
- GSE172313 (20 AML diagnosis / relapse pairs), GSE185993 (15 AML patients plus xenografts).
- GSE296954 (HNSCC, bintrafusp alfa, sorted T cells, no response field), GSE335494 (melanoma, 22 PBMC libraries, no fields).
- GSE278330 (psoriasis, risankizumab, baseline 51 / month 7 12 samples, no response field).
- GSE218003 (neuroblastoma, 126 libraries, pre / post treatment only).
- GSE316275 (NSCLC, 78 samples, stage and genotype only, R-only).
- GSE239676 (20 treatment-naive gastric patients), GSE289422 (CAD vs no CAD, 44 samples, outcomes not in fields).
- GSE292177 (mostly mouse), GSE328696 (MDS, pooled libraries, disease state only).
- Zenodo 11238538 (7 myeloma patients, BCMA CAR-T), 14872876 (myeloma CD8 T cells, no response label stated), 17587925 (bulk FASTQ, not single-cell), 13937090 (CyTOF), 12209783 (repackaged GSE169246).

**Bulk or other modality despite the title**
- GSE247276 (pneumococcal vaccine, bulk), GSE320554 (COVID vaccines, whole-blood bulk, 82 subjects), GSE277909 (lupus, bulk), GSE254660 (oesophageal, bulk), GSE277596 (psoriatic arthritis, MARS-seq plates, diagnosis only).

**Already covered under another accession**
- GSE282122 is TAURUS (Thomas 2024, cohorts.md row 4) on GEO, 216 samples.
- GSE274141 belongs to the CDK4/6 inhibitor series in cohorts2 (GSE274142).

## 6. What I could not check

- **Search coverage.** HTAN, Synapse, figshare, Single Cell Portal, ArrayExpress and bioRxiv / medRxiv full text were not searched. NCBI name resolution failed repeatedly, so some GEO queries may have returned short. The GEO sweeps still require 20+ samples, so hashed designs with few libraries are missed.
- **Zenodo full-text search is weak**: boolean queries returned nothing and plain queries returned mostly noise, so the Zenodo finds are opportunistic.
- **Labels not confirmed in a file**: Yan 2026 per-donor class counts (paper text only); timing and cell counts for Zenodo 24585234; everything about labels in Mulè 2024, the CAR-T atlas, the axSpA record, Zenodo 23947326 and Kwok 2023.
- **Citations**: no paper was located for Zenodo 24585234, 23947326, 15385139 or 15315425. First authors for PMIDs 39514276, 41056512 and 36941461 were not read. "Lasry 2023" for GSE185381 is from memory.
- **Not followed up**: Rade 2026 Cancer Cell data statement (paywalled, no open full text); ImmunoCAR Atlas download route; Alegbe 2026 IBDverse (422 donors); Edahiro 2023 COVID (10.1038/s41588-023-01375-1; data location not read); CELLxGENE collections with fewer than 30 donors.
- Raw vs normalised counts were not checked for any GEO or Zenodo h5ad in this file.

Sources:
- [GEO series records](https://www.ncbi.nlm.nih.gov/geo/) and [GEO FTP listings](https://ftp.ncbi.nlm.nih.gov/geo/series/)
- [CELLxGENE curation API](https://api.cellxgene.cziscience.com/curation/v1/collections)
- [Yan 2026, Nature](https://europepmc.org/article/PMC/PMC13293894) and [navinlabcode/tnbc-chemo](https://github.com/navinlabcode/tnbc-chemo)
- [Pilcher 2026, Nat Cancer](https://europepmc.org/article/PMC/PMC12858409) and [Zenodo 11150168](https://zenodo.org/records/11150168)
- [Cappuyns 2025, J Hepatol](https://europepmc.org/article/PMC/PMC12086051)
- Zenodo records [24585234](https://zenodo.org/records/24585234), [10546916](https://zenodo.org/records/10546916), [23947326](https://zenodo.org/records/23947326), [22903018](https://zenodo.org/records/22903018), [15385139](https://zenodo.org/records/15385139), [15315425](https://zenodo.org/records/15315425), [7924238](https://zenodo.org/records/7924238)
- [CAR-T atlas repository](https://github.com/ML4BM-Lab/Functional-cart-atlas)
- [Europe PMC REST API](https://www.ebi.ac.uk/europepmc/webservices/rest/) for abstracts and citation lookups
