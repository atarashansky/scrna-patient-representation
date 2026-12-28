<!-- Repository and literature check by a research agent, 2026-12-25. Fourth pass; complements cohorts.md, cohorts2.md and cohorts3.md. Lower bar: 20+ labelled patients, 6+ per class. Entries marked 'not confirmed' or 'unverified' were not read on an opened page or file. -->
# Patient-level scRNA-seq outcome cohorts, fourth pass

## Headline

- **Best new find: the Inflammation Atlas (Jiménez-Gracia 2026, Nat Med).** Its 149 KB sample sheet carries a per-patient `therapyResponse` for 208 immune-mediated-disease patients (R 106 / NR 102) across RA, psoriasis, psoriatic arthritis, Crohn's, UC and SLE, in open h5ad. This is the first large non-oncology drug-response cohort found in four passes. Caveat: the therapy is not named in the sheet or the paper text, and all labelled patients are `treatmentStatus = ongoing`.
- **Four smaller new cohorts have the label confirmed in open sample fields:** myeloma BCMA CAR-T infusion products (GSE277937, durable response 26 / not 14), melanoma checkpoint therapy (E-MTAB-13770, 22 patients), AML induction (GSE279904, CR 12 / refractory 10) and ICU survival in COVID-19 / influenza (GSE178404, 14 / 10).
- **Neurodegeneration is open after all:** SEA-AD on CELLxGENE has per-donor dementia status, ADNC, Braak, Thal and CERAD (89 donors), and two further Alzheimer snRNA sets carry Braak / CERAD.
- Everything else is severity / stage or disease-vs-healthy, or has a label I could not confirm.
- **Coverage fell short of the brief.** HTAN, Synapse, Single Cell Portal, the HCA portal, figshare and the COVID-19 Cell Atlas were not searched. The GEO sweep read sample fields for 1,061 series, chosen by title and summary keywords from 2,107 hits.

## How this was checked

- **CELLxGENE**: all 415 collections / 2,311 datasets from the curation API. Every human dataset with 20+ donors, a non-normal disease and a DOI / id not in the three earlier files (70 datasets, 46 collections) had its obs schema read through the explorer schema endpoint. This gives column names and classes, **not per-donor class counts**.
- **GEO**: 12 E-utilities queries (single-cell terms x severity / outcome / survival / responder / progression / infection / autoimmunity / transplant / neuro / organ disease / pregnancy-vaccine-ageing / named therapies; human, 2020-2026, 20+ samples) gave 2,231 series, 2,107 not in the earlier files. Of these, 1,087 mention single-cell terms plus an outcome word in the title or summary and are not cell-line / mouse / organoid titles; sample characteristics were tabulated for 1,061 of them. File sizes are from the GEO FTP listing.
- **Zenodo**: 37 REST queries, then 13 record pages. Two small files were read in memory: `INFLAMMATION_ATLAS_afterQC_sampleMetadata.csv` (149 KB) and the ECODA `README.md` (11 KB).
- **ArrayExpress / BioStudies**: 12 keyword searches (noisy), 5 sample sheets (SDRF) read.
- **Papers**: Europe PMC full text for Jiménez-Gracia 2026 only; GEO series summaries for the rest.
- No expression matrix, h5ad or RDS was opened or downloaded.
- CELLxGENE URLs below are the asset URLs returned by the API today; they change when a dataset is revised, so the dataset id is given too. GEO files sit under `https://ftp.ncbi.nlm.nih.gov/geo/series/GSExxxnnn/GSExxxxxx/suppl/`.
- GEO and ArrayExpress state no licence. CELLxGENE files are h5ad with author annotation; the raw-count layer was not checked per dataset.

## 1. Response to therapy (label type 1)

| # | Cohort | Disease / therapy | Timing | Label classes, per-patient counts | Where the label lives | Patients / samples / cells | Tissue, tech | Download, format, size | Counts / annotation | Access |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Jiménez-Gracia 2026, Nat Med, 10.1038/s41591-025-04126-3, PMID 41526507 (preprint 10.1101/2023.11.28.568839). In-house DoCTIS cohort `SCGT00` plus `SCGT00val` | Six immune-mediated diseases on treatment. **Therapy not named** in the sheet; the paper only says libraries pooled patients "with different response to treatment (not relevant in this study)" | All labelled patients are `treatmentStatus = ongoing`, sample ids end `_T0`. Whether T0 precedes the evaluated therapy is **not confirmed** | `therapyResponse` R / NR per patient: RA 24 / 24, plus RA validation set 16 / 16; psoriasis 19 / 13; psoriatic arthritis 16 / 16; Crohn's 12 / 14; UC 11 / 11; SLE 8 / 8. Total R 106, NR 102 | `INFLAMMATION_ATLAS_afterQC_sampleMetadata.csv`, columns `studyID`, `patientID`, `disease`, `therapyResponse`, `treatmentStatus`, `diseaseStatus` (**confirmed, tabulated**) | 208 labelled patients, one sample each. Whole atlas: 1,047 patients / samples, over 6.5M cells | PBMC; 10x 3' v3, genotype-multiplexed | Zenodo 10.5281/zenodo.14851902: `INFLAMMATION_ATLAS_main_afterQC.h5ad` (17.23 GB), `..._validation_afterQC.h5ad` (2.52 GB), `..._external_afterQC.h5ad` (2.09 GB), sample sheet (0.15 MB), `Supplementary_Table_1.xlsx` (0.1 MB). Which h5ad holds `SCGT00val` not checked | Raw counts not confirmed; annotation used in the paper, presence in the h5ad not checked | Open, CC-BY-4.0 |
| 2 | GSE277937, PMID 42275255 (authors not read) | Multiple myeloma, idecabtagene vicleucel (BCMA CAR-T) | **Infusion product** (bag washout), before infusion | `9 month_response`: DR 26, NDR 14 (classes not expanded in the record; probably durable vs non-durable response) | GEO sample field `9 month_response` (**confirmed**) | 40 products, one per patient by title (`CAR-<id>`); cells not stated | CAR-T infusion product; scRNA | `GSE277937_RAW.tar` (3.1 GB); contents not inspected. Custom reference with the CAR sequence also deposited | Not confirmed | Open. Pairs with the LBCL infusion-product cohorts (Li 2023, Deng 2020, Haradhvala) |
| 3 | ArrayExpress E-MTAB-13770, "scRNA-seq of human PBMCs and tumor-infiltrated lymphocytes from melanoma patients analysed prior to checkpoint inhibitor treatment", released 2024-04; paper not identified | Stage III-IV melanoma; nivolumab, pembrolizumab, ipilimumab, combinations (`clinical history`) | 39 of 46 samples **before treatment**; 7 on treatment | `response to treatment` per patient: TF 9, NR_nadj 6, NR_adj 4, R 3. **Codes are not defined in the sheet** (probably treatment failure / no recurrence, adjuvant or not / responder); read the paper before binarising | SDRF `Characteristics[response to treatment]`, `Characteristics[individual]` (**confirmed, tabulated**) | 22 patients / 46 samples (20 PBMC, 26 tumour CD45+) | Blood and tumour (lymph node, brain, skin); 10x | Per-sample `P<id>_PBMC.loom`, `P<id>_digest_CD45pos.loom`, plus `_matrix.mtx`, `_barcodes.tsv`, shared `genes.tsv`. 141 files; sizes not read. `https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/770/E-MTAB-13770/Files/` | Counts (mtx); no annotation file seen | Open |
| 4 | GSE279904, PMID 40691440 (authors not read) | AML, induction chemotherapy (GCLAC, 7+3, IAP and others, `treatment` field) | **Post-induction** marrow | `response`: CR 12, Refractory 10 | GEO sample field `response` (**confirmed**) | 22 patients / 22 samples | Bone marrow; scRNA | `GSE279904_RAW.tar` (625 MB); contents not inspected | Not confirmed | Open |
| 5 | Zenodo 10.5281/zenodo.24582729, "Progenitor-exhausted T Cell Dynamics and Tumor Immune Architecture Distinguish Immunotherapy Outcomes in NSCLC" (Cho, Lim, Hong, Choi). Tumour companion of the PBMC record 24585234 in cohorts3 | NSCLC, immune checkpoint blockade in the metastatic group | Paired pre and post treatment for the treated subset | Response label **not confirmed**; number of treated patients not stated | Inside the h5ad, not inspected | 100 individuals (healthy, stage 1-2, 3, 4) / 674,609 cells | Tumour and lung; 10x | `anndata_annotation.h5ad` (15.47 GB) | Described as processed with annotations | Open, CC-BY-4.0 |
| 6 | Zenodo 10.5281/zenodo.19890746, NIBIT-M4 trial (Ceccarelli et al.); paper not located | Melanoma, DNMT inhibitor + anti-CTLA-4, phase Ib | Longitudinal biopsies | Responders / non-responders per description; counts **not confirmed**. A phase Ib trial is unlikely to reach 20 patients | Not inspected | Not stated | Tumour; single-cell multiome | `snRNA.zip` (500 MB), `snATAC.zip` (1.28 GB), `ValidationCohort.zip` (161 MB), `VisiumHD.zip` (29.5 GB) | Not confirmed | Open, CC-BY-4.0 |
| 7 | Zenodo 10.5281/zenodo.21283102 (Chander), preprint 10.64898/2026.04.08.717307 | Multiple myeloma through induction and transplant; influenza and COVID mRNA vaccine response sub-cohorts | Diagnosis, induction, post-transplant | "Half of patients failed to mount IgG responses" to influenza vaccine; per-patient label **not confirmed**; cohort size not stated | Inside the tarball, not inspected | Not stated | Marrow and blood; scRNA | `data-multiple_myeloma.tar.gz` (9.03 GB) | Not confirmed | Open, CC-BY-4.0 |

## 2. Survival, death, relapse (label type 2)

| # | Cohort | Label classes, counts | Where the label lives | Timing | Patients / samples / cells | Tissue, tech | Download, format, size | Access |
|---|---|---|---|---|---|---|---|---|
| 1 | GSE178404, PMID 34529726 (authors not read) | `survival outcome`: Yes 14, No 10; `disease`: COVID-19 12, influenza 12 | GEO sample fields (**confirmed**) | ICU patients | 24 patients / 24 samples (one per patient by title) | PBMC; scRNA | `GSE178404_RAW.tar` (108 MB), contents not inspected | Open. Mixed-disease cohort: 12 per disease |
| 2 | Kim 2020, Nat Commun, PMID 32385277, GSE131907 | `tumor stage` per sample: I 24, IV 24, III 6, II 4 (early vs advanced; no survival field) | GEO sample fields `tumor stage`, `patient id` (**confirmed**); `Lung_Cancer_Feature_Summary.xlsx` (19 KB, not opened) | Mostly treatment-naive resections and metastasis biopsies | 44 patients / 58 samples / 208,506 cells | Lung tumour, normal lung, lymph node, brain metastasis, effusion; 10x | `GSE131907_Lung_Cancer_raw_UMI_matrix.txt.gz` (390 MB), `..._cell_annotation.txt.gz` (1.8 MB). Also a processed h5ad in Zenodo 25027005 (`KimN_2020_32385277whole_benchmark_analysis_ECODAprocessed.h5ad`, 1.87 GB, CC-BY-NC-4.0) | Open. Stage is confounded with sampled site |

No open cohort with survival or relapse follow-up and 20+ patients was found beyond these and the ones in the earlier files.

## 3. Severity, stage or pathology within patients (label type 3)

| # | Cohort | Label classes, counts | Where the label lives | Patients / samples / cells | Tissue, tech | Download, format, size | Access / note |
|---|---|---|---|---|---|---|---|
| 1 | SEA-AD, Gabitto 2024, Nat Neurosci, 10.1038/s41593-024-01774-5 (listed in cohorts.md without detail) | `Cognitive status`: Dementia / No dementia; `ADNC`: Not AD / Low / Intermediate / High; `Braak stage` 0 to VI; `Thal phase`; `CERAD score`; `APOE4 status`; `LATE-NC stage`; `Continuous Pseudo-progression Score`. Per-donor counts not visible ("Reference" marks the young reference donors) | obs columns (**confirmed** via schema) | 89 donors, 1,378,211 nuclei (MTG); 83 donors, 1,395,601 nuclei (DLPFC) | Cortex; snRNA 10x 3' v3 and multiome | MTG whole taxonomy, dataset `c2876b1b`: `https://datasets.cellxgene.cziscience.com/732b4aa7-e441-4196-b05e-127433425613.h5ad` (50.78 GB). DLPFC, dataset `6f7fd0f1`: `.../c2b49431-9288-4d94-8ca5-f6723b72217e.h5ad` (53.19 GB). 48 per-subclass files also exist (0.01 to 16.7 GB; 193 GB for all 50) | Open. Very large; the per-subclass files allow a lighter build |
| 2 | Microglia / perivascular macrophage atlas, 10.1038/s41588-026-02716-6, collection `f6ea32cb` | Fresh-tissue set: `CERAD`, `Braak`, `dementia` (numeric), `disease` (Alzheimer / other CNS disorder / normal). Frozen set: 40 `disease` combinations, no pathology columns | obs columns (**confirmed**) | 137 donors / 543,012 cells (fresh); 1,469 donors / 289,279 nuclei (frozen, in-silico sorted; probably the PsychAD donors already in cohorts2) | Prefrontal cortex; 10x 3'. **Myeloid cells only** | Dataset `440da0a0`: `.../952b77ff-4717-425e-b1e2-7257f49ad07c.h5ad` (5.25 GB); dataset `09642770`: `.../e1456d10-bc89-4d5e-aace-14a160f61d83.h5ad` (3.01 GB) | Open. Single lineage, so a weak bag |
| 3 | "Molecular Signatures of Resilience to Alzheimer's Disease", 10.1038/s41467-026-68920-4, collection `0d35c0fd` | `Disease.Group`: high / int / low; `Braak.stage` 0 to VI; `disease`: Alzheimer / normal; `APOE_class` | obs columns (**confirmed**) | 46 donors / 424,528 nuclei | Three cortical areas (BA9, BA7, BA17); snRNA 10x | Dataset `cff99df2`: `.../7bfa165b-b3af-4f84-9a89-ca22d3e093f3.h5ad` (6.47 GB) | Open. Class sizes not visible |
| 4 | GSE165080, PMIDs 35281000, 35716403, 36055412 (authors not read) | `disease severity` per sample: Moderate 13, Severe 12, Severe Recovery 12, asymptomatic 5, healthy 11; `disease duration` short 29 / long 13 | GEO sample fields (**confirmed**) | 53 samples (42 COVID-19, 11 healthy); no patient-id field, titles suggest one sample per person / 119,799 cells | PBMC; 10x | `GSE165080_matrix.mtx.gz` (1.0 GB), `_barcodes.tsv.gz` (911 KB), `_genes.tsv.gz` (446 KB), `_cell_batch.tsv.gz` (1.0 MB) | Open |
| 5 | GSE175450, PMID 35032429 (authors not read) | `disease severity`: mild 27, severe 27 libraries (PBMC and sorted CD38+ T cells per subject and phase); `disease phase` acute 31 / convalescent 23; also flu-like illness 16, HBV 8, healthy 12 libraries | GEO sample fields (**confirmed**); `GSE175450_cell_metadata_table.tsv.gz` (4.1 MB, not opened) | 50 patient ids over all groups; number of distinct COVID patients **not confirmed** (the summary says 13) | PBMC and CD38+ T cells; 10x 5', genotype-demultiplexed pools | `GSE175450_filtered_feature_bc_matrix.h5.tar.gz` (743 MB), `_cell_metadata_table.tsv.gz`, `_donor_ids.tsv.tar.gz` (5.1 MB) | Open. Probably below 20 distinct COVID patients; check the metadata table first |
| 6 | Lemsara et al., Zenodo 10.5281/zenodo.7928637 (2022) | Severe vs mild COVID-19 by need for mechanical ventilation (per description); per-cohort counts **not confirmed** | Not inspected (objects only; `age.csv`, `gender.csv` are tiny) | Four cohorts: Bonn and Berlin (Schulte-Schrepping 2020), Stanford (Wilk), Korea (Lee 2020); patient counts not stated | PBMC; 10x and BD Rhapsody (from memory) | `bonn.h5Seurat` (677 MB), `berlin.h5Seurat` (467 MB), `stanford.h5Seurat` (815 MB), `korean.h5Seurat` (322 MB); annotated `.rds` copies 0.9 to 2.5 GB | Open, CC-BY-4.0. h5Seurat is HDF5, readable with h5py but not AnnData. Gives an open route to Schulte-Schrepping, which the earlier files listed as EGA only |
| 7 | Paediatric cystic fibrosis BAL, 10.1016/j.mucimm.2026.03.012, collection `30704a65` | `severity`: mild / severe / healthy; `treatment`: untreated / ivacaftor / lumacaftor-ivacaftor / healthy | obs columns (**confirmed**) | 36 donors / 165,209 cells (macrophages) + two small files | Bronchoalveolar lavage; 10x 3' v3 | Dataset `862a4311`: `.../46aacd9c-08dd-4c92-b6a0-93b6ad7d34cf.h5ad` (1.96 GB); T/NK 0.08 GB; epithelial + immune 0.11 GB | Open. Class sizes not visible |
| 8 | Islet atlas, 10.1038/s44318-026-00744-w, collection `58e85c2f` | `disease`: normal / prediabetes / type 2 diabetes | obs columns (**confirmed**) | 48 donors / 245,878 cells | Pancreatic islets; 10x 3' | Dataset `e51bae9a`: `.../464a2c70-ebab-48c2-818d-be44c0a9c29e.h5ad` (5.87 GB) | Open. Class sizes not visible |
| 9 | Kuppe 2022, Nature, 10.1038/s41586-022-05060-x, collection `8191c283` (the PILOT "myocardial infarction" set) | `patient_group`: myogenic / ischemic / fibrotic; `disease`: MI / normal | obs columns (**confirmed**) | 20 donors / 191,795 nuclei | Left ventricle; snRNA 10x 3' v3 | Dataset `1c739a3e`: `.../4780eb7d-4c7c-4630-8705-471f0de8e27a.h5ad` (1.86 GB) | Open. Exactly at the 20-patient bar; three zones, class sizes not visible |
| 10 | GSE334857, PMID 42445202 (authors not read) | `severity` of the acute infection: Moderate 16, Severe 9 (long-COVID cohort with recovered controls; long-COVID status is in the sample titles only) | GEO sample field `severity` (**confirmed**) | 25 samples, one per person by title | Sorted memory CD4 T cells from PBMC | `GSE334857_RAW.tar` (36 MB) | Open. Single sorted population, very small |

## 4. Disease vs healthy control (label type 4)

Class sizes are not visible through the API, so the 30-per-class rule is unchecked for all of these.

| # | Cohort | Classes | Where the label lives | Donors / cells | Tissue, tech | Download, size | Note |
|---|---|---|---|---|---|---|---|
| 1 | Inflammation Atlas (row 1 of section 1) as a whole | healthy 338, SLE 180, COVID 145, RA 80, sepsis 47, CD 34, PsA 32, psoriasis 32, HNSCC 26, UC 22, 9 smaller groups | Sample sheet column `disease` (**confirmed, tabulated**) | 1,047 patients | PBMC; mixed 10x | As above, 21.84 GB | Built from Perez, COMBAT, Ren, Reyes and others already in the benchmark; only the in-house RA / psoriasis / PsA / IBD part is new. The sheet also carries `diseaseStatus` (COMBAT severity, Ren severity x progression, Perez flare 19 / managed 139) |
| 2 | Olfactory epithelium atlas, 10.64898/2026.06.10.731272, collection `8b35aa1f` | `condition`: Alzheimer's / Parkinson's / healthy | obs columns (**confirmed**) | 202 donors / 4,028,275 cells | Living olfactory epithelium; 10x Flex | Dataset `16c13603`: `.../1ff1c9c1-c51a-41ad-a980-f6502ecbe949.h5ad` (27.65 GB) | Open |
| 3 | Parkinson multi-region atlas, 10.64898/2026.03.05.709922, collection `16876983` | Parkinson disease / normal; no other clinical column | obs `disease` (**confirmed**) | 101 donors / 4,502,568 nuclei | Three brain regions; 10x multiome | Dataset `e88a8e7c`: `.../02e1d36f-3019-49c9-aa3d-3a7df7ae9fd8.h5ad` (34.0 GB) | May overlap the 97-donor Parkinson cohorts in cohorts2 / cohorts3 |
| 4 | Cerebellum eQTL atlas, 10.1038/s41588-026-02544-8, collection `b3ab2f02` | Essential tremor / normal | obs `disease` (**confirmed**) | 109 donors / 1,004,112 nuclei | Cerebellum; SPLiT-seq | Dataset `24921392`: `.../731e83e8-93ff-4018-84fd-61e7258d6d55.h5ad` (6.22 GB) | Open |
| 5 | Rexach 2024, Cell, 10.1016/j.cell.2024.08.019, collection `c53573b2` | Alzheimer / Pick disease / PSP / normal | obs `disease` (**confirmed**) | 40 donors / 432,555 nuclei | Three cortical regions; snRNA 10x | Dataset `ac0c6561`: `.../aa87f914-07e0-48aa-b915-8de906c95baf.h5ad` (4.99 GB) | About 10 donors per class if balanced |
| 6 | EBV and multiple sclerosis, 10.1126/sciimmunol.aei0178, collection `4f99649a` | `author_disease`: MS / demyelinating non-MS or possible MS / other non-MS / healthy | obs columns (**confirmed**) | 37 donors / 410,646 cells | Blood; 10x 5' | Dataset `e365d9c0`: `.../e0901976-d8b5-47bd-a7e3-b24a2b832e74.h5ad` (3.39 GB) | Open |

## 5. Method papers and benchmark deposits found this pass

| Deposit | What it holds | Use |
|---|---|---|
| ECODA, Halter, Andreatta, Carmona, 10.64898/2026.03.27.714811; Zenodo 10.5281/zenodo.25027005 (51.7 GB, **CC-BY-NC-4.0**) | 21 processed h5ad with `layers['counts']`: Adams IPF (3.70 GB), Bassez (0.76), Gong / Sound Life CMV (8.39), Kfoury prostate bone metastasis (0.58), Kim LUAD (1.87), Lee recurrent GBM (0.98), Pelka CRC (4.52), Smillie UC (1.13), Stephenson (3.34), Wu breast (1.01), Zhang TNBC (1.64), plus batch-effect versions of Ren, KPMP, Perez, Stephenson and a breast set | Ready-made h5ad for cohorts the earlier files had only as mtx, RDS or portal downloads (Smillie SCP259, Bassez, Zhang 2021 GSE169246, Pelka). Sample labels are in `benchmark_results.zip` (173 MB, not opened). Non-commercial licence |
| scPhase (Wu), Zenodo 10.5281/zenodo.18059900 (CC-BY-4.0) | `COVID19.tar.gz` (4.85 GB), `Age.tar.gz` (9.33), `AD.tar.gz` (3.73), `Lung.tar.gz` (4.26), `CRC.tar.gz` (4.25); five public cohorts, sources not named in the record | A MIL method with attention; contents and labels not inspected |
| Lemsara et al., Zenodo 7928637 | Section 3, row 6 | Cross-hospital COVID severity prediction, train Bonn + Berlin, test Stanford + Korea |

## 6. Ranked download list (top 25)

| Rank | Cohort | Label | Files | Size |
|---|---|---|---|---|
| 1 | Inflammation Atlas | Therapy response, 208 patients, confirmed | `https://zenodo.org/records/14851902`: three `INFLAMMATION_ATLAS_*_afterQC.h5ad` + `..._sampleMetadata.csv` | 21.84 GB |
| 2 | GSE277937 myeloma ide-cel products | 9-month response 26 / 14, confirmed | `GSE277937_RAW.tar` | 3.1 GB |
| 2b | E-MTAB-13770 melanoma | Response, 22 patients, confirmed (codes need the paper) | `https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/770/E-MTAB-13770/Files/`: `P*_PBMC.loom`, `P*_digest_CD45pos.loom`, `E-MTAB-13770.sdrf.txt` | not read |
| 3 | GSE279904 AML | CR 12 / refractory 10, confirmed | `GSE279904_RAW.tar` | 0.63 GB |
| 4 | GSE178404 ICU survival | Survived 14 / died 10, confirmed | `GSE178404_RAW.tar` | 0.11 GB |
| 5 | GSE165080 COVID | Severity, 42 patients, confirmed | `GSE165080_matrix.mtx.gz`, `_barcodes.tsv.gz`, `_genes.tsv.gz`, `_cell_batch.tsv.gz` | 1.0 GB |
| 6 | GSE131907 LUAD | Stage, 44 patients, confirmed | `GSE131907_Lung_Cancer_raw_UMI_matrix.txt.gz`, `_cell_annotation.txt.gz`, `_Feature_Summary.xlsx` | 0.39 GB |
| 7 | SEA-AD MTG | Dementia, ADNC, Braak; 89 donors | `https://datasets.cellxgene.cziscience.com/732b4aa7-e441-4196-b05e-127433425613.h5ad` | 50.78 GB |
| 8 | Alzheimer resilience | Braak, disease group; 46 donors | `.../7bfa165b-b3af-4f84-9a89-ca22d3e093f3.h5ad` | 6.47 GB |
| 9 | Microglia atlas, fresh | CERAD, Braak, dementia; 137 donors | `.../952b77ff-4717-425e-b1e2-7257f49ad07c.h5ad` | 5.25 GB |
| 10 | Lemsara COVID, four cohorts | Ventilation severity, not confirmed | `https://zenodo.org/records/7928637`: `bonn.h5Seurat`, `berlin.h5Seurat`, `stanford.h5Seurat`, `korean.h5Seurat` | 2.28 GB |
| 11 | Zenodo NSCLC tumour | Response, not confirmed; 100 individuals | `https://zenodo.org/records/24582729`: `anndata_annotation.h5ad` | 15.47 GB |
| 12 | Cystic fibrosis BAL | Mild / severe; 36 donors | `.../46aacd9c-08dd-4c92-b6a0-93b6ad7d34cf.h5ad` | 1.96 GB |
| 13 | GSE175450 COVID T cells | Mild / severe; patient count unclear | `GSE175450_filtered_feature_bc_matrix.h5.tar.gz`, `_cell_metadata_table.tsv.gz`, `_donor_ids.tsv.tar.gz` | 0.75 GB |
| 14 | Islet atlas | Normal / prediabetes / T2D; 48 donors | `.../464a2c70-ebab-48c2-818d-be44c0a9c29e.h5ad` | 5.87 GB |
| 15 | Kuppe MI | Three patient groups; 20 donors | `.../4780eb7d-4c7c-4630-8705-471f0de8e27a.h5ad` | 1.86 GB |
| 16 | Essential tremor cerebellum | Disease vs normal; 109 donors | `.../731e83e8-93ff-4018-84fd-61e7258d6d55.h5ad` | 6.22 GB |
| 17 | Rexach dementia | Four diagnoses; 40 donors | `.../aa87f914-07e0-48aa-b915-8de906c95baf.h5ad` | 4.99 GB |
| 18 | EBV / MS blood | MS vs others; 37 donors | `.../e0901976-d8b5-47bd-a7e3-b24a2b832e74.h5ad` | 3.39 GB |
| 19 | ECODA Smillie UC + Kim LUAD h5ad | UC vs healthy; stage | `https://zenodo.org/records/25027005`: `SmillieC_2019_31348891_...h5ad`, `KimN_2020_32385277whole_...h5ad`, `benchmark_results.zip` | 3.17 GB |
| 20 | Olfactory epithelium | AD / PD / healthy; 202 donors | `.../1ff1c9c1-c51a-41ad-a980-f6502ecbe949.h5ad` | 27.65 GB |
| 21 | Parkinson multi-region | PD vs normal; 101 donors | `.../02e1d36f-3019-49c9-aa3d-3a7df7ae9fd8.h5ad` | 34.0 GB |
| 22 | NIBIT-M4 melanoma | Response, not confirmed | `https://zenodo.org/records/19890746`: `snRNA.zip` | 0.5 GB |
| 23 | Myeloma vaccine response | Not confirmed | `https://zenodo.org/records/21283102`: `data-multiple_myeloma.tar.gz` | 9.03 GB |
| 24 | scPhase bundles | Not inspected | `https://zenodo.org/records/18059900`: five `*.tar.gz` | 26.43 GB |
| 25 | Kidney transplant rejection atlas | Rejection vs control, not confirmed | `https://zenodo.org/records/7566982`: `annotated_combined_adata_full.h5ad` | 5.10 GB |

Total about 238 GB plus E-MTAB-13770 (26 entries; 2b was added late). Ranks 1 to 6 are about 27 GB plus E-MTAB-13770 and hold every cohort whose label I confirmed in a sample-level table; SEA-AD alone is 51 GB.

## 7. Second tier: R-only or awkward formats

| Cohort | Label | Size | Files | Note |
|---|---|---|---|---|
| GSE266265, PMID 42161907, endometriosis atlas | `endometriosis grade`: non-ENDO 25, severe 20, mild 15 (GEO field, confirmed) | 60 patients / 466,371 cells | `GSE266265_EndoAtlas.rds` (39 GB) | Endometrium; R-only and very large |
| GSE169346 (no PMID), COVID antigen-presenting cells | `disease severity`: Severe 15, Moderate 8, Healthy 4 (samples, two time points) | 27 samples | Two Seurat `.Rds.gz` (2.1 and 1.8 GB); `RAW.tar` (773 MB) | Probably about 12 patients; sorted APCs |
| Lemsara Zenodo 7928637 | Section 3, row 6 | four cohorts | `*_annotated.rds` (0.9 to 2.5 GB) | The `.h5Seurat` copies avoid R |
| GSE131907 | Section 2, row 2 | 44 patients | `..._raw_UMI_matrix.rds.gz` (604 MB) | The txt.gz is the same data |
| Jafree et al., Zenodo 7566982, bioRxiv 10.1101/2022.10.28.514222 | CKD and transplant rejection vs control; per-donor label not confirmed | 217,411 cells; donors not stated | `combined_data.RData` (1.16 GB); also `annotated_combined_adata_full.h5ad` (5.10 GB) | Mostly re-used public data plus five graft nephrectomies |

## 8. Looked at and rejected

**Too few patients or classes (fields read)**
- GSE250023 (SLE, BNT162b2 vaccine responder 46 / non-responder 29 samples): 18 patients.
- GSE246525 (BNT162b2 high / low responders): 10 participants.
- GSE285647 (typhoid challenge, developed disease 9 / not 9): 18 labelled.
- GSE200119 (cardiac arrest, neurological outcome poor 10 / good 6): sorted cell fractions, 16 labelled.
- GSE199333 (FLT3 AML, gilteritinib sensitive 11 / unresponsive 9 samples): patient count not confirmed, likely below 20. `RAW.tar` 861 MB if someone wants to check.
- GSE166489 (MIS-C severe / moderate): 27 labelled samples including recovery repeats.
- GSE283746 (infant RSV / COVID severity): largest disease class 12, others 4 to 7.
- GSE157447 (HCV persistence vs clearance): 12 donors, plate-based cells.
- GSE158667 (peanut oral immunotherapy outcome): 12 patients.
- GSE195471 (AML, pembrolizumab + decitabine): 4 individuals.
- GSE346009 (MS, FLASH-seq): 3 donors.
- GSE192391 (severe COVID, deceased 13 / alive 12 samples at day 0 and 7): 18 patient ids, so about 12 COVID patients.
- GSE335480 (melanoma TIL therapy, clinical response in fields): 7 patients, Seurat RDS only.
- GSE189536 (kidney allograft rejection, TCMR / ABMR / none): 11 biopsies.
- GSE163668 (COVID, severe 6 / mild-moderate 12 / control 14 libraries), GSE155673 (severe 8 / moderate 6), GSE145926 (BAL, 13 patients), GSE147528 (Alzheimer Braak 0 / 2 / 6, 10 donors), GSE243238 (acral melanoma, clinical benefit 3 / 11), GSE277590 (prostate, 10 patients), GSE138474 (ovarian platinum response, 9 / 9 samples), GSE277430 (progressive MS 13 vs control 10 cases; diagnosis only).
- E-MTAB-12733 (melanoma anti-LAG3 + anti-PD-1): 6 patients. E-MTAB-12392 (longitudinal COVID): 6 patients. E-MTAB-9467 (dengue): 2 patients. E-MTAB-14364 (childhood ITP, chronic vs transient): 6 pooled libraries.
- Zenodo 17194840 (21 SJIA + 5 controls, h5ad "nometadata"); Zenodo 22177662 (psoriasis relapse, 4 patients).
- CELLxGENE: lethal COVID-19 lung atlas `e4c9ed14` (27 donors, all COVID cases fatal, so only disease vs control); type 1 diabetes islets `51544e44` (24 donors, three groups); Sjögren `21bbfaec` (25 donors); bronchopulmonary dysplasia `3a5dbf8a` (24 donors, four groups); myositis `bec32fb0` (22 donors, four groups); PSC / UC colon `75e35754` (22 donors); C9-ALS / FTD `aee9c366` (21 donors, three groups).

**No outcome column in the open file (CELLxGENE schema read)**
- HTAN MSK SCLC `62e8f058` (42 donors): `treatment` history only.
- Wu 2021 breast `dea97145` (26 donors): subtype, grade, treated / naive.
- CRC metastasis `1cbfb478` (29 donors): `Treatment` true / false only.
- HTAN MSK LUAD Treg `efd94500` (23 donors): stage, treated / naive.
- Gastric / Barrett atlas `a18474f4` (70 donors): diagnosis and stage mixed across conditions.
- Plaque atlas `db70986c` (73 donors): no symptomatic / asymptomatic column.
- Right atrial tissue `8c782494` (54 donors), myocarditis `328d71f0` (42 donors), LBCL marrow `26b5b4f6` (22 donors), brain vascular AD `433700dc` (30 donors), dermal fibroblast atlas `3c4f0970` (221 donors): diagnosis categories only, small or heterogeneous classes.

**Bulk, cultured or other modality despite the search hit**
- GSE328391 (TB household contacts, progressors 13): the series is the bulk arm; the scRNA arm was not located.
- GSE309698 (asthma exacerbation, 44 donors): epithelial cultures, bulk.
- GSE168017 (COVID ventilator-associated pneumonia, 25 patients): only bulk count files on GEO.
- GSE300470, GSE181709, GSE144494, GSE271517, GSE160306, GSE216037: bulk RNA-seq.

**Already covered under another accession**
- GSE211434: FELINE trial serial biopsies, same trial as GSE158724 (cohorts2). It does carry a finer `response` field (partial 30, stable 27, sustained 15, progressive 6, rebound 3 samples; 27 patients) and `counts.txt.gz` (536 MB), so it is a possible replacement, not a new cohort.
- GSE227136: Natri 2024 (cohorts2) on GEO.
- Zenodo 14234956 (Neuwirth & Malzl): re-processed public psoriasis, sarcoidosis, atopic dermatitis and UC sets.
- Zenodo 17977149 (uTILity, 28 studies, 420 patients, h5ad 10.07 GB): harmonised TIL + TCR collection of public cohorts; no response field mentioned in the record.

## 9. What I could not check

- **Not searched at all**: HTAN data portal, Synapse, Single Cell Portal, HCA data portal, figshare, the COVID-19 Cell Atlas, PsychENCODE / AMP-AD portals. AMP-AD ROSMAP sets were not re-examined; SEA-AD and the three CELLxGENE Alzheimer sets are the open alternatives found.
- **GEO**: 1,061 of 2,107 keyword-matched series had their sample fields read; the other 1,046 were dropped on title / summary wording without a look. The sample-field tabulation only catches labels stored there, not in supplementary tables. Series with labels in a metadata file are missed by design.
- **Per-donor class counts** for every CELLxGENE row: the schema endpoint gives classes only. The 6-per-class rule is therefore unverified for sections 3 and 4.
- **Inflammation Atlas**: therapy identity, timing of the T0 sample relative to treatment, which h5ad holds each study, and whether X is raw counts. `Supplementary_Table_1.xlsx` (0.1 MB) in the record probably answers the first two and was not opened.
- **E-MTAB-13770**: the meaning of TF / NR_adj / NR_nadj / R, the paper, and file sizes.
- **`RAW.tar` contents** for GSE277937, GSE279904 and GSE178404 were not listed, and one-sample-per-patient for GSE277937 and GSE178404 is inferred from sample titles.
- **Zenodo full-text search** stays weak; 24 of 37 queries returned 4 hits or fewer and two were rate-limited (dengue, malaria).
- **ArrayExpress** keyword search returned mostly irrelevant studies; no systematic sweep of E-MTAB single-cell studies was possible.
- First authors for PMIDs 42275255, 40691440, 34529726, 42445202, 35032429, 35281000 and 42161907 were not read.

Sources:
- [CELLxGENE curation API](https://api.cellxgene.cziscience.com/curation/v1/collections)
- [GEO series records](https://www.ncbi.nlm.nih.gov/geo/) and [GEO FTP listings](https://ftp.ncbi.nlm.nih.gov/geo/series/)
- Zenodo records [14851902](https://zenodo.org/records/14851902), [25027005](https://zenodo.org/records/25027005), [7928637](https://zenodo.org/records/7928637), [24582729](https://zenodo.org/records/24582729), [19890746](https://zenodo.org/records/19890746), [21283102](https://zenodo.org/records/21283102), [18059900](https://zenodo.org/records/18059900), [7566982](https://zenodo.org/records/7566982), [17977149](https://zenodo.org/records/17977149), [14234956](https://zenodo.org/records/14234956)
- [Jiménez-Gracia 2026, Nat Med](https://europepmc.org/article/PMC/PMC12920142)
- [ArrayExpress E-MTAB-13770](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-13770)
