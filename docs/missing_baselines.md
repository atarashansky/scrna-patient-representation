# Missing baselines: literature review

Compiled 2026-12-26 from web pages and bibliographic records opened on that day. Nothing was downloaded into the repo and
nothing was run. This page complements `docs/mil_methods.md` (MIL and single-cell patient-level methods) and
`docs/fm_baselines.md` (cell foundation models); items already analysed there are only referenced, not repeated.

**Verification marks**

- **[X]** bibliographic record retrieved from the Crossref API on 2026-12-26 (title, first authors, venue, volume, DOI).
- **[P]** the paper's own page (bioRxiv full text, arXiv abstract, PMC, publisher page, PDF) was opened and read.
- **[C]** the official repository or model card page was opened.
- **[S]** seen only in a search-result listing or a secondary page. Treat as unverified.
- **UNVERIFIED** could not be confirmed at all in this session; never cite without checking.

Statements about what a paper found come from the pages marked [P]. Pages were read through an automatic summariser, so
every number quoted here should be re-read in the source before it goes into a manuscript.

## 0. What the benchmark already covers (checked in the code, not reported as missing)

From `bench.py`, `spr/methods.py`, `spr/baselines2.py`, `spr/mil*.py` and `results/v2.csv`:

| Family | Present |
|---|---|
| Simple | `pseudobulk`, `pca_mean`, `composition` (CLR), `ct_pseudobulk`, `ct_pca_concat`, `qc`, best-k single features |
| Classifier heads | L2 logistic regression (inner-CV C), `+rf`, `+gb`, late fusion |
| Distribution / distance | `gloscope` (kNN-KL + MDS), `pilot` (entropic OT on proportions), `kme` (random-Fourier kernel mean embedding, i.e. MMD), sliced Wasserstein (only as a block of `ours_v2`) |
| Factor | `mfa_ct` (MOFAcell-style, SVD instead of the Bayesian model) |
| Learned label-free | parametric UMAP, parametric MiCS |
| Foundation models | Geneformer V1/V2/V2-316M/V2-cancer, scGPT, UCE 4-layer, Census scVI: mean, per cell type, per-cell MLP, ABMIL on embeddings, Geneformer fine-tuning |
| MIL | mean, max, ABMIL, gated, transformer, CLAM, DSMIL, DTFD, ACMIL, AEM, RECIPE, MixMIL, Hier-MIL CTA/HA, ScRAT, CloudPred, ProtoCell4P, scMILD, CellCnn, cell-type attention variants |
| Prior knowledge | per-cell pathway scores (`@path`), ligand-receptor block (only inside `ours_v1`) |

Mapping worth stating in the paper instead of adding code: DeepSets = `mil_mean`; Set Transformer / ScRAT-style =
`mil_trans`, `sc_scrat`; PaSCient architecture, MultiMIL head, scAGG = existing MIL variants (see `docs/mil_methods.md`);
ECODA (Halter et al. 2026) = `composition`; scLKME / CKME = `kme` with landmarks instead of random features;
K-means-fraction embeddings (the scSet paper's baseline) = the k-means state tables.

## 1. MUST: reviewers are likely to ask

| # | Method | Why | Effort here |
|---|---|---|---|
| M1 | **MrVI** | In every sample-representation comparison found (SPARE/patpy, ECODA paper, scSLIDE). Nature Methods 2025. | Medium-high: needs scvi-tools (JAX/torch), GPU, per-fold or transductive fit |
| M2 | **scPoli** | Same comparisons, plus the PULSAR paper's baseline. Nature Methods 2023. | Medium-high: needs scArches, per-fold query mapping |
| M3 | **scSLIDE** (landmark density + PLS) | Published in Cell (2026) from a very visible lab; claims large gains over MrVI, scPoli, PILOT and proportions for case-control prediction. | Low-medium: R package only, but the core is ~80 lines |
| M4 | **CNA neighbourhood-abundance matrix (NAM) PCs** | The standard phenotype-association tool in clinical immunology scRNA papers; label-free sample representation; same family as Milo / MELD / DA-seq. | Low: ~50 lines on the existing kNN graph |
| M5 | **PULSAR** (donor-level foundation model) | The only patient-level foundation model found with public weights (MIT). Takes UCE cell embeddings, which the repo already computes. | Low-medium: weights download + 87 M-parameter transformer |
| M6 | **scFoundation** (cell FM) | Used as a baseline in three patient-level studies found (cancer-outcome benchmark, MIL2Het, CAR-T preprint). Already ranked 5 in `docs/fm_baselines.md`, not yet run. | Medium (see that page); non-commercial weights |
| M7 | **Cell-level tree classifier + vote (PRECISE)** | The best single-cell model in the one independent cross-cohort immunotherapy benchmark found; XGBoost on cells, Boruta inside folds, patient score = share of cells called responder. | Low: `pca~cellmlp` exists; swap in gradient-boosted trees on genes + in-fold selection |
| M8 | **scITD** (tensor decomposition) | Nature Biotechnology 2024; in the ECODA comparison; the named representative of tensor methods. | Low: R only, but Tucker/HOSVD of the donor x gene x cell-type tensor is ~60 lines; inputs are the existing `ct_pseudobulk` |

Details and citations for each follow in sections 3 to 6.

## 2. Existing benchmarks and how this one differs

### 2.1 Benchmarks of sample-level representations (unsupervised scoring)

**SPARE** — Shitov V, Dehkordi MM, Luecken MD. "Benchmarking Sample Representations from Single-Cell Data: Metrics for
Biologically Meaningful Embeddings." ICLR 2025 Workshop LMRL. OpenReview id IoRv5afWtb. [P: ML Anthology entry and ICLR
listing; the PDF itself is behind a browser check and was **not** read.] No DOI found; no journal or bioRxiv version found.
- Eight methods, five datasets, three application-inspired metrics, several preprocessing regimes (abstract).
- Abstract conclusion: the density-based **GloScope** is best on most datasets.
- The list of eight methods is **UNVERIFIED**. The patpy package (github.com/lueckenlab/patpy) [C] wraps pseudobulk,
  grouped pseudobulk, cell-group composition, MOFA, PILOT, GloScope, scPoli, MrVI, PhEMD, DiffusionEMD, WassersteinTSNE,
  and (supervised) MixMIL, PaSCient, PULSAR; its README says a preprint is "coming soon".
- patpy tutorial on the COMBAT cohort [P]: total score CLR composition 0.56, GloScope 0.49, grouped pseudobulk 0.45,
  pseudobulk 0.42, PILOT 0.42, raw composition 0.38, MOFA 0.37, random vector 0.24. Metrics: kNN prediction of clinical
  covariates, batch mixing, pseudotime-outcome correlation. No cross-validated classifier.

**ECODA paper** — Halter C, Andreatta M, Carmona SJ. "Cell type composition drives patient stratification in single-cell
RNA-seq cohorts." bioRxiv, posted 2026-03-31, doi:10.64898/2026.03.27.714811. [X][P] Crossref also lists a peer-review
record under a slightly different title (10.15252/rc.2026068752), so a journal version may be in review.
- Methods (preprint text): MOFA+, scITD, GloScope, GloProp, MrVI, PILOT, scPoli; baselines pseudobulk and ECODA (CLR
  cell-type proportions + PCA); shuffled-label negative control. The repository README [C] lists nine methods, adding
  PILOT-GM-VAE and QOT, and 23 reference cohorts; the preprint text read here describes 11 cohorts, 697 individuals.
- Metrics: ANOSIM, graph modularity, ARI (README adds silhouette and LISI). All unsupervised separation of known groups.
- Result: ECODA first, GloProp second, pseudobulk third, then GloScope, MOFA+, MrVI, scPoli; PILOT and scITD lowest. No
  numeric table in the text read. Pseudobulk separated batch more than biology on a multi-study dataset.
- Code: github.com/carmonalab/ECODA_paper (R + Python via Pixi), github.com/carmonalab/scECODA (R).

**scSLIDE paper's comparison** — see M3. Case-control McFadden pseudo-R2 0.701 for scSLIDE against 0.189 to 0.330 for
MrVI, scPoli, PILOT, an unsupervised variant and proportions; run by the method's authors on two Alzheimer cohorts. [P]

### 2.2 Benchmarks of supervised patient-outcome prediction

**Foundation models for cancer outcomes** — "Empirical Evaluation of Single-Cell Foundation Models for Predicting Cancer
Outcomes." bioRxiv, posted 2025-11-03, doi:10.1101/2025.10.31.685892. [X][P] Authors: the bioRxiv page read gave
Elmarakeby H, Roman A, Johri S, Van Allen EM; Crossref gives Roman, Johri, Conci, Van Allen et al. **Author order not
settled; check before citing.** Code: github.com/marakeby/scFM_eval [P, not opened].
- Nine model variants: Geneformer V1, V1 continual, V2, V2 cancer, V2-316M; scGPT and scGPT cancer; scFoundation;
  SCimilarity; CellPLM. Baselines: 4,096 HVG, 100 PCs, scVI (100-d).
- Cell-to-patient aggregation: majority vote of a cell classifier, pseudobulk mean + random forest, attention MIL.
- Four cohorts (Bassez 2021 breast; Kim 2020, Qian 2020, Maynard 2020 lung), five or six binary tasks, roughly 16 to 63
  patients per task, patient-grouped 4- or 5-fold CV.
- Findings: HVG pseudobulk had the best mean AUPRC (about 0.90); foundation models gave "limited advantages"; MIL slightly
  ahead of pseudobulk and majority vote on average (AUPRC 0.866 / 0.844 / 0.842); fine-tuning Geneformer V1 did not differ
  significantly from frozen embeddings; model size did not predict performance.
- **This is the closest published study to ours.** Differences: 4 cohorts against 30; one MIL variant against ~26; no
  dedicated sample-representation methods (GloScope, PILOT, MrVI, scPoli), no composition or per-cell-type baselines, no
  UCE; single CV split without repeats.

**Immunotherapy response, cross-cohort** — Liang Y, Chhuo L, Argha A, Farbehi N, Chen L, Alizadehsani R, Hosseinzadeh M,
Yang M, Porntaveetus T, Ye Y, Alinejad-Rokny H. "Transcriptomic Models for Immunotherapy Response Prediction Show Limited
Cross-cohort Generalisability." arXiv:2604.05478 (v1 7 Apr 2026). [P: abstract page and v1 PDF text]
- Nine published models applied to unseen cohorts. scRNA-seq models: **PRECISE, DeepGeneX, Tres, scCURE**; bulk models:
  COMPASS, IRNet, NetBio, IKCScore, TNBC-ICI. scRNA test cohorts: Gondal, Franken, Luoma, Reinstein.
- PRECISE was the strongest (AUC 0.45 to 0.87 across cohorts); scCURE AUC 0.50 to 0.67; Tres AUC 0.34 to 0.66; overall
  "modest", bulk models near chance.
- Difference from ours: transfer of frozen published models across cohorts, immunotherapy only, no generic baselines.

**Comparisons inside method papers** (authors of the winning method ran them): Hier-MIL, MIL2Het, PaSCient are summarised
in `docs/mil_methods.md`. New ones read today:
- PULSAR [P]: donor-level disease classification over 2,804 donors from 41 PBMC studies; accuracy aligned PULSAR 0.954,
  zero-shot PULSAR 0.921, pseudobulk 0.893, scPoli 0.729, cell-type composition 0.720.
- scSet [P]: baselines pseudobulk average, cell-type fractions, cell-type means, fractions + means, K-means embeddings
  (K = 30, 60), ABMIL; weighted F1 on lung atlas (dataset-grouped 10-fold CV), lupus (162 + 99), COVID-19 (24 + 102).
- PHASE / scPhase [P: preprint]: baselines CloudPred, Deep Sets, linear, two mixture models (i.e. the CloudPred paper's
  set); COVID-19 severity over 560 individuals from 12 cohorts.
- MultiMIL (bioRxiv 10.1101/2024.07.29.605625) includes a comparison pipeline of sample-level strategies; full text
  returned HTTP 403 today, so the method list is **UNVERIFIED**.

### 2.3 Related benchmarks at cell level or not confirmed

- "Benchmarking single-cell foundation models reveals an advantage in the low-data regime for cell-type and disease-state
  prediction": four models, 868 disease-prediction tasks from 82 datasets, donor-separated splits; simple gene-expression
  baselines match or beat the models with abundant labels, TranscriptFormer ahead with few labels. **UNVERIFIED** [S]:
  seen only through authors' social-media posts and a ResearchGate listing; no DOI, authors or venue confirmed. The
  description suggests cell-level labels with donor-held-out splits, not patient-level prediction.
- Hou S, Yang P, Ma W, Wang JX, Zhou X. "A unified framework enables accessible deployment and comprehensive benchmarking
  of single-cell foundation models." bioRxiv, posted 2026-01-07, doi:10.64898/2026.01.06.698060. [P: abstract only]
  Thirteen models, more than fifty datasets; patient-level tasks not confirmed.
- Souza H, Mehta P. "Parameter-free representations outperform single-cell foundation models on downstream benchmarks."
  bioRxiv doi:10.64898/2026.02.11.705358; arXiv:2602.16696 (later title "Simple models outperform..."). [P] Cell-level
  only (infected vs uninfected cells); not a patient-level study.
- Muhire J. "Donor-Aware scRNA-seq Benchmarks for IBD Classification." arXiv:2605.03281 (5 May 2026). [P] Single-author
  preprint; CLR composition with boosted trees against a dependency-embedding model and scVI on 30 and 71 donors; "no
  inter-method comparison reached statistical significance".
- TEDDY (Chevalier et al., arXiv:2503.03485) [P: abstract] evaluates disease state of held-out donors; baselines and
  weight availability not confirmed.

### 2.4 How this benchmark differs

No study found today combines all of: (a) supervised, repeated, patient-level cross-validation with AUROC; (b) tens of
cohorts; (c) classical, MIL, sample-representation and foundation-model families on the same splits. The unsupervised
benchmarks (SPARE, ECODA) cover the sample-representation family on 5 to 23 cohorts without a classifier; the cancer-outcome
benchmark covers foundation models with three aggregations on 4 cohorts; the immunotherapy benchmark covers frozen published
models. Two consistent messages across them that our results should be compared against: CLR composition and pseudobulk are
hard to beat, and foundation-model embeddings do not clearly help at patient level.

The gap this creates for us: the unsupervised benchmarks all include **MrVI, scPoli, MOFA+, scITD**, and we have none of
the four in their original form (only the MOFAcell-style SVD).

## 3. Dedicated sample-representation methods

| Method | Citation | One line | Code | Input | Sup. | Effort | Priority |
|---|---|---|---|---|---|---|---|
| **MrVI** | Boyeau P, Hong J, Gayoso A, Kim M, et al. Nat Methods 22:2264-2274 (2025), doi:10.1038/s41592-025-02808-x [X] | Hierarchical VAE; sample-sample distances from counterfactual decoding per cell | scvi-tools (Python) | counts, sample ids; GPU | no | Medium-high: new dependency, transductive (fit on all cells without labels) or refit per fold; distances -> MDS or kernel classifier | **MUST** |
| **scPoli** | De Donno C, Hediyeh-Zadeh S, Moinfar AA, Wagenstetter M, et al. Nat Methods 20:1683-1692 (2023), doi:10.1038/s41592-023-02035-2 [X] | Conditional VAE with a learned embedding per sample | scArches (Python) | counts, sample ids, optional cell types; GPU | no | Medium-high: same remarks as MrVI | **MUST** |
| **scSLIDE** | Jiang L, Tan ZC, Grabski IN, Hao Y, et al. Cell (2026), doi:10.1016/j.cell.2026.10.018 [X]; preprint doi:10.64898/2025.12.10.693462 [X][P] | ~5,000 landmark cells by leverage-score sketching; per-sample density around landmarks; chi-square residuals; optional supervised PLS "state" embedding | github.com/satijalab/scSLIDE (R) [P] | PCs, sample ids | both variants | Low-medium: landmarks + kNN counts + residuals ~50 lines; PLS via scikit-learn inside folds | **MUST** |
| **CNA** | Reshef YA, Rumker L, Kang JB, Nathan A, et al. Nat Biotechnol 40:355-363 (2022), doi:10.1038/s41587-021-01066-4 [X] | Neighbourhood abundance matrix (samples x neighbourhoods) by random walk on the cell kNN graph; its PCs describe samples | github.com/immunogenomics/cna (Python, GPL-3.0) [C] | kNN graph on PCs, sample ids | no (association test is supervised) | Low: ~50 lines; re-implement to avoid GPL and scanpy | **MUST** |
| **scITD** | Mitchel J, Gordon MG, Perez RK, Biederstedt E, et al. Nat Biotechnol 43:1192-1201, doi:10.1038/s41587-024-02411-z [X] | Tucker decomposition of the donor x gene x cell-type pseudobulk tensor; donor scores per multicellular factor | github.com/kharchenkolab/scITD (R only) [C] | per-cell-type pseudobulk | no | Low: HOSVD + rotation in numpy ~60 lines; say "scITD-like" unless checked against the R output | **MUST** |
| MOFA+ / MOFAcell (Bayesian) | Argelaguet R, Arnol D, Bredikhin D, Deloro Y, et al. Genome Biol 21 (2020), doi:10.1186/s13059-020-02015-1 [X]; Ramirez Flores RO, Lanzer JD, Dimitrov D, Velten B, et al. eLife 12 (2023), doi:10.7554/eLife.93161 [X] | Group factor analysis with one view per cell type | mofapy2; MOFAcell in LIANA+ (Python; **not opened today**) | per-cell-type pseudobulk | no | Low with mofapy2 (new dependency); current `mfa_ct` is an SVD stand-in | SHOULD: replace or confirm the stand-in, since both unsupervised benchmarks use the real model |
| GloProp | Introduced as a GloScope variant in Halter et al. 2026 [P] | Symmetrised KL between cell-type proportion vectors | in ECODA_paper repo | cell types | no | ~15 lines | SHOULD (second in their ranking, trivial) |
| QOT | Wang Z, Zhan Q, Yang S, Mu S, et al. Brief Bioinform 26:bbae713, doi:10.1093/bib/bbae713 [X] | Per-sample GMM, then OT between mixtures | Python per the paper (**repo not opened**) | PCs | no | ~80 lines | SKIP: same family as `pilot` and `gloscope`; add only if OT coverage is questioned |
| PhEMD | Chen WS, Zivanovic N, van Dijk D, Wolf G, et al. Nat Methods 17:302-310 (2020), doi:10.1038/s41592-019-0689-z [X] | EMD between cluster histograms with PHATE ground distance | R; port in patpy | PCs | no | Medium | SKIP: covered by `pilot` (see `mil_methods.md`) |
| DiffusionEMD | Tong A, Huguet G, et al., ICML 2021. **UNVERIFIED** (Crossref returned only a 2022 ICASSP follow-up, doi:10.1109/ICASSP43922.2022.9746556 [X]) | Multiscale diffusion embedding whose L1 distance approximates EMD | Python (not opened) | kNN graph | no | Medium | SKIP: OT family |
| Sliced Wasserstein (standalone) | no single-cell reference paper found | Quantiles along random projections | in `spr/methods.py::_sliced` | PCs | no | Zero: register the existing block as its own method | SHOULD (free) |
| scLKME | Yi H, Stanley N. bioRxiv doi:10.1101/2023.11.13.566846 [X]; github.com/CompCy-lab/scLKME (Python, MIT) [C] | Kernel mean embedding against sketched landmark cells | yes | PCs | no | ~30 lines | SKIP as separate method: equals `kme` up to the feature map; cite it for `kme` |
| CKME | Shan S, Baskaran VA, Yi H, Ranek J, et al. ACM BCB 2022, doi:10.1145/3535508.3545538 [X] | Kernel mean embedding + linear classifier for cell-set classification (cytometry) | not opened | features | yes | - | SKIP: cite for `kme` |
| DIALOGUE | Jerby-Arnon L, Regev A. Nat Biotechnol 40:1467-1477 (2022), doi:10.1038/s41587-022-01288-0 [X] | Multicellular programs: penalised CCA across cell types' sample-level PCA means | R; a Python version exists in pertpy (**not confirmed today**) | per-cell-type PC means | no | Medium: multi-set CCA ~80 lines | SHOULD (low): overlaps scITD / MOFAcell |
| MELD | Burkhardt DB, Stanley JS, Tong A, Perdigoto AL, et al. Nat Biotechnol 39:619-629 (2021), doi:10.1038/s41587-020-00803-5 [X] | Graph-smoothed sample densities per cell | Python | kNN graph | no | Low | SKIP as separate: the per-sample density matrix is the CNA / scSLIDE representation |
| Milo | Dann E, Henderson NC, Teichmann SA, Morgan MD, Marioni JC. Nat Biotechnol 40:245-253 (2022), doi:10.1038/s41587-021-01033-z [X] | Counts per sample in kNN neighbourhoods + NB test | R; Python in pertpy [P: API page shows `pt.tl.Milo`] | kNN graph | test is supervised | Low | SKIP as separate: neighbourhood-count matrix = same family as CNA. A fold-internal "DA neighbourhoods -> counts" classifier is a possible variant |
| DA-seq | Zhao J, Jaffe A, Li H, Lindenbaum O, et al. PNAS 118:e2100293118 (2021), doi:10.1073/pnas.2100293118 [X] | Multi-scale kNN label ratios + logistic regression per cell | R | kNN graph, labels | yes (cell level) | - | SKIP: cell-level DA tool |
| scDist | Nicol PB, Paulson D, Qian G, Liu XS, et al. Nat Commun 15 (2024), doi:10.1038/s41467-024-51649-3 [X] | Mixed-model distance between conditions per cell type | R | counts, cell types | test | - | SKIP: ranks cell types, gives no patient score |
| Augur | Skinnider MA, Squair JW, Kathe C, Anderson MA, et al. Nat Biotechnol 39:30-34 (2021), doi:10.1038/s41587-020-0605-1 [X] | Per-cell-type cell classifier AUC to prioritise cell types | R; pertpy (**not confirmed today**) | counts, cell types | yes (cell level) | - | SKIP: not a patient predictor; scSLIDE compares against it for prioritisation only |
| tinydenseR | "Sample-level modeling of single-cell data at scale with tinydenseR": only peer-review records seen (10.15252/rc.2026598437) [X]. Authors, venue, content **UNVERIFIED** | - | - | - | - | - | Look up before deciding |

Notes on MrVI and scPoli. Both learn sample-specific parameters, so a test patient has no representation unless the model
saw its cells. Fitting once on all cells without labels is label-free and is how the published benchmarks use them; it is
transductive and should be labelled as such next to inductive methods (`inductive.py` exists for this distinction). Both
need packages that depend on anndata, which `REPRODUCE.md` currently excludes: run them in a separate environment that
writes `runs/blocks/<cohort>.extra_*.npz`, which `bench.py` already picks up.

## 4. Supervised patient classifiers

| Method | Citation | One line | Code | Input | Effort | Priority |
|---|---|---|---|---|---|---|
| **PRECISE** | Pinhasi A, Yizhak K. npj Precis Oncol 9 (2025), doi:10.1038/s41698-025-00883-z [X]; preprint doi:10.1101/2024.11.16.623986 [X][P] | XGBoost on cells labelled with the sample's response; Boruta selection inside each leave-one-out fold; patient score = share of cells predicted responder (AUC 0.84, 0.89 with Boruta, 48 melanoma samples) | no repository on the page read | log-normalised genes | Low: gradient-boosted trees on HVG per cell + vote; Boruta can be replaced by in-fold importance filtering, state the departure | **MUST** |
| scPhase (PHASE) | Wu Q, Ding J, He R, Hui L, et al. Genome Med 18 (2026), doi:10.1186/s13073-026-01598-x [X]; preprint doi:10.1101/2024.10.31.619327 [X][P] | 5,000 HVG -> linear 256 -> transformer encoder over cells -> gated attention MIL | github.com/wuqinhua/PHASE [P] | HVG | Low: `mil_trans` followed by gated pooling, HVG input; lr 1e-5, 300 epochs in the preprint | SHOULD: a baseline in MIL2Het |
| scSet | Boiarsky R, Wenckstern J, Haradhvala NJ, Getz G, Sontag D. bioRxiv doi:10.1101/2025.08.21.671613 (25 Aug 2025) [X][P] | Set transformer encoder + conditional diffusion decoder, self-supervised on 7,342 Census samples (14-d scVI cell latents); linear probe or fine-tune | github.com/clinicalml/scset [P]; **pretrained weights not confirmed** | Census scVI embeddings (the repo has `scvi_census`; the 14-d latent variant needs checking) | Medium if weights exist, high if pretraining is needed | SHOULD: second patient-level pretrained model after PULSAR |
| mcBERT | von Querfurth B, Lohmöller J, Pennekamp J, Bleckwehl T, Kramann R, Wehrle K, Hayat S. bioRxiv doi:10.1101/2024.11.04.621897 [X][P: abstract]; LMRL workshop ICLR 2025 [S] | data2vec-style pretraining over cells of a patient, mean pooling, contrastive fine-tuning on disease labels; 1,223 individuals | github.com/COMSYS/mcBERT [S]; weights not confirmed | HVG | High | SKIP unless weights are released |
| TissueFormer | Benjamin, Zador. BMC Bioinformatics 27 (2026), doi:10.1186/s12859-026-06490-4 [X]; preprint doi:10.1101/2025.08.17.670735 [X][P] | Geneformer encoder per cell + 6 transformer layers over cells + mean + linear; trained end to end | repository URL on the page was garbled; not confirmed | Geneformer tokens; large GPU | High | SKIP: the preprint read evaluates mouse cortical areas only (the journal version, not opened, may add COVID-19); `geneformer_v2~finetune` and `mil_trans@geneformer_v2` cover the idea |
| DeepSets++ with CDANN + centre loss | Perez M, Hong J, Zweig A, Azizi E. bioRxiv doi:10.1101/2025.09.22.677881 (25 Sep 2025) [X][P] | Domain-adversarial patient encoder for held-out sites | none on the page | genes or PCs, domain labels | Medium | SKIP for within-cohort CV; relevant if held-out-site splits are added |
| tcellMIL | Tsui KCY, Rodrigues KB, Zhan X, Chen Y, (list truncated). NeurIPS 2025 workshop AI4D3 [S]; PDF too large to fetch | Attention MIL on regulon activities; 64 CAR-T products | not confirmed | regulon scores | Medium | SKIP: workshop paper; `mil_abmil@path` is the analogue |
| scCURE | Zou X, Liu Y, Wang M, Zou J, et al. Cell Rep Methods 3:100643 (2023), doi:10.1016/j.crmeth.2023.100643 [X] | Separates changed from unchanged cells under immunotherapy, then predicts outcome | not opened | pre/post samples | - | SKIP: immunotherapy-specific; AUC 0.50 to 0.67 in Liang et al. |
| DeepGeneX | 2022 per Liang et al. [P]; own citation **UNVERIFIED** | Neural net with recursive feature elimination to a small gene panel | - | - | - | SKIP |
| Tres | 2022 per Liang et al. [P]; own citation **UNVERIFIED** | Fixed T-cell resilience signature | - | - | - | SKIP: fixed signature, near chance in Liang et al. |
| scSurvival | Ren T, Zhao F, Chen C, Zhou, et al. Cancer Discov 16:931-952 (2026), doi:10.1158/2159-8290.CD-25-0965 [X]; page not opened | MIL-style Cox model at cell resolution | not checked | survival times | - | SKIP unless survival endpoints are added |
| PENCIL | Ren T, Chen C, Danilov AV, Liu S, et al. Nat Mach Intell 5:528-541 (2023), doi:10.1038/s42256-023-00656-y [X] | Cell classifier with a learned reject option + gene selection; cells inherit sample labels | Python (not opened) | genes | Medium | SKIP or late: selects phenotype-associated cells; a patient score would be our own construction |
| HiDDEN | Goeva A, Dolan MJ, Luu J, Garcia E, et al. Nat Commun 15 (2024), doi:10.1038/s41467-024-53666-8 [X] | Refines case/control labels per cell | not opened | PCs | Low | SKIP: label refinement, no patient score |
| CellPhenoX | Young J, Inamo J, Caterer Z, Krishna R, et al. Adv Sci 12 (2025), doi:10.1002/advs.202503289 [X]; page not opened | Classifier + SHAP on neighbourhood-abundance latent dimensions to score cells | not opened | NAM PCs | - | SKIP: built on the CNA representation (M4), output is per cell |
| scDisInFact | Zhang Z, Zhao X, Bindra M, Qiu P, Zhang X. Nat Commun 15 (2024), doi:10.1038/s41467-024-45227-w [X] | Disentangles batch and condition factors in a VAE | Python | counts, condition labels | - | SKIP: integration / counterfactual prediction, no patient score |
| scPhere | Ding J, Regev A. Nat Commun 12 (2021), doi:10.1038/s41467-021-22851-4 [X] | Hyperspherical / hyperbolic cell embedding VAE | - | counts | - | SKIP: a cell embedding, not a patient method |
| SCellBOW | eLife reviewed preprint 98469 (2025); only peer-review records seen [X]; authors and final DOI **UNVERIFIED** | Doc2vec-style cell embeddings; "phenotype algebra" ranks clusters by survival risk using bulk data | not opened | needs bulk survival cohort | - | SKIP: needs external bulk data |
| Scissor | Sun D, Guan X, Moran AE, Wu LY, et al. Nat Biotechnol 40:527-538 (2022), doi:10.1038/s41587-021-01091-3 [X] | Finds cells associated with a phenotype measured in a bulk cohort | R | bulk + phenotype | - | SKIP: different problem (bulk-guided) |
| scAB | Zhang Q, Jin S, Zou X. Nucleic Acids Res 50:12112-12130 (2022), doi:10.1093/nar/gkac1109 [X] | Same, by matrix factorisation | R | bulk + phenotype | - | SKIP: same reason |
| DEGAS | Johnson TS, Yu CY, Huang Z, Xu S, et al. Genome Med 14 (2022), doi:10.1186/s13073-022-01012-2 [X] | Same, by deep transfer learning | R/TF | bulk + phenotype | - | SKIP: same reason |
| SCIPAC | Gan D, Zhu Y, Lu X, Li J. Genome Biol 25 (2024), doi:10.1186/s13059-024-03263-1 [X] | Same family | R | bulk + phenotype | - | SKIP: same reason |
| PERCEPTION | Sinha S, Vegesna R, Mukherjee S, Kammula AV, et al. Nat Cancer 5:938-952 (2024), doi:10.1038/s43018-024-00756-7 [X] | Drug-response models trained on cell lines, applied to patient scRNA clones | not opened | cell-line screens | - | SKIP: needs external pharmacogenomic data |
| CytoSet | Yi H, Stanley N. ACM BCB 2021, doi:10.1145/3459930.3469529 [X] | Deep-set model for cytometry samples | Python | features | - | SKIP: = DeepSets (`mil_mean`); cite |
| GNN on cells | Ravindra N, Sehanobish A, Pappalardo JL, Hafler DA, et al. ACM CHIL 2020, doi:10.1145/3368555.3384449 [X] | Graph attention network predicting disease state per cell | not opened | kNN graph | - | SKIP: cell-level prediction |
| ConvergeCELL | bioRxiv doi:10.64898/2026.05.07.723555 [S] | PaSCient-based patient model distilled into a bulk model | not checked | - | - | SKIP: platform paper; details unverified |
| PASCode, singleDeep, scIDST | scIDST: Wehbe, Adams, Yuen, Kim et al., bioRxiv doi:10.1101/2023.12.01.569595 [X]. PASCode and singleDeep: **UNVERIFIED** (no record found by title) | cell-level phenotype scoring | - | - | - | SKIP until located |

## 5. Patient-level and cell foundation models

Cell models are covered in `docs/fm_baselines.md`. What changes after today's reading:

| Model | Citation | Evidence at patient level | Access | Effort | Priority |
|---|---|---|---|---|---|
| **PULSAR** | Pang K, Rosen Y, Kedzierska K, He Z, Rajagopal A, Gustafson CE, Huynh G, Leskovec J. bioRxiv doi:10.1101/2025.11.24.685470 (26 Nov 2025) [X][P] | Donor embeddings; disease classification over 41 PBMC studies (numbers in 2.2) | github.com/snap-stanford/PULSAR, MIT [C]; weights `KuanP/PULSAR-pbmc` and `KuanP/PULSAR-aligned` on Hugging Face, 87.4 M parameters, context 1,024 cells [C] | Low-medium: input is 1,280-d UCE cell embeddings in `.obsm`; the repo's `uce4` embeddings have the right width, but **which UCE checkpoint PULSAR was trained on (4- or 33-layer) was not confirmed**. Use the unaligned model for a clean zero-shot baseline: the aligned one was trained with disease labels of public PBMC cohorts and may have seen ours | **MUST** |
| **scFoundation** | Hao M, Gong J, Zeng X, Liu C, et al. Nat Methods 2024; journal DOI not retrieved today; preprint doi:10.1101/2023.05.29.542705 [X] | Baseline in the cancer-outcome benchmark [P], MIL2Het (`mil_methods.md`), CAR-T preprint [S] | see `fm_baselines.md` 4.6; non-commercial weights | Medium | **MUST** |
| SCimilarity | Heimberg G, Kuo T, DePianto DJ, Salem O, et al. Nature 638:1085-1094, doi:10.1038/s41586-024-08411-y [X] | Baseline in PaSCient and the cancer-outcome benchmark (third-best pseudobulk AUPRC there) | `fm_baselines.md` 4.5; 30 GB tarball | Low code, large download | SHOULD |
| CellPLM | see `fm_baselines.md` 5.5 | Baseline in PaSCient, cancer-outcome benchmark, CAR-T preprint | Dropbox weights | Medium; batch-dependent embeddings | SHOULD (was "skip"; three patient-level papers use it) |
| TranscriptFormer | Pearce JD, Simmonds SE, Mahmoudabadi G, Krishnan L, et al. Science 393 (2026), doi:10.1126/science.aec8514 [X] | Reported best in low-label disease prediction in the unverified 868-task benchmark [S] | `fm_baselines.md` 4.7; MIT | Medium-hard | SHOULD |
| Stack | Dong M, Adduri A, Gautam D, et al. bioRxiv doi:10.64898/2026.01.09.698608 (9 Jan 2026) [X][P: abstract] | Cell embeddings computed in the context of other cells of the sample; the Arc page claims gains on disease classification [S]; no donor-level outcome evaluation confirmed | github.com/arcinstitute/stack, weights non-commercial [S] | Medium | SHOULD (low): the only cell model whose embedding is set-aware |
| scSet | see section 4 | Lung, lupus, COVID-19 | weights not confirmed | Medium-high | SHOULD |
| PaSCient | Liu T, De Brouwer E, Verma, Missarova et al. Cell Syst 17:101570 (2026), doi:10.1016/j.cels.2026.101570 [X] | - | weights on request (`mil_methods.md`) | - | SKIP until weights are public; architecture already covered |
| TEDDY | Chevalier A, Ghosh S, Awasthi U, et al. arXiv:2503.03485 [P: abstract] | Held-out-donor disease state | weights not confirmed | - | SKIP until weights are confirmed |
| UCE 33-layer, scGPT-CP, STATE SE-600M, Tahoe-x1, C2S-Scale, Nicheformer, GeneCompass, scTab | `fm_baselines.md`; scTab: Fischer F, Fischer DS, Mukhin R, Isaev A, et al. Nat Commun 15 (2024), doi:10.1038/s41467-024-51059-5 [X] | No patient-level evaluation found for any of them | - | - | Unchanged from `fm_baselines.md`. scTab is a cell-type classifier, SKIP |

CAR-T preprint for reference: "Single-cell foundation models predict durable CAR T response despite imperfect cell
annotation", Research Square doi:10.21203/rs.3.rs-10412263/v1 and bioRxiv doi:10.64898/2026.07.22.740224 [X] (author
order differs between the two records: Fan, Shen, Bai, Yang / Shen, Bai, Yang, Li). 33 patients; scGPT, scFoundation,
CellPLM, UCE; prediction from model-derived cell-composition features, leave-one-out AUC 0.879 [S]. Full text not opened.

## 6. Classical alternatives used in clinical scRNA papers

| Baseline | Reference | Status here | Effort | Priority |
|---|---|---|---|---|
| Sparse linear model on pseudobulk (elastic net / L1) | standard practice; no single reference | Only L2 logistic regression, RF, GB exist | ~10 lines: `penalty='elasticnet', solver='saga'` with inner CV | SHOULD: cheap, and the first thing a clinical statistician asks |
| Kernel / distance classifiers (SVM, kNN) on `gloscope`, `pilot`, `kme` | GloScope paper uses an SVM on MDS coordinates (`mil_methods.md`) | Distances are embedded by MDS and sent to logistic regression | ~20 lines | SHOULD: matches how those papers classify |
| Tabular foundation model (TabPFN, TabICL) on patient-level blocks | TabPFN v2: Hollmann et al., Nature 2025, **DOI UNVERIFIED today**. Biology use: Palla G, Hillsley A, Kim YJ, Royer LA. bioRxiv doi:10.64898/2026.06.28.735106 [P] (perturbation prediction, not patient outcome) | Not present | Low: pip package + weights; small n, few hundred features after PCA | SHOULD: natural for 20 to 300 patients; no patient-level scRNA paper found that uses it, so it is a novelty risk only if omitted and a reviewer tries it |
| NMF gene programs per patient | cNMF: Kotliar D, Veres A, Nagy MA, Tabrizi S, et al. eLife 8:e43803 (2019), doi:10.7554/eLife.43803 [X]; Spectra: Kunes RZ, Walle T, Land M, Nawy T, et al. Nat Biotechnol 42:1084-1095, doi:10.1038/s41587-023-01940-3 [X] | Not present | ~30 lines: `sklearn` NMF on HVG, mean usage per patient and per cell type | SHOULD (low) |
| Pathway / gene-set scores per cell type | Hallmark sets already downloaded | Present inside `ours_v1` (`path` family) and as `@path` MIL input, not as a stand-alone baseline | Zero: register `abl_only_path` under a baseline name | SHOULD (free) |
| Cell-cell communication features | Tensor-cell2cell: Armingol E, Baghdassarian HM, Martino C, Perez-Lopez A, et al. Nat Commun 13 (2022), doi:10.1038/s41467-022-31369-2 [X]; LIANA + Tensor-cell2cell protocol, bioRxiv doi:10.1101/2023.04.28.538731 [X] | Ligand-receptor block exists only inside `ours_v1` | Zero for the block; a 4-way tensor factorisation ~80 lines | SHOULD (low): register the block; tensor version only on request |
| Named signature / cell-type ratios | cohort-specific (e.g. Tres above) | `best_*` single-feature baselines are the data-driven version | - | SKIP: fixed signatures are disease-specific |
| Majority vote of a cell classifier | used in the cancer-outcome benchmark | `~cellmlp` | - | covered; see PRECISE for the tree variant |

## 7. Suggested order

1. Free registrations: stand-alone sliced Wasserstein, pathway block, ligand-receptor block, elastic-net head, kernel/kNN
   head on the existing distance methods, GloProp.
2. Small re-implementations on existing inputs: CNA NAM PCs, scSLIDE (unsupervised and PLS variants), scITD-like Tucker,
   PRECISE-style tree vote, scPhase, NMF programs.
3. One download: PULSAR (after confirming the UCE checkpoint), then scFoundation and SCimilarity as already planned.
4. Separate environment: MrVI and scPoli (and mofapy2 for a true MOFA+), written out as extra block files.
5. TabPFN / TabICL head on the best patient-level blocks.

## 8. Could not verify

- SPARE: the PDF (list of eight methods, per-dataset results) is behind an OpenReview browser check.
- The 868-task foundation-model benchmark: no DOI, authors or venue; known only from social-media posts.
- MultiMIL's internal comparison of sample-level strategies: bioRxiv full text returned 403.
- Cancer-outcome benchmark: author order differs between the bioRxiv page and Crossref.
- PULSAR: which UCE checkpoint is required; overlap between its alignment cohorts and ours.
- scSet and mcBERT: whether pretrained weights are released. TEDDY: weights and baselines.
- Journal DOIs not retrieved: scFoundation (Nat Methods), UCE (journal version), TabPFN (Nature 2025), DiffusionEMD (ICML
  2021), DeepGeneX, Tres, SCellBOW (final eLife record), PASCode, singleDeep, tinydenseR, tcellMIL full author list.
- Python availability stated from memory, not opened today: MOFAcell in LIANA+, DIALOGUE and Augur in pertpy, QOT, PENCIL,
  MELD.
- Liang et al. numbers were read from the v1 PDF; the abstract page lists a v5 (18 Sep 2026) that was not compared.
- PubMed Central pages for several papers returned a browser check; nature.com and cell.com pages were not opened, so
  Nature-family and Cell-family entries rest on Crossref records only.
