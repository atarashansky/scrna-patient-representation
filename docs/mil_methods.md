# Patient-level baselines: single-cell methods and recent MIL

Compiled 2026-12-25 from web pages and official source code read on that day. Nothing was run.

**How to read the verification marks**

- **[P]** citation or fact read on a page I opened (publisher, arXiv/bioRxiv abstract page, PMC, conference page).
- **[C]** read in the official repository source (shallow clone, code only read, not executed).
- **[S]** seen only in a search-result listing; the publisher page refused the fetch (HTTP 403/503 or a browser check). Treat as unverified until someone opens the page.
- "not verified" means I could not confirm it at all.

Pages that refused automated fetch: nature.com, link.springer.com / BMC, cell.com, OpenReview, PubMed, several PMC articles, the CSBJ publisher page. Supplements were not read for any paper, so hyperparameters below come from code where marked [C].

---

## Group A: patient/sample-level methods for single-cell data

### Summary table

| Method | Type | Input per cell | Needs cell types | Code, licence | Citation |
|---|---|---|---|---|---|
| ScRAT | supervised, end to end | PCA (paper: 50 PCs) | only for mixup | github.com/yuzhenmao/ScRAT, **no licence file** [C] | Mao et al., Bioinformatics 2024;40(2):btae067, doi:10.1093/bioinformatics/btae067 [P] |
| CloudPred | supervised (GMM init, then end to end) | log1p counts -> PCA (lupus run: 100 PCs) | no | github.com/bryanhe/CloudPred, **no licence file** [C] | He et al., arXiv:2110.07069 (13 Oct 2021), preprint of a PSB paper [P]; PSB 27:337-348 (2022), PMID 34890161 [S] |
| ProtoCell4P | supervised, pretrain then end to end | counts normalised to 1e4, all genes (>= 5 cells) | optional (auxiliary loss) | github.com/Teddy-XiongGZ/ProtoCell4P, MIT [C] | Xiong, Bekiranov, Zhang, Bioinformatics 2023;39(8):btad493, doi:10.1093/bioinformatics/btad493 (from the repo README [P]; publisher page not opened) |
| scMILD | supervised, AE pretrain then MIL | 2,000 HVG counts (NB autoencoder) | no | github.com/Khreat0205/scMILD, **no licence file** [C] | Jeong, Choi, Kim, bioRxiv doi:10.1101/2025.01.09.632256 (11 Jan 2025) [P]; iScience 29(4), 2026 [S] |
| MultiMIL | supervised head on a precomputed latent | integrated latent (scVI-type) in `adata.X` | no | github.com/theislab/multimil, BSD-3 [C] | Litinetskaya et al., bioRxiv doi:10.1101/2024.07.29.605625 (29 Jul 2024) [P]; no journal version shown on that page |
| PaSCient | supervised, end to end, large-scale pretrained | log-normalised counts, 28,231 genes | no | github.com/genentech/pascient, Apache-2.0; **weights on request only** [C][P] | Liu, De Brouwer, et al., bioRxiv doi:10.1101/2024.11.18.624166 (v2, 2 Apr 2025) [P]; Cell Systems 2026, S2405-4712(26)00052-9 [S] |
| scAGG | supervised, end to end | log-normalised 1,000 HVG | no | github.com/timoverlaan/scAGG, **no licence file** [C] | Comput Struct Biotechnol J, doi:10.1016/j.csbj.2025.08.009 (DOI from the repo README [C]; publisher page 403); bioRxiv 10.1101/2025.01.28.635240 [S] |
| Hier-MIL (CTA / HA) | supervised, end to end | any per-cell vector (paper: scGPT 512-d, or 824 genes) | **yes** | github.com/minhchaudo/hier-mil, **no licence file** [C] | Do, Lähdesmäki, Bioinformatics 2025;41(Suppl 1):i96-i104, doi:10.1093/bioinformatics/btaf241 [P] |
| MixMIL | supervised, Bayesian linear attention | fixed embedding (paper: 30-d scVI) | no | github.com/AIH-SGML/MixMIL, Apache-2.0 [C] | Engelmann et al., arXiv:2311.02455, AISTATS 2024 (oral) [P] |
| GloScope | unsupervised distance matrix | PCA or scVI (paper: 10-d) | no | github.com/epurdom/GloScope (R, Artistic-2.0) [C]; Python port in patpy (BSD-3) [C] | Wang, Torous, Gong, Purdom, Genome Biol 2024;25:259, doi:10.1186/s13059-024-03398-1 [P] |
| PILOT | unsupervised distance matrix | PCA + cluster labels | **yes** (clusters suffice) | github.com/CostaLab/PILOT, MIT [C] | Joodaki et al., Mol Syst Biol 20(2):57-74 (2024), doi:10.1038/s44320-023-00003-8 [S] |
| scPoli | unsupervised sample embedding (learned conditional embedding) | raw counts | no (optional prototypes) | scArches (licence not checked) | De Donno et al., Nat Methods 20:1683-1692 (2023), doi:10.1038/s41592-023-02035-2 [S] |
| MrVI | unsupervised sample-sample distances | raw counts | no | scvi-tools (licence not checked) | Nat Methods 2025, doi:10.1038/s41592-025-02808-x [S]; author list not verified |
| PhEMD | unsupervised distance matrix | any embedding | no | original R package not checked; Python re-implementation in patpy [C] | Chen et al., Nat Methods 17(3):302-310 (2020), doi:10.1038/s41592-019-0689-z [S] |

None of the above needs a non-commercial component. Caveats: four repos (ScRAT, CloudPred, scMILD, scAGG) and hier-mil ship **no licence**, so re-implement from the paper rather than copying code. PaSCient weights are not downloadable. Hier-MIL's published results use scGPT embeddings as input; the method itself does not require them.

### Per-method notes

**ScRAT** [P][C]
- Model (code, `Transformer.py`): `Dropout -> Linear(d_in, 128)` (PCA input) or a 2-layer MLP `Linear(d_in, 256)-ReLU-Dropout-Linear(256, 128)` (gene input); no positional encoding by default; 1 post-norm encoder block, 8 heads, feed-forward width 256, ReLU, dropout 0.3; **mean pool over cells**; head `Linear(128,128)-LayerNorm-ReLU-Dropout-Linear(128,1)`; sigmoid + BCE.
- Paper/code mismatch: the paper describes d_kqv = 16 per head and a softmax classifier; the code uses one logit with BCE. Follow the code.
- Sample mixup (code `utils.py`, settings from `run.sh`): 300 pseudo-patients, each about 10,000 cells; lambda ~ Beta(0.5, 0.5) once per pseudo-patient; the two parents are drawn from **different phenotypes** (`same_pheno=-1`); per cell type, the number of cells is `min_size * (lambda * share_in_A + (1-lambda) * share_in_B)`, cells drawn with replacement from each parent and mixed linearly `lambda*x + (1-lambda)*x'`; a cell type missing in one parent is mixed against zeros plus N(0, 1e-5) noise; label = `lambda*y_A + (1-lambda)*y_B` (soft). `inter_only=True`: train on pseudo-patients only.
- Cropping: each (pseudo-)patient gives 20 random subsets of 500 cells for training; 50 subsets of 500 at test. Patients with fewer than 500 cells are dropped in the loaders.
- Training: Adam, lr 1e-2 in `run.sh` (argparse default 3e-3), weight decay 1e-4, batch 256 subsets, 100 epochs, StepLR(50, 0.5), best validation BCE kept, early stop after epoch 50 with patience 2. Validation = 33% of training patients.
- Test score: mean of the subset probabilities (used for AUC); hard label = majority vote of subsets thresholded at 0.5.
- Cost: not reported in what I read. One attention layer over 500 cells; small.

**CloudPred** [C]
- Preprocess: log1p, PCA fitted on train+validation (note: validation leaks into PCA in their code), then global z-scaling. Default 10 PCs; lupus script uses 100.
- Fit a diagonal-covariance GMM (`sklearn GaussianMixture(K, "diag")`) on all training cells pooled, labels ignored.
- Patient feature = mean over cells of the posterior responsibilities (length K).
- Classifier = per-feature degree-2 polynomial with no cross terms: logit = sum_k (a1_k f_k + a2_k f_k^2) + c; class-0 logit fixed at 0; cross-entropy.
- Stage 1: fit the polynomial only, full batch SGD momentum 0.9, sweep lr in {100, 10, 1, 0.1, 0.01, 0.001} x 1000 iterations, keep best validation loss.
- Stage 2: fine-tune everything (GMM means, inverse variances, weights, polynomial) end to end, SGD momentum 0.9, lr 1e-4, 1000 passes, one patient per step.
- K in {5, 10, 15, 20, 25}, chosen by validation loss. Split 50/25/25, 25 seeds.
- Test score: class-1 logit minus class-0 logit.
- The repo also holds their baselines: linear on pooled cells, generative (per-class GMM), GenPat, DeepSet.

**ProtoCell4P** [C]
- Input: counts normalised to 1e4 per cell, genes kept if in >= 5 cells; I found no log transform in `load_data.py`.
- Encoder `Linear(d,128)-LeakyReLU-Linear(128,128)-LeakyReLU-Linear(128,32)-LeakyReLU`; mirrored decoder with ReLU output; a separate importance network of the same shape ending in `Linear(128, n_proto*n_classes)` + sigmoid; `n_proto` prototypes in the 32-d latent (run script tries 4, 8, 16).
- Cell logit: `s = 1/(||z - p_k||^2 + 0.5)` (length n_proto), times the cell's importance matrix (n_proto x n_classes). **Patient logit = mean of cell logits.** Cross-entropy.
- Pretraining (50 epochs, Adam lr 1e-2), all weights 1: reconstruction MSE + mean min cell-to-prototype distance + mean min prototype-to-cell distance (with random 30% masking) + prototype separation hinge `(d_min - ||p_i - p_j||)_+^2`, d_min = 1 + optional cell-type cross-entropy from the similarity vector.
- Main training: 75 epochs, Adam lr 1e-4, batch 4 patients, loss = patient CE + cell-type CE (lambda_6 = 1) when cell types are loaded; best validation epoch kept. Split 50/25/25, 8 seeds.
- `--subsample` splits training patients into smaller bags (rule starts at `config.py` line 117, W = total cells / (5 x patients); I did not read the rest).

**scMILD** [C]
- Stage 1: negative-binomial autoencoder on 2,000 HVG, hidden [512, 256, 128], latent 128, lr 1e-3, 25 epochs, patience 3, batch 128.
- Stage 2: frozen AE encoder -> trainable `Linear-Tanh-Linear-Tanh-Linear` to 64-d. Teacher (bag) branch: attention MIL (Ilse-style or gated; attention `Linear(64,64)-Tanh-Linear(64,1)`, softmax over cells) then `Linear(64,64)-Tanh-Linear(64,64)-Tanh-Linear(64,2)`; binary cross-entropy on the softmax.
- Student (cell) branch, every 3rd epoch: MLP of the same shape per cell; pseudo-label = teacher attention score min-max normalised over the training set, forced to 0 for cells from negative bags; weighted CE (negative weight 0.3, positive 0.7). Plus an orthogonal projection loss (weight 0.5) on cell features, with groups obtained from a 1-D GMM on the pseudo-labels of positive-bag cells.
- Three Adam optimisers at lr 1e-3, up to 500 epochs, patience 15 on (1 - validation AUC) + validation loss.
- Test score: teacher softmax probability. 8 repeated splits.

**MultiMIL** [C]
- A classifier head on top of a precomputed latent (their pipeline integrates modalities first; for RNA only, any scVI-type latent in `adata.X`).
- Defaults: gated attention with attention dim 16 (`Linear(d,16)-Tanh`, `Linear(d,16)-Sigmoid`, product, `Linear(16,1,bias=False)`, softmax); 1-layer cell aggregator MLP (128); 2-layer classifier (128); LeakyReLU; LayerNorm; dropout 0.2; class loss weight 1.
- Bags during training are groups of `sample_batch_size = 128` cells from one sample, not whole patients.
- Not verified: optimiser, learning rate, epochs, and how sub-bag predictions are combined into one patient score at test time.

**PaSCient** [P][C]
- As I read the Hydra configs for the released experiment: `Linear(28231, 1024)` cell encoder (no non-linearity); attention `Linear(1024,1024)-Tanh-Linear(1024,1)`, softmax over cells, weighted sum; patient encoder `Linear(1024,512)-PReLU-Linear(512,512)-PReLU`; linear classifier; class-weighted cross-entropy.
- Data settings: log-normalised counts, 1,500 cells sampled per patient (padded), batch 32 patients, oversampling of rare disease and tissue classes, Adam lr 1e-4, weight decay 1e-4, 4 epochs.
- Trained on 24.3 M cells, > 5,000 samples, 135 disease labels (the released config is a 9-class variant). Hardware and wall-clock not in what I read.
- Reported: beats cell-type proportions, CellPLM and SCimilarity with kNN/MLP; non-linear attention +16.6% weighted F1 over mean pooling; a transformer aggregator did poorly; beats ScRAT on COVID vs healthy.
- For this benchmark: architecturally it is linear encoder + attention MIL. A from-scratch run on one cohort is already covered by the existing ABMIL baseline with a linear encoder. The pretrained model cannot be used without requesting weights.

**scAGG** [C]
- 1,000 HVG (seurat_v3), normalise to 1e4, log1p. `Dropout-Linear-ELU-Dropout-Linear-ELU`, **mean pool**, `Linear -> 2`, softmax.
- Published command: dim 32, dropout 0.1, lr 1e-3, weight decay 5e-5, batch 8 donors, **2 epochs**, 5-fold CV. Hidden width is `dim x heads`; the head count used with `--no-graph` was not traced.
- Variants: CLS-token multi-head self-attention pooling (4 heads) and a GAT cell encoder on a per-donor kNN graph. The preprint abstract says the attention variants performed about the same as mean pooling [S].
- For this benchmark: equals the existing mean-pooling MIL baseline with a 2-layer encoder on HVG.

**Hier-MIL (CTA and HA)** [P][C]
- Encoder: `Linear(d, 32)-ReLU-Dropout` (1 layer by default).
- HA: cell score `Linear(32,1)`, softmax **within each (patient, cell type)**, weighted sum -> one vector per cell type. CTA: plain mean within cell type.
- Then a cell-type score `Linear(32,1)`, softmax over cell types, weighted sum, `Linear -> n_out`. Cross-entropy / BCE.
- Defaults: 100 epochs, lr 1e-3, weight decay 1e-3, dropout 0; 30 tuning trials in an inner CV. Repeated nested 10-fold CV x 10.
- Reported AUC (their Table 2): Cardio HA 0.99 / CTA 0.98 vs ProtoCell4P 0.91; COVID CTA 0.90 vs ProtoCell4P 0.85; ICB CTA 0.77 vs ScRAT 0.70. Mean pooling over all cells: 0.91 / 0.90 / 0.74. Random forest on mean-pooled cells: 0.84 / 0.84 / 0.68.

**MixMIL** [P]
- Bag embedding `z = X^T softmax(X gamma)` (one linear attention vector), prediction `c^T alpha + z^T beta`; Gaussian priors on beta and gamma with learned variances; full-rank Gaussian variational posterior; ELBO with 8 reparameterised samples; the bag prediction is standardised across the batch (a batchnorm layer). Adam lr 1e-3, batch 64 bags. patpy's wrapper defaults to 2,000 epochs [C].
- With gamma = 0 it is a GLMM on mean-pooled embeddings. Input is a fixed embedding (PCA works).

**GloScope** [P][C]
- Each patient = a density over the cell latent (paper: 10-d PCA of 2,000 scaled HVG, or scVI). Distance = symmetrised KL; the paper uses its square root.
- R default: per-patient GMM (mclust, model VVE, components chosen by BIC from {5, 10, 15, 20}), KL by Monte Carlo with 10,000 draws.
- kNN alternative (R default k = 50; patpy port k = 25): `KL(i||j) = (d/m_i) * sum_x log(r_j(x)/r_i(x)) + log(m_j/(m_i - 1))`, with r_i the distance from a cell of patient i to its k-th neighbour inside patient i and r_j to its k-th neighbour inside patient j. Sum both directions.
- Unsupervised: needs a classifier on top. The paper's demonstration is an SVM on 10-d MDS coordinates. A new test patient only needs its distances to training patients, so kNN or a kernel SVM on the distance matrix is leakage-free.
- Cost: density fit per patient, then all pairs; minutes on CPU for hundreds of patients (my estimate, not a reported number).

**PILOT** [C]
- Each patient = vector of cluster proportions (optionally smoothed, `regulizer = 0.2`). Ground cost between clusters = cosine distance between cluster centroids (median) in PCA space. Patient distance = exact optimal transport between the two proportion vectors (`regularized='unreg'`).
- Unsupervised; classifier on the distance matrix. In the patpy tutorial on COMBAT it did not beat simpler baselines [P].

**scPoli** [S][C]
- Conditional VAE in which the condition is a learned per-sample embedding; the sample embeddings are the representation. patpy wrapper defaults: embedding dimension 3, 50 epochs with 40 pretraining epochs.
- A test patient has no embedding unless the model is fitted on it (transductive) or fine-tuned by query mapping. That is label-free, but it must be done inside each fold to stay honest. Details of the query step not verified.

**MrVI** [S][C]
- Hierarchical VAE with a sample-agnostic latent u and a sample-aware latent z; sample-sample distances come from counterfactual decoding per cell (`get_local_sample_distances`), then averaged over cells or per cell group. patpy wrapper: 400 epochs.
- Transductive like scPoli; GPU recommended. Heaviest method in this group.

**PhEMD** [S][C]
- patpy re-implementation: PHATE diffusion potential on all cells -> KMeans (8 clusters) -> per-patient cluster histogram -> earth mover's distance with Euclidean distance between cluster centroids. Slow; subsampling recommended. Needs the `phate` package (licence not checked).
- Conceptually the same family as PILOT; one of the two is enough.

### Published benchmarks of sample-level representations

1. **SPARE** — Shitov, Dehkordi, Luecken, "Benchmarking Sample Representations from Single-Cell Data: Metrics for Biologically Meaningful Embeddings", LMRL workshop at ICLR 2025 [P]. Eight methods, five datasets, three metrics, several preprocessing regimes. Conclusion in the abstract: **the density-based GloScope outperforms the others on most datasets**. I could not open the PDF (OpenReview browser check), so the list of the eight methods and the numbers are **not verified**. Workshop paper; I found no journal version. Tooling: patpy (github.com/lueckenlab/patpy, BSD-3), which wraps Pseudobulk, GroupedPseudobulk, CellGroupComposition, MOFA, PILOT, GloScope, scPoli, MrVI, PhEMD, DiffusionEMD, WassersteinTSNE and, as supervised methods, MixMIL, PaSCient and PULSAR [C].
2. **patpy tutorial on COMBAT** [P]: CLR-transformed cell-type composition gave the best overall score; per-cell-type pseudobulk and GloScope were best on outcome; PILOT did not beat simple baselines; preprocessing mattered. Metrics are unsupervised (kNN prediction in the representation, silhouette, trajectory correlation), not cross-validated classifiers.
3. **Comparisons inside method papers**, each run by the authors of the winning method:
   - Hier-MIL (2025) [P]: a random forest on mean-pooled cells beat ScRAT, CloudPred and MixMIL on COVID; mean pooling beat cell-level attention on all three datasets.
   - MIL2Het (Dec 2026) [P]: baselines were pseudobulk (three variants), scGPT+MIL, scFoundation+MIL, attention MIL, Hier-MIL CTA/HA, ScRAT, scPhase. Pseudobulk AUROC 0.60-0.80 across five tasks; competitive on some.
   - PaSCient [P]: attention pooling clearly better than mean pooling, but at a scale of thousands of patients.
4. I found **no peer-reviewed, independent benchmark of supervised patient-outcome prediction from scRNA-seq**. The consistent pattern across the papers above: on cohorts of tens of patients, mean pooling / pseudobulk and cell-type-aware pooling are hard to beat, and cell-level attention helps mainly with many patients.

---

## Group B: recent general / pathology MIL beyond CLAM, DSMIL, DTFD, ACMIL, TransMIL

| Method | Citation | Idea | Transfers to unordered bags of cells? |
|---|---|---|---|
| R2T (RRT-MIL) | Tang et al., arXiv:2402.17228, CVPR 2024 [P]; github.com/DearCaat/RRT-MIL | Re-embed frozen patch features online with a regional transformer before any MIL head | Partly. The regional partition uses the slide grid; without it, it reduces to a transformer encoder before pooling, which the set transformer baseline already covers. |
| MambaMIL | Yang, Wang, Chen, arXiv:2403.06800, submitted to MICCAI 2024 [P]; github.com/isyangshu/MambaMIL | State-space (Mamba) sequence model over patches with sequence reordering | No. Needs a sequence order; cells have none. Any ordering (by cell type, by PC1) would be arbitrary. |
| CAMIL | Fourkioti et al., arXiv:2305.05314, ICLR 2024 [P] | Attention constrained to spatial neighbours of each tile | Not directly. A kNN graph in expression space could replace spatial neighbours, but that is a different method (close to scAGG's GAT variant). |
| AEM | Zhang et al., arXiv:2406.15303, MICCAI 2025 [P]; github.com/dazhangyu123/AEM | Add negative attention entropy to the loss so attention does not collapse onto a few instances; cosine annealing of the weight | **Yes.** One extra loss term on any attention MIL. Exact weight schedule not read. |
| ASMIL | Ye et al., arXiv:2603.06658 (1 Mar 2026) [P]; "ICLR 2026" appears in the PDF header per a search snippet [S]; github.com/Linfeng-Ye/ASMIL | Anchor model to stabilise attention across epochs, normalised sigmoid in place of softmax, random token dropping | **Yes** as far as the abstract shows (no use of coordinates stated). Full paper not read. |
| MFE-MIL | He et al., arXiv:2610.10225 (7 Oct 2026), ACCV 2026 [P]; github.com/AtlasAnalyticsLab/MFE-MIL | MLP adapter on instance features trained with a MIL head plus a masked-reconstruction branch | Mostly. No coordinates, but masking uses windows in raster order; random masking would be the cell analogue. |
| GroupMIL | Yao et al., IJCAI 2026, pp. 6993-7000, doi:10.24963/ijcai.2026/778 [P] | Differentiable grouping of instances by feature similarity, attention within and across groups, multi-stage | Partly. Grouping is feature-based and resembles learned cell types, but the model also uses a convolutional positional encoding that has no cell analogue. |
| MoEMambaMIL | Xie, Wu, arXiv:2603.06378 (6 Mar 2026) [P] | Region-nested Mamba scanning with mixture of experts | No. Built on the spatial hierarchy of the slide. |
| In-Context MIL | Möllers et al., arXiv:2606.06458 (4 Jun 2026) [P] | Perceiver-style model pretrained on synthetic bags; adapts to a new MIL task from a few labelled bags in one forward pass | In principle yes (few-label regime fits small cohorts), but no code link on the page and it needs their pretrained model. Not usable now. |
| RECIPE | Dasdelen et al., arXiv:2606.25770 (24 Jun 2026), MICCAI 2026 [P]; github.com/marrlab/RECIPE | Bag augmentation: GMM over all instance embeddings, per-class distribution over clusters, synthetic patients sampled from it | **Yes, and tested on scRNA-seq** (130-donor COVID PBMC cohort). An alternative to ScRAT's mixup. Licence not checked. |
| AutoMIL | Waibel, Kramer, Müller, arXiv:2610.32452 (23 Oct 2026) [P] | AutoML pipeline for slide classification | Not a method to port. |
| LRMIL | arXiv:2606.06864 [S] | Low-resolution MIL distilled from high resolution | No (resolution pyramid). Page not opened. |

Well-known 2023-2025 methods I did not open this session, so no citation given: MHIM-MIL (hard-instance masking; set-compatible), ILRA, IBMIL, DGR-MIL, WiKG (graph, spatial). Verify before citing.

Practical reading for cells: the ideas that survive without spatial order are **attention regularisers (AEM, ASMIL)**, **instance masking/dropping**, **feature re-embedding before pooling** and **bag augmentation (RECIPE, ScRAT mixup)**. Mamba-type and neighbour-constrained models do not transfer.

---

## Published or posted in 2026

### (A) Single-cell patient/sample-level work dated 2026

| Item | Verified id and date | Code, licence | Core idea | Unordered cells? Free of non-commercial pretrained parts? |
|---|---|---|---|---|
| MIL2Het | Choi et al., Brief Bioinform 2026;27(6):bbag687, doi:10.1093/bib/bbag687, online 14 Dec 2026 [P] | github.com/32127003/mil2het; licence not stated on the article | Select genes by network propagation on a PPI graph, encode each cell with a graph transformer using three pretrained gene-embedding views, pool with gated attention MIL | Bags are unordered. **Needs external pretrained gene embeddings** (text-derived, node2vec on STRING, ESM3 protein embeddings) and cell-type labels. ESM3 licensing must be checked before use; not a from-scratch method. |
| RECIPE | arXiv:2606.25770, 24 Jun 2026, MICCAI 2026 [P] | github.com/marrlab/RECIPE; licence not checked | Synthetic patients by re-mixing instance embeddings according to per-class cluster distributions | Yes; yes. Reported balanced accuracy 0.58 -> 0.73 with scVI embeddings [S, from a search snippet]. |
| Macrophage attention MIL | Madgwick et al., bioRxiv doi:10.64898/2026.08.28.747791, posted 3 Sep 2026 [P] | none named on the page | Patient = bag of macrophage embeddings from an unnamed foundation model; attention MIL with focal + supervised contrastive loss and attention penalties; immunotherapy response, three cancer datasets | Unordered; the MIL part is re-implementable, the foundation model is unnamed so the full method is not. Claims to beat pseudobulk and standard MIL; no numbers on the page. |
| SCOPE | Pinto et al., "Structured and interpretable patient embeddings from Single-Cell Foundation Models", ICLR 2026 workshop Gen^2 (poster), OpenReview id R69blzZXnr [P] | none linked | Concept-bottleneck Gaussian-mixture VAE over foundation-model cell embeddings; patient = distribution over cell types and concepts | Unordered; depends on a foundation model. Workshop paper, one breast cancer atlas. |
| In-Context MIL | arXiv:2606.06458, 4 Jun 2026 [P] | none linked | See group B | See group B. Single-cell not mentioned in the abstract. |
| TissueFormer | Benjamin, Zador, BMC Bioinformatics (2026) 27:172, doi:10.1186/s12859-026-06490-4 [S]; preprint bioRxiv 10.1101/2025.08.17.670735 [S] | not found | Extends Geneformer to groups of cells to predict population-level labels; COVID severity and mouse cortical area | Depends on Geneformer. Pages not opened. |
| scPhase | Genome Medicine 2026, DOI path 10.1186/s13073-026-01598-x [S]; earlier preprint "PHASE", bioRxiv 10.1101/2024.10.31.619327 [S]; PyPI `phase-sc` | repository and licence not verified | Linformer-style attention over cells plus a mixture-of-experts attention MIL; five cohorts | Unordered; appears to train from expression. Used as a baseline by MIL2Het [P], so reviewers may ask for it. Publisher page returned 503; authors and details not verified. |
| PaSCient, journal version | Cell Systems 2026, S2405-4712(26)00052-9 [S] | as above | as above | Page returned 403; volume, date and DOI not verified. |
| scMILD, journal version | iScience 29(4), 2026 [S, from another paper's reference list] | as above | as above | DOI not verified. |
| CASCADE | Project page only (Zitnik lab), "Paper coming soon" [P] | github.com/mims-harvard/CASCADE; licence not stated | Represent each cell by its most up/down-regulated genes relative to reference cells of the same context, aggregate to patients | No paper id or date exists to verify. The page claims first rank on 30 of 33 tasks over 922 individuals. Watch for the preprint. |

2026 benchmarks: I found **none dedicated to patient-level outcome prediction**. Adjacent 2026 preprints surfaced by search but not opened: bioRxiv 10.64898/2026.11.03.763968 (foundation models against simple baselines; cell-level tasks) and bioRxiv 10.64898/2026.04.17.719314 (integration with sample as batch; scVI ranked first) [S].

### (B) General / pathology MIL dated 2026

Verified on the pages I opened: ASMIL (arXiv:2603.06658), MoEMambaMIL (arXiv:2603.06378), In-Context MIL (arXiv:2606.06458), RECIPE (arXiv:2606.25770), MFE-MIL (arXiv:2610.10225, ACCV 2026), AutoMIL (arXiv:2610.32452), GroupMIL (IJCAI 2026, doi:10.24963/ijcai.2026/778). Details and transfer notes are in the group B table. Each claims gains over earlier methods on its own choice of datasets and encoders; I found no independent 2026 benchmark that ranks them, so none can be called the consensus state of the art.

### Most recent verified items from late 2025

- PULSAR — Pang et al., bioRxiv doi:10.1101/2025.11.24.685470, posted 26 Nov 2025 [P]. Multi-scale foundation model producing donor embeddings for blood. Only the abstract was readable; code, weights and licence not verified. patpy has a wrapper [C].
- tcellMIL — Tsui et al., NeurIPS 2025 workshop "AI Virtual Cells and Instruments" [P]; github.com/zinagoodlab/tcellMIL. Attention MIL on SCENIC regulon activity with an autoencoder and batch encoding; 64 CAR-T products.
- "Domain-Invariant Feature Learning for Patient-Level Phenotype Prediction from Single-Cell Data" — Perez, Hong, Zweig, Azizi, NeurIPS 2025 workshop "AI for Science" [P]. Adversarial plus metric training against study artefacts. No code link.
- Hier-MIL — Bioinformatics, July 2025 (ISMB supplement) [P].
- scAGG — CSBJ 2025 [C, DOI from the README].
- MrVI journal version — Nat Methods, dated 13 Oct 2025 in a listing [S].
- A cell-type-aware MIL paper for Alzheimer's disease from snRNA-seq (PMC12726160) surfaced in search; the page refused the fetch, so **not verified**.

---

## Ranked shortlist: the five to add

1. **ScRAT** — the baseline every later paper compares against (Hier-MIL, MIL2Het, PaSCient, scAGG); its within-cell-type sample mixup is the one ingredient the current benchmark lacks.
2. **GloScope (kNN-KL and GMM-KL) + kernel/kNN classifier** — the strongest method in the only dedicated benchmark (SPARE), fully unsupervised, no labels or cell types needed.
3. **Hier-MIL (CTA and HA)** — published 2025, reports wins over ScRAT, ProtoCell4P, CloudPred and MixMIL; tests whether cell-type structure beats flat attention.
4. **CloudPred** — the classic single-cell-specific method (mixture of cell states, end-to-end); still a standard baseline.
5. **ProtoCell4P** — the prototype-based representative and the second-strongest baseline in the Hier-MIL comparison.

Next in line: MixMIL (cheap, Bayesian, already in patpy), scMILD (newer, more moving parts), PILOT (one more unsupervised distance), RECIPE as an alternative augmentation.

Already covered by existing baselines, state the mapping in the paper rather than adding code: PaSCient's architecture = attention MIL with a linear encoder on log-normalised genes; MultiMIL's head = gated attention MIL on an scVI latent; scAGG = mean-pooling MIL with a 2-layer encoder on HVG. Their pretrained or large-scale versions cannot be reproduced here.

### Re-implementable in under about 100 lines of PyTorch/NumPy (scikit-learn allowed, no other dependency)

| Method | Estimate | Note |
|---|---|---|
| GloScope kNN-KL | ~40 lines | `sklearn.neighbors`; GMM-KL variant ~60 lines with `GaussianMixture` and sampling |
| Hier-MIL CTA/HA | ~60 lines | scatter-softmax within cell type; needs cell-type labels or clusters |
| CloudPred | ~90 lines | `GaussianMixture` init + differentiable diagonal mixture + polynomial head |
| MixMIL | ~100 lines | reparameterised full-rank Gaussian, one batchnorm |
| scAGG / PaSCient architecture / MultiMIL head | < 50 lines each | already expressible with current baselines |
| PILOT | ~60 lines | needs an exact OT solver: `scipy.optimize.linprog`, or the POT package |
| ScRAT | ~130 lines | model ~40, mixup ~60, cropping and voting ~30; slightly over |
| ProtoCell4P | ~130 lines | two training phases, six loss terms; slightly over |
| scMILD | ~200 lines | autoencoder + three networks + alternating schedule; over |
| scPoli, MrVI, PhEMD | not sensible | use scArches / scvi-tools / phate; transductive fitting must be done per fold |

### Open points to close before citing

- Open the publisher pages marked [S] (PILOT, scPoli, MrVI, PhEMD, CloudPred PSB, TissueFormer, scPhase, PaSCient Cell Systems, scMILD iScience, scAGG) and confirm volume, pages and DOI.
- Read the SPARE PDF for the list of eight methods and the per-dataset ranking.
- Supplements for ScRAT (S2), Hier-MIL (S2, S3) and PaSCient (Appendix G) hold the tuned hyperparameters; none were read.
- MultiMIL: training defaults and test-time aggregation of sub-bags.
