# Published sample-level baselines added 2026-12-26: CNA, scSLIDE, scITD, PRECISE

Code: `spr/samplerep2.py` (methods), `samplerep2_extra.py` (builder for the label-free ones), `bench.py` (`precise`,
`scslide_pls`). All four are **re-implementations in Python** written from the papers and from the official sources as read
on 2026-12-26. Nothing was copied, downloaded or run, and **none has been checked against the output of the official
code**, so in a write-up call them "CNA-style", "scSLIDE-style", "scITD-like", "PRECISE-like" until that is done.

Citations are the ones in `docs/missing_baselines.md` (marks: [X] Crossref record retrieved, [P] paper page read, [C]
official repository opened). The source code was read through a summarising fetch tool: short lines are near-verbatim,
longer passages are paraphrased. Items that rest on memory or on a single indirect reading are marked **UNVERIFIED**.

| Method name | Kind | Run |
|---|---|---|
| `cna` | label-free block | `python3 samplerep2_extra.py <cohort>` then `python3 bench.py <cohort> cna` |
| `scslide` | label-free block | same builder, `python3 bench.py <cohort> scslide` |
| `scitd` | label-free block | same builder, `python3 bench.py <cohort> scitd` |
| `scslide_pls` | supervised, fitted per fold | `python3 hvg_cells.py <cohort>` (once), `python3 bench.py <cohort> scslide_pls` (10 repeats by default) |
| `precise` | supervised, fitted per fold | `python3 hvg_cells.py <cohort>` (once), `python3 bench.py <cohort> precise` (5 repeats by default) |

The builder loads the count matrix: run it through `./capped.sh` like `build_blocks.py`.

**Leakage.** The three label-free representations never see the outcome. They are computed once on all cells of the
cohort, test patients included, exactly like every block of `build_blocks.py` (transductive; `inductive.py` is the place to
test the difference). For `scslide_pls` and `precise` every step that uses labels (PLS; gene selection, tree training,
class weight; the final classifier) is fitted on the cells of the training samples of the fold. Their gene input (2,000
variable genes, log-normalised, at most 500 cells per sample from `hvg_cells.py`) is chosen without labels on all cells.
In `scslide_pls` the test samples' cells take part, without labels, in the landmark table and the diffusion map.

## 1. CNA: neighbourhood-abundance matrix components (`cna`)

Reshef YA, Rumker L, Kang JB, Nathan A, et al. Nat Biotechnol 40:355-363 (2022), doi:10.1038/s41587-021-01066-4 [X].
Code: github.com/immunogenomics/cna (Python, GPL-3.0) [C]; `src/cna/tools/_nam.py` and `_association.py` read.

Implemented as in the source:
- Cell graph: UMAP fuzzy connectivities with 15 neighbours (the demo notebook calls scanpy's `pp.neighbors` with
  defaults), on the benchmark's 30 principal components.
- Diffusion `s <- A (s / colsums) + s / colsums`, `colsums = column sums of A + 1`, starting from the cell-by-sample
  indicator; number of steps by the kurtosis rule (stop when the median kurtosis over neighbourhoods drops by less than
  3 in a step; at least 3, at most 15 steps).
- Rows divided by cells per sample; neighbourhood columns centred and scaled to unit standard deviation; eigenvectors
  of the samples x samples Gram matrix. The block is the sample-by-component matrix `U` (unit-norm columns).

Departures:
- The graph is our own implementation of the UMAP weights (exact neighbours, bisection for the bandwidth, union
  `a + b - ab`) because scanpy/umap are not installed. The scanpy defaults (15 neighbours, self included) are from
  memory, **UNVERIFIED**. scanpy's default neighbour search is approximate; ours is exact.
- Number of components: CNA's test tries `k = incr, 2 incr, 3 incr, 4 incr` with `incr = max(int(0.02 n), 1)`, capped
  at `n / 5`, and keeps the `k` with the smallest p-value (a choice that uses the phenotype). We give the classifier the
  largest `k` of that list (4 for 21 samples, 24 for 300) and let its ridge penalty do the shrinking.
- No batch or covariate correction and no batch-kurtosis filter of neighbourhoods (the source skips both when there is
  one batch and no covariates). The association test itself (permutation p-values, per-cell correlations) is not
  implemented; the benchmark's in-fold logistic regression replaces it.

## 2. scSLIDE: landmark-density sample embedding (`scslide`, `scslide_pls`)

Jiang L, Tan ZC, Grabski IN, Hao Y, et al. Cell (2026), doi:10.1016/j.cell.2026.10.018 [X]; preprint
doi:10.64898/2025.12.10.693462 [X][P]. Code: github.com/satijalab/scSLIDE (R) [P]; R sources and vignette read.

Implemented, unsupervised form (`scslide`; the paper's "u-scSLIDE", which omits the PLS step):
- Landmark cells by leverage-score sampling; 5,000 landmarks (the number the paper states it used; the package default
  is 2,000).
- Every non-landmark cell is linked to its 5 nearest landmarks (binary links); links are summed per sample into a
  samples x landmarks table.
- Chi-square residuals `(observed - expected) / sqrt(expected)`, `expected = row total x column total / total`,
  undefined entries set to 0. No log or library-size step.
- Diffusion map of the samples on the standardised residual table with cosine distance; 10 components (the vignette's
  value; the function default is 20 and the paper's benchmark uses the top five).

Implemented, supervised form (`scslide_pls`): a PLS regression of the sample's label, repeated over its cells, on the
cells' genes (10 components, the default of `PrepareSampleObject`), fitted **inside each fold on cells of the training
samples**; all cells are projected; links are found in the joint space of the PCs and the PLS components; then the same
table, residuals and diffusion map, and the benchmark's standard classifier on the training samples.

Departures:
- Leverage scores are computed exactly from the 30 principal components. The package calls Seurat's `SketchData` on
  the variable genes (a randomised estimate). In the supervised form the package also adds genes correlated with the
  outcome (`QuickCorTest`) to the sketching features; we do not (landmarks are label-free and shared by all folds).
- Landmarks are capped at a quarter of the cells, so small cohorts get fewer than 5,000 (2,262 for the 9,051-cell test
  cohort).
- "Landmark cells are not counted as query cells" is our reading of the source summary ("landmark cells are excluded
  from their own sample"): **UNVERIFIED**.
- The cell embedding is the benchmark's PCA; the paper's unsupervised variant uses Azimuth reference embeddings.
- Diffusion map: the package calls `destiny::DiffusionMap`. Ours is a plain implementation (locally scaled Gaussian
  kernel with the scale taken from the 5th to 7th nearest sample, density normalisation). The kernel details of destiny
  are written from memory, **UNVERIFIED**, and its component scaling is not reproduced (the classifier standardises).
- Weighted nearest neighbours: the package runs Seurat's multimodal neighbour search over PCA and PLS embeddings with
  fixed weights 0.5 / 0.5, searching 200 candidates. We L2-normalise each embedding per cell, concatenate with equal
  weights and take Euclidean neighbours.
- PLS: scikit-learn `PLSRegression` (NIPALS) instead of R `pls::plsr`; genes standardised on the training cells. It is
  trained on at most 40,000 training cells (the same number per training sample), drawn from the 500-cell-per-sample
  cache; the package samples 1,000 cells per donor.
- Evaluation: the paper reports McFadden pseudo-R2 of case-control models; here the embedding goes to the benchmark's
  classifier and AUROC.

## 3. scITD-like Tucker decomposition (`scitd`)

Mitchel J, Gordon MG, Perez RK, Biederstedt E, et al. Nat Biotechnol 43:1192-1201, doi:10.1038/s41587-024-02411-z [X].
Code: github.com/kharchenkolab/scITD (R only) [C]; `R/form_tensor.R`, `R/run_tucker_ica.R` and rTensor's `tucker` read.

Implemented as in the source:
- Per cell type, counts summed per sample; normalisation to library size x 10,000 and `log1p`.
- Overdispersed genes per cell type (normalised variance above 1, top 500), union over cell types.
- Every gene-by-cell-type fibre centred and scaled to unit variance over samples, then multiplied by its normalised
  variance to the power 0.5 (`scale_var = TRUE`, `var_scale_power = 0.5`).
- Tucker decomposition of the samples x genes x cell types tensor with the cell-type mode at full rank, by
  higher-order orthogonal iteration started from the truncated higher-order SVD (at most 25 iterations, tolerance 1e-5).
- `hybrid` rotation: ICA on the gene factors (columns rescaled to unit length), cell-type factors set to the identity,
  varimax on the resulting loadings, the varimax rotation applied to the donor scores. The block is the donor-score
  matrix (orthonormal columns).

Departures:
- Normalisation is scITD's `'regular'` option; its default `'trim'` uses edgeR's TMM factors (R).
- Normalised variance: variance over a quadratic trend of log variance on log mean. scITD's `norm_var` code was not
  read; the trend model is ours.
- Cell types: the authors' annotation when the cohort has one, otherwise the benchmark's 12 k-means groups; only types
  with at least 6 cells in at least 80% of the samples enter the tensor (the rule of the per-cell-type baselines).
  scITD lets the user name the cell types.
- Missing sample x cell type combinations: scITD **drops every donor** that lacks any cell type. The benchmark needs a
  score for every sample, so such a fibre is set to 0 after centring (the cohort mean); centring and scaling use the
  samples that have the cell type.
- Ranks: 10 donor factors and 20 gene factors (fewer when the cohort is smaller). scITD leaves the ranks to the user
  and has a rank-selection procedure that is not implemented; 10 matches the other factor and distance baselines here.
  The only ranks seen in the source are the roxygen example's `c(2, 4)`.
- ICA: scikit-learn `FastICA` (deflation), which centres its input; scITD calls `ica::icafast(center = FALSE)`.
- For a cohort stored as log-transformed values (`meta.json` "logged"), values are back-transformed with `expm1`
  before summing; this is correct only for natural-log data and was **not checked per cohort**.
- Batch correction (`apply_combat`) is not implemented.

## 4. PRECISE-like cell-level boosted trees (`precise`)

Pinhasi A, Yizhak K. npj Precis Oncol 9 (2025), doi:10.1038/s41698-025-00883-z [X]; preprint
doi:10.1101/2024.11.16.623986 [X][P]. The journal page could not be opened; details come from the preprint and from
github.com/yizhak-lab-ccg/PRECISE- (found through the lab's GitHub organisation, not from a code-availability statement).

Implemented as in the paper:
- Every cell is labelled with its sample's label; gradient-boosted trees with learning rate 0.2, depth 7, 100 rounds
  (100 is the XGBoost default, from memory, **UNVERIFIED**), positive class weighted by negative cells / positive cells.
- Boruta gene selection inside each training fold, alpha 0.02 (the paper's value), confirmed genes only.
- Sample score = share of its cells predicted positive (threshold 0.5).

Departures:
- **Not XGBoost** (not installed): scikit-learn `HistGradientBoostingClassifier` with L2 penalty 1 and leaves of at
  least 5 cells. The paper's L1 penalty (`alpha = 1`) has no equivalent there and is omitted.
- **Boruta is our own implementation** with a random forest (100 trees, depth 5) as the importance model; the paper
  uses `boruta_py` around the XGBoost model. Ours runs 20 rounds (the package default is 100, from memory,
  **UNVERIFIED**) on at most 10,000 training cells (the same number from every training sample). The test is the
  package's two-step one (false-discovery rate over genes, Bonferroni over rounds). If no gene is confirmed the
  undecided genes are used, and all genes if none is left.
- Genes: the benchmark's 2,000 variable genes; the paper keeps genes expressed in at least 3% of cells (10,082 genes).
- Cells: at most 500 per sample (`hvg_cells.py`, seed 0), for training and for scoring.
- Cross-validation: the shared stratified 5-fold splits over patients instead of leave-one-sample-out.
- Not implemented: per-cell-type models, the relabelling ("reinforcement") variant, filtering of non-predictive cells.
- Scores are shares of cells, so samples can tie (AUROC counts a tie as one half).

## 5. Smoke test (2026-12-26)

Scratch runs on 2 CPUs under a 4 GB limit; nothing was written to `results/`. Cohort `icb_alvarez_breckenridge` (21
patients, 9,051 cells; 8,204 cells in the 500-per-sample cache), shared splits. The intervals are wide at this size:
the numbers show that the code runs, not how the methods rank.

| Method | Repeats | AUROC mean +- sd over repeats | Time | Peak memory |
|---|---|---|---|---|
| `cna` (4 components, 3 diffusion steps) | 20 | 0.739 +- 0.058 | 0.5 s | 1.6 GB |
| `scslide` (10 components, 2,262 landmarks) | 20 | 0.655 +- 0.087 | 0.2 s | 1.6 GB |
| `scitd` (10 factors, 2 cell types, 946 genes) | 20 | 0.547 +- 0.068 | 1.4 s (+ 4 s preprocessing) | 1.7 GB |
| `scslide_pls` | 3 | 0.670 +- 0.163 | 18 s | 1.0 GB |
| `precise` (median 157 genes per fold, range 140 to 171) | 3 | 0.642 +- 0.098 | 401 s (27 s per fold) | 1.0 GB |
| `precise` without gene selection (diagnostic only) | 3 | 0.617 +- 0.106 | 332 s | 1.4 GB |

Times for the label-free methods exclude loading; the whole builder (`samplerep2_extra.py`) took 10 s and 2.2 GB.

Synthetic cohort (`spr.data.synthetic(kind='both', seed=1)`, 40 patients, 2 repeats of 5-fold):

| Labels | `cna` | `scslide` | `scitd` | `scslide_pls` | `precise` |
|---|---|---|---|---|---|
| planted signal | 0.771 | 0.745 | 0.995 | 0.642 | 0.938 |
| shuffled | 0.416 | 0.410 | 0.534 | 0.551 | 0.461 |

Not done: no run on a large cohort (the exact neighbour search of `cna` is quadratic in cells and untimed beyond 9,051
cells); no comparison with the official implementations; `scslide_pls` was weaker than `scslide` on the synthetic cohort
and has not been investigated.
