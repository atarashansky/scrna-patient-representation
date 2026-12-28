# Leakage audit, 2026-12-27

Question: does any method of the benchmark see the labels of its test patients? Two kinds of evidence: a shuffled-label run
of the real method builders (section 2), and a reading of the code (section 3). Section 4 lists the label-free steps that are
computed on all cells (transductive), which the page has to state. Section 5 says what was not covered.

Raw rows of the shuffled-label run: `docs/leakage_perm.csv` (cohort, permutation, method, repeat, within-fold AUROC, pooled
AUROC, folds scored, correlation of the permuted labels with the real ones, seconds). The audit scripts were kept outside the
repository (scratch folder) and nothing in `results/` or `runs/splits/` was written by them.

## Summary

- **Shuffled labels: no method is flagged.** 27 methods, 6 cohorts, 1,590 cohort x permutation units (7,746
  cross-validation repeats): the mean within-fold AUROC over all units is 0.500 (pooled out-of-fold AUROC 0.496); the mean of
  the 27 method means is 0.494. The highest methods are `ours_v3` 0.514 (SE 0.011), `ours_v1+f` 0.513 (0.011), `precise`
  0.513 (0.021), `ct_pseudobulk_comp+f` 0.512 (0.014) and `pseudobulk` 0.512 (0.012); the largest excess over 0.50 is 1.2
  standard errors (threshold 2.5).
- **The test can see a leak.** A deliberately leaky control (the 10 genes chosen with the labels of all patients, test
  patients included, otherwise `best10_genes`) scores 0.943 (SE 0.009) under the same shuffled labels.
- **Code reading: no use of test labels inside the folds** (section 3.2).
- **One MUST-FIX outside the folds:** the Gondal converter filtered cells by a cell-level outcome field, which removed cells
  from label-0 samples only in `icb_yost` (section 3.1). A shuffled-label test cannot detect this.
- **To disclose:** the label-free preprocessing is transductive (section 4), and some design choices were made after
  looking at results on the benchmark cohorts (section 3.3).

## 1. Method of the shuffled-label test

- Cohorts: `icb_alvarez_breckenridge` (21 patients), `aml_gse279904` (22), `covid_bost_2021` (20), `breast_griffiths_2021`
  (25), `icb_bassez` (80 samples of 40 patients), `covid_combat_2022` (77).
- Labels: for permutation j the patient labels are permuted with `numpy.random.default_rng(1000 + j)`; every sample of a
  patient keeps one common label (in `icb_bassez` both samples of a patient move together), so class counts and the group
  structure are those of the real cohort. The features, cell types and caches (`runs/prep`, `runs/blocks`, `runs/emb`) are
  untouched.
- Folds: rebuilt for the permuted labels by the benchmark's own `spr.protocol.get_splits` (stratified group 5-fold over
  patients, seed = repeat), with the module's root pointed at the scratch folder so the fold files were written there.
- Methods: built by a copy of the dispatch in `bench.py` (`main`, lines 53-89) that calls the same functions
  (`fp_hybrid`, `fp_blocks`, `fp_select`, `fp_model`, `cv_auc_mil`, `tuned_oof`, `cellmlp_oof`, `precise_oof`,
  `fp_scslide_pls`, `bench.reps`, `bench.Blocks`) and runs the loop of `spr.protocol.evaluate` without the recording step.
  `record` and `evaluate` were replaced by functions that raise, so nothing could reach `results/`.
- Harness check with the REAL labels and the REAL saved folds on `icb_alvarez_breckenridge`, repeats 0-4: the pooled AUROC of
  `pseudobulk`, `ours_v3`, `ours_v1+f`, `best10_genes` and `composition` came out as 0.733, 0.796, 0.785, 0.506 and 0.496,
  equal to the means of the same repeats in `results/v2.csv` (0.7333, 0.7963, 0.7852, 0.5056, 0.4963).
- Score: the AUROC is computed inside each test fold and averaged over the folds of a repeat ("within-fold"); the
  benchmark's own number, the AUROC of the pooled out-of-fold scores of a repeat, is given next to it.
- Statistics: one unit = one cohort under one permutation (its repeats averaged). Per method the table gives the mean and the
  standard error (s.d. of the units / square root of their number) over all units. A method is flagged when its mean exceeds
  0.50 by more than 2.5 standard errors. Units of one cohort share their features, so the standard error is approximate.
- Size of the run: block methods 10 permutations x 5 repeats per cohort (60 units); `mil_max`, `mil_abmil`, `pca~cellmlp`,
  `scslide_pls` 3 permutations x 5 repeats (18 units); `mil_max~tuned`, `mil_abmil~tuned` 3 permutations x 5 repeats on the
  four small cohorts and 3 x 2 on `icb_bassez` and `covid_combat_2022` (18 units; the benchmark itself runs them with 5
  repeats); `precise` 7 permutations x 1 repeat (42 units; the benchmark runs it with 5 repeats; cut for CPU time). The four block methods that were
  highest after 10 permutations got 10 more (120 units), see below the table.
- Machine limits: CPU only (`CUDA_VISIBLE_DEVICES=` empty), two E-cores, one process at a time.

## 2. Shuffled-label AUROC per method

Expected value without leakage: 0.50. Sorted by the within-fold mean.

| method | cohorts | units (cohort x permutation) | fits scored (unit x repeat) | within-fold AUROC, mean | SE | (mean - 0.5) / SE | pooled AUROC, mean | SE | flag |
|---|---|---|---|---|---|---|---|---|---|
| `CONTROL_leaky` | 6 | 60 | 300 | 0.943 | 0.009 | +49.58 | 0.939 | 0.009 | FLAG |
| `ours_v3` | 6 | 120 | 600 | 0.514 | 0.011 | +1.22 | 0.506 | 0.010 |  |
| `ours_v1+f` | 6 | 120 | 600 | 0.513 | 0.011 | +1.20 | 0.507 | 0.010 |  |
| `precise` | 6 | 42 | 42 | 0.513 | 0.021 | +0.62 | 0.497 | 0.018 |  |
| `ct_pseudobulk_comp+f` | 6 | 60 | 300 | 0.512 | 0.014 | +0.86 | 0.507 | 0.013 |  |
| `pseudobulk` | 6 | 120 | 600 | 0.512 | 0.012 | +1.03 | 0.505 | 0.010 |  |
| `scslide` | 6 | 60 | 300 | 0.512 | 0.021 | +0.55 | 0.508 | 0.018 |  |
| `pseudobulk+rf` | 6 | 60 | 300 | 0.511 | 0.019 | +0.58 | 0.479 | 0.017 |  |
| `best10_ctgenes` | 6 | 120 | 600 | 0.510 | 0.011 | +0.88 | 0.506 | 0.011 |  |
| `uce4_ctfc+f` | 6 | 60 | 300 | 0.508 | 0.018 | +0.47 | 0.507 | 0.017 |  |
| `scitd` | 6 | 60 | 300 | 0.504 | 0.016 | +0.27 | 0.493 | 0.014 |  |
| `mil_max` | 6 | 18 | 90 | 0.504 | 0.022 | +0.18 | 0.492 | 0.019 |  |
| `composition` | 6 | 60 | 300 | 0.501 | 0.017 | +0.05 | 0.499 | 0.014 |  |
| `simple_all+f` | 6 | 60 | 300 | 0.500 | 0.016 | -0.00 | 0.494 | 0.014 |  |
| `best10_genes` | 6 | 60 | 300 | 0.497 | 0.016 | -0.18 | 0.493 | 0.016 |  |
| `gloscope` | 6 | 60 | 300 | 0.497 | 0.017 | -0.18 | 0.493 | 0.014 |  |
| `best_gene` | 6 | 60 | 300 | 0.493 | 0.013 | -0.51 | 0.492 | 0.012 |  |
| `ctpca_fc+f` | 6 | 60 | 300 | 0.492 | 0.014 | -0.57 | 0.494 | 0.013 |  |
| `pilot` | 6 | 60 | 300 | 0.490 | 0.016 | -0.59 | 0.493 | 0.013 |  |
| `best_state` | 6 | 60 | 300 | 0.489 | 0.019 | -0.60 | 0.496 | 0.017 |  |
| `kme` | 6 | 60 | 300 | 0.487 | 0.018 | -0.72 | 0.493 | 0.015 |  |
| `mfa_ct` | 6 | 60 | 300 | 0.483 | 0.018 | -0.92 | 0.488 | 0.015 |  |
| `cna` | 6 | 60 | 300 | 0.483 | 0.022 | -0.79 | 0.482 | 0.017 |  |
| `pca~cellmlp` | 6 | 18 | 90 | 0.475 | 0.022 | -1.14 | 0.460 | 0.020 |  |
| `mil_abmil` | 6 | 18 | 90 | 0.473 | 0.023 | -1.18 | 0.459 | 0.020 |  |
| `mil_max~tuned` | 6 | 18 | 72 | 0.471 | 0.020 | -1.43 | 0.471 | 0.017 |  |
| `mil_abmil~tuned` | 6 | 18 | 72 | 0.460 | 0.020 | -1.94 | 0.465 | 0.018 |  |
| `scslide_pls` | 6 | 18 | 90 | 0.430 | 0.017 | -4.08 | 0.426 | 0.016 |  |

`CONTROL_leaky` is the positive control, not a benchmark method. "fits scored" counts cross-validation repeats (each is 5
folds; every test fold of every repeat contained both classes and was scored).

The four block methods that were highest after the first 10 permutations (`pseudobulk`, `ours_v1+f`, `ours_v3`,
`best10_ctgenes`; means 0.525, 0.524, 0.520, 0.518, none flagged) were given 10 more permutations. On the new permutations
alone they scored 0.499, 0.503, 0.508 and 0.502; the table pools all 20.

Mean over all methods and permutations, per cohort (control excluded):

| cohort | units | within-fold AUROC | pooled AUROC |
|---|---|---|---|
| `icb_alvarez_breckenridge` | 265 | 0.514 | 0.505 |
| `aml_gse279904` | 265 | 0.482 | 0.478 |
| `covid_bost_2021` | 265 | 0.524 | 0.515 |
| `breast_griffiths_2021` | 265 | 0.498 | 0.495 |
| `icb_bassez` | 265 | 0.475 | 0.475 |
| `covid_combat_2022` | 265 | 0.510 | 0.507 |

Within a cohort all methods see the same permuted labels and largely the same features, so their deviations from 0.50 move
together (a random labelling of 20 patients can line up with a real axis of variation by chance). That is why the standard
errors are computed over cohort x permutation units and not over repeats.

## 3. Code-reading findings

Files read in full: `CLAUDE.md`, `REPRODUCE.md`, `bench.py`, `spr/protocol.py`, `spr/evaluate.py`, `spr/core.py`, `spr/methods.py`,
`spr/baselines2.py`, `build_blocks.py`, `gene_extra.py`, `prep_cache.py`, `hvg_cells.py`, `spr/mil.py`, `spr/mil2.py`, `spr/mil3.py`,
`spr/mil4.py`, `spr/mil_tuned.py`, `spr/cellprobe.py`, `spr/samplerep2.py`, `samplerep2_extra.py`, `embed_extra.py`, `spr/embed2.py`,
`spr/data.py`, `fm/geneformer_ft.py`. Line numbers are those of the working tree on 2026-12-27.

### 3.1 MUST-FIX (confirmed; cohort already excluded from the page): label-dependent cell filter in the Gondal converter

`prep/gondal_icb.py:17` keeps only the CELLS whose `Combined_outcome` is Favourable or Unfavourable before samples are built.
In a study where part of a labelled sample's cells carry another value, cells are removed from some samples only, and which
samples lose cells can depend on the label. This is confirmed for one cohort by the repository's own corrected conversion
(`prep/gondal_icb_v2.py`, untracked, written 2026-12-27; output `data/icb_yost_r2/meta.json`, key `fix`): in `icb_yost` the
filter removed 2,479 cells, all of type Malignant, from 4 samples, all 4 with label 0 and none with label 1 (74,026 -> 76,505
cells after the fix; 27 samples before and after). Composition and per-type features of `icb_yost` therefore carry
information that exists only because of the label. The shuffled-label test cannot see this kind of leak, because the
information is in the features, not in the fitting. Consequences:

- Status on 2026-12-27: already acted on in the repository while this audit ran. Commit 8846d3a removes `icb_yost` from
  the page (`site/build_data.py`), adds the corrected converter and documents the problem in `docs/COHORTS.md`. Still to
  check before publishing: `results/v2.csv` keeps 1,918 `icb_yost` rows computed on the filtered cell set, so any table or
  average rank built directly from that file (for example by `summarize2.py`) must exclude the cohort as well. The note in
  `site/build_data.py` adds that in the corrected cohort malignant cells occur only in non-responders' pre-treatment
  samples, which is a confound of the source data and a reason to keep the cohort out, not something a rerun fixes.
- `icb_alvarez_breckenridge`, `icb_bassez` and `icb_pozniak` come from the same converter. No `_r2` folder exists for them
  at the time of writing; by the rule stated in the docstring of `prep/gondal_icb_v2.py` (a cohort is rewritten only when its
  cell set differs) that would mean they are unaffected. Checked independently for this audit from
  the `obs` table of `raw/cellxgene/gondal_icb.h5ad` (cells of samples that have a Favourable or Unfavourable cell, counted
  by their own outcome value): Alvarez_Breckenridge 0 cells with another value (21 samples, 9,051 cells), Bassez 0 (80
  samples, 203,453 cells), Pozniak 0 (28 samples), Yost 2,479 cells in 4 samples, all 4 labelled Unfavourable. So the filter
  changed `icb_yost` only.

### 3.2 No use of test labels found inside the folds

- Splits: `spr/protocol.py:14-21` (`StratifiedGroupKFold` over patients, seed = repeat). Checked on the saved files of
  `icb_bassez` (80 samples / 40 patients), `icb_yost` (27 / 14) and `sade_feldman_2018` (48 / 32): no patient is split across
  folds in any of the 20 repeats, and the labels and groups stored in `runs/splits`, `runs/blocks` and `runs/prep` agree.
  Every test fold of the eight cohorts inspected contains both classes.
- Standard classifier and fusion: standardisation on training rows (`spr/evaluate.py:18-20`, `:70-72`,
  `spr/protocol.py:108-110`); C chosen by inner patient-level CV on the training rows with their groups (`spr/evaluate.py:37-49`,
  `:51-63`); fusion weights from the inner AUROC or NNLS on training out-of-fold scores (`spr/evaluate.py:65-80`).
- `fp_select` (`spr/protocol.py:59-66`) and the sparse members of `fp_hybrid` (`spr/protocol.py:98-100`, `:112-118`): feature
  choice, sign and scaling use `y[tr]` / `X[tr]` only; inside `fp_hybrid` the features are re-chosen in each inner fold.
- `fp_model` (`spr/protocol.py:67-74`): no tuning; fitted on training rows.
- Bag models: cell standardisation on training cells and training on `tr` only, no early stopping, no validation split
  (`spr/mil.py:41-47`, `spr/mil2.py:69-74`, `spr/mil3.py:63-93`, `spr/mil4.py:242-245` and `_fold`). ScRAT pseudo-patients,
  RECIPE synthetic patients and the CloudPred / RECIPE mixtures are built from training patients only (`spr/mil3.py:74-75`,
  `:84`; `spr/mil4.py` `_recipe`).
- Tuned variants: the grid is scored on a 3-fold split of the training patients that respects groups, then refitted
  (`spr/mil_tuned.py:21-29`; CellCNN in `spr/mil4.py` `_fold`, same pattern).
- Cell-level models: training cells are `ctr` = cells of training samples (`spr/cellprobe.py:10-16`,
  `spr/samplerep2.py:174-180`, `fm/geneformer_ft.py:43-49`). Label and weight vectors are built for all cells but are only
  indexed with training cells.
- Supervised scSLIDE: the PLS model is fitted on training cells (`spr/samplerep2.py:95-96`); see 4 for its label-free part.
- Cell subsets: embeddings stored for a subset `idx` are always paired with `sidx[idx]` and `types[idx]`
  (`bench.py:63-65`, `:71`, `:76`; `spr/methods.py:118`, `:123`; `build_blocks.py:17-18`). Checked on the files of eight
  cohorts: every `runs/emb/<cohort>_*.npz` has as many rows as indices, indices sorted and inside the cohort's cell count,
  and at least one cell of every sample.
- `bench.py:47` and `build_blocks.py:23` assert that the bag cache and the block file describe the same samples.

### 3.3 Not leakage, but worth knowing before the page goes up

- **Metric.** The benchmark's number is the AUROC of the pooled out-of-fold scores of a repeat (`spr/protocol.py:26-28`),
  not the mean of within-fold AUROCs. Both are reported in section 2; under shuffled labels both centre on 0.50.
- **`scslide_pls` is below chance under shuffled labels** (table in section 2). This is the opposite of a leak: its
  supervised embedding is fitted on the training cells and the held-out samples are then placed in a space shaped by labels
  they do not share. It means the baseline is handicapped on small cohorts, and its real score should be read with that in mind.
- **Design decisions made on the benchmark cohorts.** `spr/methods.py:16-21` (`_populated`) was introduced because per-group
  pseudobulk scored 0.25 on Sade-Feldman (its docstring says so); `fp_hybrid` (`spr/protocol.py:89-90`) was written after a
  full rerun; `docs/log.md:41-42` states that there is no held-out split. These are choices informed by test-fold results on
  the same cohorts that are reported. No shuffled-label test can measure that; it has to be stated, and the cohorts added after
  a method was frozen are the cleaner evidence.
- **Cell-type annotations come from the authors** (`spr/core.py:43-46`, used by `spr/methods.py:6-7`). They are label-free
  in code, but an annotation made by authors who knew the outcome can encode it (state names such as exhausted or
  proliferating T cells in `icb_yost`). Not testable here.
- **Timing of samples.** `icb_bassez` has 40 pre- and 40 on-treatment samples, `aml_gse279904` is post-treatment
  (`data/*/meta.json`). An on- or post-treatment sample can reflect the response instead of predicting it. Cohort caveat,
  not leakage.

## 4. Transductive, label-free steps (to disclose on the page)

None of these sees the outcome, but each is estimated once on all cells or all samples of a cohort, test patients included.
`inductive.py` exists to measure how much this is worth (methods with the suffix `~infold`).

| step | where |
|---|---|
| 2,000 variable genes chosen on all cells | `spr/core.py:15-22` (reused by `hvg_cells.py:8` for `precise`, `scslide_pls`, `mil_*@hvg`) |
| gene scaling and the 30 principal axes from all cells | `spr/core.py:23-26` |
| k-means cell groups (k = 4, 8, 12, 16, 32, 64) fitted on all cells; Ward tree of the 64 states | `spr/core.py:29-42` |
| cell types = authors' annotation, else k-means with k = 12 | `spr/core.py:43-46`, `spr/methods.py:6-7` |
| which cell types / groups count as populated (share of ALL samples with at least 5 cells) | `spr/methods.py:16-21` |
| cohort-mean imputation where a sample has too few cells of a type | `spr/methods.py:22-24`, `:125-126`; `spr/baselines2.py:48-53`; `build_blocks.py:18-19`; `spr/embed2.py:48-55` |
| shrinkage reference of the state / pathway blocks = mean over all samples | `spr/core.py:57-59` with `rows=None` at `spr/methods.py:42`, `:44`, `:81-84`; `gene_extra.py:11` |
| per-gene scale inside pathway scores from all cells | `spr/methods.py:90-98`; per-cell pathway scores `build_blocks.py:22` |
| tree balances referenced to the cohort ratio; quantile features scaled by the cohort s.d. | `spr/methods.py:51-59`, `:60-68` |
| ligand-receptor block: the 200 scores with the largest variance over all samples | `spr/methods.py:100-108` |
| gene table for `best_gene` / `best10_genes`: genes detected in at least 1% of all cells | `spr/methods.py:134-136`; state table `:137-138` |
| GloScope: divergences between all pairs of samples, then MDS of all samples | `spr/methods.py:147-159` |
| kernel mean embedding bandwidth from 2,000 cells of the cohort | `spr/baselines2.py:14-20` |
| PILOT: cell-type centroids from all cells, MDS of all samples | `spr/baselines2.py:28-37` |
| multi-view factors: centring and SVD over all samples | `spr/baselines2.py:39-46` |
| CNA: cell graph and principal components over all samples | `spr/samplerep2.py:45-60`, `samplerep2_extra.py:10` |
| scSLIDE: landmarks, chi-square residuals and diffusion map over all samples | `spr/samplerep2.py:63-84`, `samplerep2_extra.py:11` |
| supervised scSLIDE: landmarks from all cells; the residual table and diffusion map include the test samples (PLS itself is training-only) | `spr/samplerep2.py:93`, `:97-98` |
| scITD-like: gene selection, scaling and Tucker factors over all samples | `spr/samplerep2.py:123-143`, `samplerep2_extra.py:12` |
| parametric MiCS and parametric UMAP trained on cells of all samples | `spr/embed2.py:24-47`, `embed_extra.py:6-7` |
| bag models and `pca~cellmlp` take the all-cell principal components as input (their standardisation is training-only) | `prep_cache.py:5-6`, `spr/mil.py:41` |
| foundation-model embeddings are zero-shot per cell; the cap of cells per sample is a seeded draw without labels | `fm/*_embed.py`, `spr/methods.py:112-127` |

## 5. What was not tested

- Methods not run under shuffled labels: everything outside the list in section 2, in particular the other bag models
  (`mil_mean`, `mil_gated`, `mil_trans`, `mil_clam`, `mil_dsmil`, `mil_dtfd`, `mil_acmil`, all of `spr/mil3.py` and
  `spr/mil4.py`, the `@path` and `@<fm>` variants), `+eq`, `+nnls`, `+gb`, `best_any`, the ablations, `ours_v2`, `ours_gene`,
  `pmics_*`, `pumap_*`, the other foundation-model blocks (`geneformer_*`, `scgpt`, `scvi_census`), `<fm>~cellmlp`, and the
  `~infold` variants of `inductive.py`. Their code was read (section 3.2) but not exercised.
- `fm/geneformer_ft.py` (`geneformer_v2~finetune`) needs CUDA and was not run; read only.
- Reduced runs: `precise` 7 permutations x 1 repeat; tuned bag models 2 repeats on the two large cohorts; bag models,
  `pca~cellmlp` and `scslide_pls` 3 permutations (standard errors 0.017 to 0.023, so a leak worth less than about 0.05 AUROC
  would not be flagged for those methods; for the block methods the limit is about 0.03 to 0.05).
- Everything ran on CPU. `mil_max`, `mil_abmil` and the tuned variants are CPU code in the benchmark as well
  (`spr/mil.py:42` uses CUDA only for `mil_trans`); `pca~cellmlp` uses the GPU when there is one (`spr/cellprobe.py:7`), so
  its benchmark runs were on GPU and the audit run was the same code on CPU.
- Cohorts: 6 of the benchmark's cohorts. Group handling was additionally checked on the saved folds of `icb_yost` and
  `sade_feldman_2018`, but no method was run on them. `sade_feldman_2018` has 4 patients whose samples carry different
  labels; folds still keep each patient together.
- What a shuffled-label test cannot see: label information that is already in the features (section 3.1), outcome-aware
  cell-type annotations, the label rules and exclusions of the converters under `prep/` (only `prep/gondal_icb.py` was read),
  batch or site confounded with the outcome, and choices of method design made on the benchmark cohorts (section 3.3).
- The foundation-model embedding scripts (`fm/*_embed.py`) were not read line by line; they produce per-cell embeddings
  from pretrained weights and are only checked through `uce4_ctfc+f` and the index check above.
- `results/v2.csv` was not re-derived; only the five harness-check numbers of section 1 were compared with it.

