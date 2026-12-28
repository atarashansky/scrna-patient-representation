# Research log

## 2026-12-24

- Harness flaw found and fixed: pooled out-of-fold scores carried each fold's intercept, which encodes the training fold's class
  balance and pushes the pooled AUROC of a no-signal method below 0.5. Scores are now pooled without the intercept. Label
  permutation on Sade-Feldman gives about 0.5 for four methods (5 permutations each, noisy at 32 patients).
- Sade-Feldman 2018 (48 biopsies, 32 patients, about 340 cells per biopsy, no author cell types in GEO, so k-means groups): per-group
  pseudobulk on 2,000 genes with ALL 12 groups scored AUROC 0.25, also with per-fold AUROC and any regularisation strength, while
  "is the group present" alone scored 0.82. 39% of sample-group pairs have fewer than 5 cells. Restricting within-group features to
  groups populated in most samples removes the effect (0.55 to 0.77). Mechanism not established. Consequence: every method
  (baselines and ours) uses within-group features only for populated groups.
- First table, 6 drug-response cohorts (Sade-Feldman, four studies from the Gondal collection, Deng CAR-T), 20 x 5-fold patient-level
  CV, AUROC. Average rank: ours_v1 with late fusion 2.83, per-cell-type pseudobulk + composition with late fusion 3.50, the same
  concatenated 4.00, ours_v1 concatenated 4.33, per-cell-type pseudobulk 4.83, pseudobulk 5.17, per-cell-type PCA concatenated 5.58,
  composition 7.17, mean pooling on PCA 7.58. Not a claim yet: six small cohorts, differences mostly inside the repeat spread, no
  foundation-model or published-method baselines, ligand-receptor block inactive (no pair list downloaded), pathways = Hallmark only.
- Open problem: icb_yost (14 patients, 7 vs 7) scores 0.35 to 0.52 for every method. Suspected small-sample bias of stratified CV in a
  balanced cohort; needs a permutation null per cohort before its numbers are interpreted.
- Pre- and post-treatment samples are both in the cohorts for now; a pre-treatment-only variant is the clinically relevant one.
- cart_li_2023 added (35 of 59 patients have a known 3-month response). It contains the Deng 2020 patients, so cart_deng_2020 is
  excluded from summaries from now on (not yet enforced in summarize.py).
- Permutation baseline (permnull.py, 40 label permutations): the permuted mean is about 0.5 (0.46 to 0.52), so the harness is not
  biased, but the spread is very wide: sd 0.12 to 0.19, 5%..95% range roughly 0.26..0.70 for cohorts of 14 to 35 patients. The
  below-chance scores on icb_yost and cart_li_2023 are inside that range: no detectable signal, not an anti-signal.
  Consequence: on cohorts this small an AUROC between about 0.3 and 0.7 says nothing, and average rank over them is mostly noise.
  Priority moves to large cohorts (Liu 2025 lung, 234 patients; COVID severity; lupus), and every cohort gets a permutation range.

## 2026-12-24 evening: three larger cohorts

Added nsclc_liu_2025 (242 patients, MPR/pCR vs non-MPR, post-treatment specimens, 2,000 cells per patient), covid_stephenson_2021
(85 patients, severe/critical vs milder, D0) and covid_combat_2022 (77 patients, severe/critical vs mild). `summarize.py` now leaves
out cart_deng_2020 (its patients are in cart_li_2023).

On the three larger cohorts ours_v1+f is first on each: lung 0.827 (ct_pca_concat 0.822, sd over repeats 0.005 and 0.013: a tie),
Stephenson 0.760 (pca_mean 0.739), COMBAT 0.895 (ct_pca_concat 0.856). Average rank over 9 cohorts: ours_v1+f 2.11, ours_v1 3.78,
ct_pca_concat 4.17, pseudobulk 4.78. Permutation range on Stephenson (pca_mean, 40 permutations): 0.36..0.63.

Notes: per-cell-type pseudobulk without proportions is poor on the PBMC cohorts (0.56, 0.62). Fusion helps ours (+0.01 to +0.06) and
hurts or does nothing for ct_pseudobulk_comp. Both COVID labels are partly confounded with recruitment site/route.
Still no foundation-model or published patient-level baselines, and no held-out split: the method has not been tuned on these
three cohorts, but nothing here is a held-out result yet.
Permutation ranges (pca_mean, 40 permutations): COMBAT 0.35..0.58 (observed 0.833), lung 0.40..0.57 (observed 0.779).

## 2026-12-24 night: Geneformer, version 2, report

- Geneformer V1-10M and V2-104M (zero-shot, <= 500 cells per sample, mean and per-cell-type): best variant average rank 7.50 of 14.
- ours_v2 (state tree balances, state shifts on nested cuts, sliced distribution quantiles, within-group spread, gene-level shifts at the
  coarsest cut). Ablation on the four larger cohorts: v2 0.847 vs v1 0.837 mean AUROC; state shifts are the necessary part (0.833 without);
  Hallmark block slightly negative; others within noise. Fusion rules (pow2/4/8, nnls): no difference on average, pow2 kept.
- Full protocol, 9 cohorts: v2 is ahead of v1 on the three large cohorts (lung 0.837 vs 0.827, Stephenson 0.787 vs 0.760, COMBAT 0.903 vs
  0.895) and behind on small ones (Alvarez-Breckenridge 0.620 vs 0.776, Pozniak 0.605 vs 0.688, Yost 0.270 vs 0.384), so the average rank
  is v1 3.11, v2 4.78. The small-cohort differences are inside the permutation range; held-out cohorts must decide.
- Lung report (report/): 27 of 64 states differ at q < 0.05 (CCR8+ Treg, CXCL13+ exhausted CD8, proliferating CD8 higher in non-responders;
  FGFBP2+ NK higher in responders). Out-of-fold score vs pathological regression: Spearman 0.61 (n = 232), 0.31 among non-responders.
- Ligand-receptor list downloaded (LIANA consensus, raw/lr), not wired in yet.
