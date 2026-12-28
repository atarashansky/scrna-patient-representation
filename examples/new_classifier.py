"""python3 examples/new_classifier.py [cohort]   A new classifier on the shipped patient-level features, scored like every
row of the benchmark: same folds, everything fitted on the training patients of each fold, AUROC of the pooled out-of-fold
scores per repeat (results.csv) and AUROC inside each test fold (the number the page ranks by). No cells are downloaded.
Change `X` and `model` below to try your own; other tables are listed in benchmark/README.md."""
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

B = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'benchmark')
cohort = sys.argv[1] if len(sys.argv) > 1 else 'covid_combat_2022'
T = np.load(f'{B}/features/{cohort}/standard.npz')                       # sample, patient, y, groups + one table per representation
S = pd.read_csv(f'{B}/splits/{cohort}.csv', dtype={'sample': str})       # sample, patient, group, label, r0 ... r19 (test fold per repeat)
assert (S['sample'].to_numpy() == T['sample']).all()                     # rows of the features are in the order of the split file
y = S.label.to_numpy(); X = np.hstack([T['pca_mean'], T['composition']])
model = lambda seed: RandomForestClassifier(300, random_state=seed, class_weight='balanced')

pooled, in_fold = [], []
for r in range(10):                                                      # 10 of the 20 saved repeats
    F = S[f'r{r}'].to_numpy(); P = np.zeros(len(y))
    for k in np.unique(F):
        tr, te = F != k, F == k                                          # folds are over patients: a patient is never on both sides
        P[te] = model(r).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        if 0 < y[te].sum() < te.sum(): in_fold.append(roc_auc_score(y[te], P[te]))
    pooled.append(roc_auc_score(y, P))
print(f'{cohort}: {len(y)} samples, {X.shape[1]} features')
print(f'your model                          AUROC {np.mean(pooled):.3f} +- {np.std(pooled):.3f} (pooled)   {np.mean(in_fold):.3f} (per fold)\n')

R = pd.read_csv(f'{B}/metrics.csv').query('cohort == @cohort').merge(pd.read_csv(f'{B}/methods.csv')[['method', 'name', 'on_page']], on='method')
R = R[R.on_page].sort_values('auroc_fold', ascending=False).reset_index(drop=True)
show = sorted(set(range(5)) | set(R.index[R.method.isin(['pseudobulk', 'pca_mean', 'composition', 'ours_v3'])]))
print(f'benchmark rows on this cohort ({len(R)} methods; top 5 and reference rows), place by per-fold AUROC')
for i in show: print(f'{i + 1:3d}. {R.name[i][:44]:44s} AUROC {R.auroc[i]:.3f} (pooled)   {R.auroc_fold[i]:.3f} (per fold)   repeats {R.repeats[i]}')
print(f'your model would place {int((R.auroc_fold > np.mean(in_fold)).sum()) + 1} of {len(R) + 1} by per-fold AUROC')
