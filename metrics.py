"""python3 metrics.py   Further metrics from the saved out-of-fold scores (results/oof/<cohort>/<method>.npy, repeats x patients),
no refitting. Writes results/metrics.csv: cohort, method, repeats, auroc, bacc, ap, sens80 (pooled over the five folds, means over
repeats) and the same four with the suffix _fold (computed inside each test fold, then averaged over folds and repeats).
  auroc   area under the ROC curve (recomputed here; must equal results/v2.csv)
  bacc    balanced accuracy when the n_pos highest-scored patients are called positive (the cut needs no calibration)
  ap      average precision (chance level = share of positives, which differs between cohorts)
  sens80  sensitivity at the cut with specificity >= 0.80 (highest sensitivity among such cuts)
The saved scores are decision values, not probabilities, for nearly every method, so calibration (Brier) cannot be scored."""
import os, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
def bacc_at_prevalence(y, p):
    """Expected balanced accuracy when the n_pos highest-scored patients are called positive, ties at the cut broken at random."""
    k = int(y.sum()); cut = np.sort(p)[::-1][k - 1]; above = p > cut; tie = p == cut; frac = (k - above.sum()) / tie.sum(); w = above + frac * tie
    return 0.5 * (w[y == 1].mean() + (1 - w[y == 0]).mean())
def sens_at_spec(y, p, spec=0.8):
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False); return float(tpr[fpr <= 1 - spec + 1e-12].max())
def fast(y, p):
    """AUROC, balanced accuracy at the prevalence cut, average precision and sensitivity at >= 80% specificity of one small set of scores."""
    a, b = p[y == 1], p[y == 0]; v = np.unique(p)[::-1]; tp = (a[None] >= v[:, None]).sum(1); fp = (b[None] >= v[:, None]).sum(1); rec = tp / len(a)
    return (((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean()), bacc_at_prevalence(y, p), float((np.diff(np.r_[0, rec]) * tp / (tp + fp)).sum()), float(np.r_[0, rec[fp / len(b) <= 0.2 + 1e-12]].max()))
def per_fold(y, P, F):
    """The same four metrics computed inside each test fold and averaged over folds and repeats: unlike the pooled versions they
    do not depend on a method's scores being on the same scale in every fold."""
    return np.mean([fast(y[F[r] == j], P[r][F[r] == j]) for r in range(len(P)) for j in np.unique(F[r]) if 0 < y[F[r] == j].sum() < (F[r] == j).sum()], axis=0)
_y = np.r_[np.ones(7), np.zeros(9)].astype(int); _p = np.random.default_rng(0).normal(size=16).round(1)
assert np.allclose(fast(_y, _p), [roc_auc_score(_y, _p), bacc_at_prevalence(_y, _p), average_precision_score(_y, _p), sens_at_spec(_y, _p)])
rows = []
for d in sorted(glob.glob('results/oof/*')):
    c = os.path.basename(d); f = f'runs/prep/{c}.npz'
    if not os.path.exists(f) or not os.path.exists(f'runs/splits/{c}.npz'): continue
    y = np.load(f)['y'].astype(int); S = np.load(f'runs/splits/{c}.npz'); F = S['F']; assert (S['y'] == y).all()
    for g in sorted(glob.glob(d + '/*.npy')):
        P = np.load(g)
        if P.ndim != 2 or P.shape[1] != len(y) or not np.isfinite(P).all(): print('skipped', g, P.shape); continue
        pooled = np.mean([fast(y, p) for p in P], axis=0); fold = per_fold(y, P, F)
        rows.append(dict(cohort=c, method=os.path.basename(g)[:-4], repeats=len(P), auroc=pooled[0], bacc=pooled[1], ap=pooled[2], sens80=pooled[3], auroc_fold=fold[0], bacc_fold=fold[1], ap_fold=fold[2], sens80_fold=fold[3], prevalence=y.mean()))
m = pd.DataFrame(rows); m.to_csv('results/metrics.tmp', index=False); os.replace('results/metrics.tmp', 'results/metrics.csv')
v = pd.read_csv('results/v2.csv').groupby(['cohort', 'method']).auc.mean().rename('v2').reset_index().merge(m, on=['cohort', 'method'], how='outer')
both = v.dropna(subset=['v2', 'auroc']); print(len(m), 'rows;', 'max |auroc - v2| =', float((both.auroc - both.v2).abs().max()), '; only in v2:', int(v.auroc.isna().sum()), '; only in oof:', int(v.v2.isna().sum()))
