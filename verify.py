"""python3 verify.py   Recomputes every AUROC of benchmark/results.csv from the shipped out-of-fold scores.

Needs only this repository and numpy, pandas, scikit-learn: no download, no cells, no GPU. For every cohort it checks that
  1. the fold table (benchmark/splits/<cohort>.csv) equals the binary copy (.npz) and never puts a patient in two folds;
  2. every cohort x method of results.csv has a score file benchmark/oof/<cohort>/<method>.npy (repeats x samples) and back;
  3. the AUROC of each repeat, recomputed from the scores and the labels, equals the row of results.csv;
  4. the per-fold AUROC of benchmark/metrics.csv (the number the page ranks by) is reproduced as well.
Prints one line per cohort and the largest absolute difference; exits with status 1 if anything is off (tolerance 1e-9)."""
import glob, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

def pair_auc(y, p):
    """AUROC as the share of (class 1, class 0) pairs ranked correctly, ties counted half; used for the small test folds."""
    a, b = p[y == 1][:, None], p[y == 0][None]; return (a > b).mean() + 0.5 * (a == b).mean()


B = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmark'); TOL = 1e-9
res = pd.read_csv(f'{B}/results.csv'); met = pd.read_csv(f'{B}/metrics.csv').set_index(['cohort', 'method'])
problems, worst, worst_fold, pairs, rows = [], 0.0, 0.0, 0, 0
for c, rc in res.groupby('cohort'):
    S = pd.read_csv(f'{B}/splits/{c}.csv', dtype={'sample': str, 'patient': str}); y = S.label.to_numpy().astype(int)
    F = S[[k for k in S.columns if k[0] == 'r' and k[1:].isdigit()]].to_numpy().T
    z = np.load(f'{B}/splits/{c}.npz')
    if not ((z['F'] == F).all() and (z['y'] == y).all() and (z['groups'] == S.group.to_numpy()).all()): problems.append(f'{c}: splits csv and npz differ')
    if any(S.groupby('patient')[f'r{r}'].nunique().max() > 1 for r in range(len(F))): problems.append(f'{c}: a patient is in two folds')
    files = {os.path.basename(f)[:-4] for f in glob.glob(f'{B}/oof/{c}/*.npy')}; listed = set(rc.method)
    if files != listed: problems.append(f'{c}: results.csv and oof/ list different methods: {sorted(files ^ listed)[:5]}')
    dmax = fmax = 0.0
    for m, v in rc.groupby('method'):
        if m not in files: continue
        P = np.load(f'{B}/oof/{c}/{m}.npy'); v = v.sort_values('repeat')
        if P.shape != (len(v), len(y)): problems.append(f'{c} {m}: scores have shape {P.shape}, expected {(len(v), len(y))}'); continue
        d = np.abs(np.array([roc_auc_score(y, p) for p in P]) - v.auc.to_numpy()).max(); dmax = max(dmax, d); pairs += 1; rows += len(v)
        fold = np.mean([pair_auc(y[F[r] == k], P[r][F[r] == k]) for r in range(len(P)) for k in np.unique(F[r]) if 0 < y[F[r] == k].sum() < (F[r] == k).sum()])
        f = abs(fold - met.at[(c, m), 'auroc_fold']) if (c, m) in met.index else np.inf; fmax = max(fmax, f)
        if d > TOL or f > TOL: problems.append(f'{c} {m}: pooled AUROC differs by {d:.2e}, per-fold AUROC by {f:.2e}')
    worst = max(worst, dmax); worst_fold = max(worst_fold, fmax)
    print(f'{c:32s} {len(y):4d} samples  {len(listed):4d} methods  max |diff| {dmax:.1e}  per-fold {fmax:.1e}')
print(f'\n{res.cohort.nunique()} cohorts, {pairs} cohort x method pairs, {rows} result rows recomputed')
print(f'max abs difference, AUROC per repeat vs results.csv: {worst:.3e}')
print(f'max abs difference, per-fold AUROC vs metrics.csv:   {worst_fold:.3e}')
for p in problems[:40]: print('PROBLEM', p)
print('OK' if not problems else f'FAILED: {len(problems)} problems'); sys.exit(1 if problems else 0)
