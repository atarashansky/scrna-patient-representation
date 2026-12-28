"""One evaluation protocol for every method.
* Splits: runs/splits/<cohort>.npz holds, for 20 repeats, the test fold of every sample (stratified 5-fold over PATIENTS, seed = repeat).
  It is written once and read by every method, whatever code path the method uses, so all results are paired fold for fold.
* A method is a function fit_predict(train rows, test rows, repeat, fold) -> scores of the test rows. Everything that looks at the
  outcome (classifier, its tuning, feature choice, network training, fine-tuning) happens inside that call, on the training rows.
* Output: results/v2.csv (cohort, method, repeat, AUROC of the pooled out-of-fold scores) and results/oof/<cohort>/<method>.npy
  (repeats x samples out-of-fold scores), from which paired differences and patient-level bootstrap intervals are computed."""
import os, fcntl, warnings, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from . import evaluate as E
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def get_splits(name, y, groups, repeats=20, folds=5):
    y = np.asarray(y).astype(int); groups = np.asarray(groups); f = f'{R}/runs/splits/{name}.npz'
    if os.path.exists(f):
        d = np.load(f); assert len(d['y']) == len(y) and (d['y'] == y).all() and (d['groups'] == groups).all(), f'{name}: samples differ from the saved splits'; return d['F']
    k = min(folds, np.bincount(np.unique(np.c_[groups, y], axis=0)[:, 1]).min()); F = np.zeros((repeats, len(y)), np.int8)
    for r in range(repeats):
        for j, (_, te) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=r).split(np.zeros(len(y)), y, groups)): F[r, te] = j
    os.makedirs(os.path.dirname(f), exist_ok=True); np.savez(f, F=F, y=y, groups=groups); return F
def done(name, method):
    f = f'{R}/results/v2.csv'
    if not os.path.exists(f): return False
    d = pd.read_csv(f); return bool(((d.cohort == name) & (d.method == method)).any())
def record(name, method, P, y, t=None, verbose=True):
    """Saves out-of-fold scores P (repeats x samples) of a method and its AUROC per repeat."""
    import time; y = np.asarray(y).astype(int); P = np.asarray(P, np.float32); assert np.isfinite(P).all(), method; a = np.array([roc_auc_score(y, p) for p in P]); os.makedirs(f'{R}/results/oof/{name}', exist_ok=True); np.save(f'{R}/results/oof/{name}/{method}.npy', P)
    with open(f'{R}/results/.v2.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX); f = f'{R}/results/v2.csv'; d = pd.DataFrame([dict(cohort=name, method=method, repeat=i, auc=x) for i, x in enumerate(a)])
        if os.path.exists(f): o = pd.read_csv(f); d = pd.concat([o[~((o.cohort == name) & (o.method == method))], d])
        d.to_csv(f + '.tmp', index=False); os.replace(f + '.tmp', f)          # atomic: readers without the lock never see a half-written file
    if verbose: print(f'{method:34s} AUROC {a.mean():.3f} +- {a.std():.3f}   repeats {len(a)}' + (f'  {time.time() - t:.0f}s' if t else ''), flush=True)
    return a
def evaluate(name, method, fit_predict, y, groups, repeats=20, verbose=True):
    """Runs fit_predict over the shared splits; saves AUROCs and out-of-fold scores; returns the AUROC per repeat."""
    import time; t = time.time(); y = np.asarray(y).astype(int); F = get_splits(name, y, groups)[:repeats]; P = np.zeros((len(F), len(y)), np.float32)
    for r in range(len(F)):
        for k in np.unique(F[r]): te = np.flatnonzero(F[r] == k); tr = np.flatnonzero(F[r] != k); P[r, te] = fit_predict(tr, te, r, int(k))
    return record(name, method, P, y, t, verbose)
# ---- adapters for representations (lists of named blocks) ----
def fp_blocks(blocks, y, groups, fusion=False, how='pow2'):
    """The standard classifier: blocks standardised on the training rows, L2 logistic regression, C by inner patient-level CV;
    with fusion, one classifier per block and a weighted vote (weights from the training rows only)."""
    y = np.asarray(y).astype(int); groups = np.asarray(groups)
    def f(tr, te, r, k):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if fusion and len(blocks) > 1: return E._fusion(blocks, tr, te, y, groups, r, how=how)
            X = E._fit_blocks(blocks, tr); Xtr, Xte = E._span(X[tr], X[te]); C, _ = E._inner(Xtr, y[tr], groups[tr], (0.01, 0.1, 1, 10), r); m = LogisticRegression(C=C, max_iter=2000).fit(Xtr, y[tr]); return m.decision_function(Xte) - m.intercept_[0]
    return f
def fp_equal(blocks, y, groups):
    """Fusion with equal weights (ablation of the weighting rule)."""
    y = np.asarray(y).astype(int); groups = np.asarray(groups)
    def f(tr, te, r, k):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); return np.mean([E._fusion([b], tr, te, y, groups, r) for b in blocks], 0)
    return f
def fp_select(X, y, k_feat=1):
    """Single features chosen inside the training rows (largest |AUROC - 0.5|), sign-aligned and averaged."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(int)
    def f(tr, te, r, k):
        A = X[tr]; n1 = int(y[tr].sum()); n0 = len(tr) - n1; a = (rankdata(A, axis=0)[y[tr] == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0) - 0.5
        a = np.where(A.std(0) > 1e-8, a, 0.0); top = np.argsort(-np.abs(a))[:k_feat]; m = A[:, top].mean(0); sd = A[:, top].std(0) + 1e-9; return (((X[te][:, top] - m) / sd) * np.sign(a[top])).mean(1)
    return f
def fp_model(blocks, y, kind):
    """Non-linear classifiers on the concatenated, standardised blocks: random forest (500 trees, library defaults) or gradient-boosted trees (depth 3, 200 rounds, rate 0.05, leaves of at least 5% of the training samples; the library's default leaf size of 20 cannot split cohorts this small)."""
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    y = np.asarray(y).astype(int)
    def f(tr, te, r, k):
        X = E._fit_blocks(blocks, tr); Xtr, Xte = X[tr], X[te]
        if kind == 'tabpfn': return _tabpfn(Xtr, y[tr], Xte, r)
        m = RandomForestClassifier(500, random_state=r, n_jobs=4, class_weight='balanced') if kind == 'rf' else HistGradientBoostingClassifier(random_state=r, max_iter=200, max_depth=3, learning_rate=0.05, min_samples_leaf=max(2, len(tr) // 20), class_weight='balanced'); return m.fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    return f
def _tabpfn(Xtr, ytr, Xte, seed):
    """TabPFN v2 (Hollmann et al., Nature 2025; weights under the Prior Labs License 1.1, tabpfn 2.1.3 run from envs/tabpfn), library
    defaults, no tuning. The model is pretrained for at most 500 features: wider tables are first reduced to
    min(50, training samples - 1) principal components fitted on the training rows."""
    import torch; from tabpfn import TabPFNClassifier
    if Xtr.shape[1] > 500:
        from sklearn.decomposition import PCA
        pc = PCA(min(50, len(Xtr) - 1), random_state=0).fit(Xtr); Xtr, Xte = pc.transform(Xtr), pc.transform(Xte)
    m = TabPFNClassifier(device=os.environ.get('TABPFN_DEVICE', 'cpu'), random_state=seed, n_jobs=1, model_path=f'{R}/models/tabpfn_v2/tabpfn-v2-classifier.ckpt')
    return m.fit(Xtr.astype(np.float32), ytr).predict_proba(Xte.astype(np.float32))[:, 1]
# ---- paired comparison ----
def oof(name, method): return np.load(f'{R}/results/oof/{name}/{method}.npy')
def paired(name, a, b, y, groups, n_boot=2000, seed=0):
    """Method a against method b on one cohort. Returns: mean AUROC of each over the shared repeats, the mean paired difference, the
    share of repeats in which a is higher, and a 95% interval of the difference from a bootstrap over PATIENTS (each repeat's
    out-of-fold scores are converted to ranks and averaged over repeats, giving one score per sample and method)."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(int); groups = np.asarray(groups); A, B = oof(name, a), oof(name, b); n = min(len(A), len(B)); A, B = A[:n], B[:n]
    da = np.array([roc_auc_score(y, p) for p in A]); db = np.array([roc_auc_score(y, p) for p in B]); sa = rankdata(A, axis=1).mean(0); sb = rankdata(B, axis=1).mean(0)
    r = np.random.default_rng(seed); ug = np.unique(groups); rows = [np.flatnonzero(groups == g) for g in ug]; d = []
    while len(d) < n_boot:
        ix = np.concatenate([rows[j] for j in r.integers(0, len(ug), len(ug))])
        if 0 < y[ix].sum() < len(ix): d.append(roc_auc_score(y[ix], sa[ix]) - roc_auc_score(y[ix], sb[ix]))
    lo, hi = np.percentile(d, [2.5, 97.5]); return dict(cohort=name, a=a, b=b, repeats=n, auc_a=da.mean(), auc_b=db.mean(), diff=(da - db).mean(), a_higher=float((da > db).mean()), lo=lo, hi=hi)
# ---- ours, version 3 (written once on 2026-12-25 after the fair rerun; not tuned afterwards) ----
def fp_hybrid(blocks, sparse, y, groups, k_feat=10):
    """Dense and sparse evidence in one vote. Dense members: one regularised classifier per feature block (as in the usual vote).
    Sparse members: for each candidate table in `sparse` (e.g. whole-sample genes, cell type x gene, cell-state proportions) the
    k_feat features most associated with the outcome are chosen on the training patients, sign-aligned and averaged.
    Every member is weighted by (inner AUROC - 0.5)^2, where the inner AUROC comes from a 3-fold split of the training patients
    in which the member is refitted from scratch (for sparse members the features are re-chosen inside each inner fold)."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(int); groups = np.asarray(groups)
    def sel(X, a, b):
        A = X[a]; n1 = int(y[a].sum()); n0 = len(a) - n1; u = (rankdata(A, axis=0)[y[a] == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0) - 0.5
        u = np.where(A.std(0) > 1e-8, u, 0.0); top = np.argsort(-np.abs(u))[:k_feat]; m = A[:, top].mean(0); sd = A[:, top].std(0) + 1e-9; f = lambda R: (((X[R][:, top] - m) / sd) * np.sign(u[top])).mean(1); return f(b) / (f(a).std() + 1e-9)
    def f(tr, te, r, k):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); sc, ws = [], []; inner = None
            if len(np.unique(groups[tr])) >= 6 and min(np.bincount(y[tr])) >= 3:
                inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=r).split(tr, y[tr], groups[tr]))
                if not all(len(np.unique(y[tr][a])) == 2 for a, _ in inner): inner = None
            for _, X in blocks:
                m = X[tr].mean(0); s = X[tr].std(0); ok = s > 1e-8
                if not ok.any(): continue
                Z = (X[:, ok] - m[ok]) / s[ok] / np.sqrt(ok.sum()); Ztr, Zte = E._span(Z[tr], Z[te]); C, a, _ = E._inner_oof(Ztr, y[tr], groups[tr], (0.01, 0.1, 1, 10), r)
                mdl = LogisticRegression(C=C, max_iter=2000).fit(Ztr, y[tr]); sc.append((mdl.decision_function(Zte) - mdl.intercept_[0]) / (mdl.decision_function(Ztr).std() + 1e-9)); ws.append(max(a - 0.5, 0.0) ** 2)
            for X in sparse:
                a = 0.5
                if inner is not None:
                    p = np.zeros(len(tr))
                    for ia, ib in inner: p[ib] = sel(X, tr[ia], tr[ib])
                    a = roc_auc_score(y[tr], p)
                sc.append(sel(X, tr, te)); ws.append(max(a - 0.5, 0.0) ** 2)
            ws = np.array(ws); ws = ws / ws.sum() if ws.sum() > 0 else np.ones(len(ws)) / len(ws); return (np.array(sc) * ws[:, None]).sum(0)
    return f
