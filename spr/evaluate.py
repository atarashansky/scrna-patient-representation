"""Evaluation: repeated stratified K-fold over PATIENTS (all samples of a patient share a fold). Every method gets the same
folds and the same classifier: blocks are standardised on the training fold and scaled so each block has unit total variance
(so a wide block cannot drown a narrow one), then L2 logistic regression with C chosen by inner patient-level CV."""
import numpy as np, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

def _span(Xtr, *others):
    """Rotate onto the row space of the training matrix. L2-penalised linear models give identical predictions there."""
    if Xtr.shape[1] <= Xtr.shape[0]: return (Xtr,) + others
    U, S, Vt = np.linalg.svd(Xtr, full_matrices=False); k = S > S[0] * 1e-7; V = Vt[k].T
    return (U[:, k] * S[k],) + tuple(o @ V for o in others)

def _fit_blocks(blocks, tr):
    out = []
    for _, X in blocks:
        m = X[tr].mean(0); s = X[tr].std(0); ok = s > 1e-8
        if not ok.any(): continue
        Z = (X[:, ok] - m[ok]) / s[ok]; out.append(Z / np.sqrt(ok.sum()))
    return np.hstack(out) if out else np.zeros((len(blocks[0][1]), 1))   # a representation with no varying feature predicts nothing

def _clf(X, y, g, Cs=(0.01, 0.1, 1, 10), seed=0):
    best, bc = -1, 1.0
    if len(np.unique(g)) >= 6 and min(np.bincount(y)) >= 3:
        cv = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
        for C in Cs:
            p = np.zeros(len(y)); ok = True
            for a, b in cv.split(X, y, g):
                if len(np.unique(y[a])) < 2: ok = False; break
                p[b] = LogisticRegression(C=C, max_iter=2000).fit(X[a], y[a]).decision_function(X[b])
            if ok:
                s = roc_auc_score(y, p)
                if s > best + 1e-9: best, bc = s, C
    return LogisticRegression(C=bc, max_iter=2000).fit(X, y)

def _inner(X, y, g, Cs, seed):
    """Best C and its inner patient-level CV AUROC (0.5 when the training fold is too small to split)."""
    best, bc = 0.5, 1.0
    if len(np.unique(g)) >= 6 and min(np.bincount(y)) >= 3:
        cv = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X, y, g))
        if all(len(np.unique(y[a])) == 2 for a, _ in cv):
            best = -1
            for C in Cs:
                p = np.zeros(len(y))
                for a, b in cv: f = LogisticRegression(C=C, max_iter=2000).fit(X[a], y[a]); p[b] = f.decision_function(X[b]) - f.intercept_[0]   # the intercept encodes the fold's class balance; pooled across folds it biases the AUROC downwards
                s = roc_auc_score(y, p)
                if s > best + 1e-9: best, bc = s, C
    return bc, best

def _inner_oof(X, y, g, Cs, seed):
    """Best C, its inner patient-level CV AUROC, and the out-of-fold scores at that C (None when the fold is too small to split)."""
    best, bc, bp = 0.5, 1.0, None
    if len(np.unique(g)) >= 6 and min(np.bincount(y)) >= 3:
        cv = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X, y, g))
        if all(len(np.unique(y[a])) == 2 for a, _ in cv):
            best = -1
            for C in Cs:
                p = np.zeros(len(y))
                for a, b in cv: f = LogisticRegression(C=C, max_iter=2000).fit(X[a], y[a]); p[b] = (f.decision_function(X[b]) - f.intercept_[0]) / (f.decision_function(X[a]).std() + 1e-9)
                s = roc_auc_score(y, p)
                if s > best + 1e-9: best, bc, bp = s, C, p
    return bc, best, bp

def _fusion(blocks, tr, te, y, g, seed, Cs=(0.01, 0.1, 1, 10), how='pow2'):
    """Late fusion: one classifier per block. how = 'powN': blocks weighted by (inner AUROC - 0.5)^N; 'nnls': non-negative
    least squares of the outcome on the blocks' out-of-fold scores (training patients only), so redundant blocks share weight."""
    sc, ws, oof = [], [], []
    for _, X in blocks:
        m = X[tr].mean(0); s = X[tr].std(0); ok = s > 1e-8
        if not ok.any(): continue
        Z = (X[:, ok] - m[ok]) / s[ok] / np.sqrt(ok.sum()); Ztr, Zte = _span(Z[tr], Z[te]); C, a, p = _inner_oof(Ztr, y[tr], g[tr], Cs, seed)
        f = LogisticRegression(C=C, max_iter=2000).fit(Ztr, y[tr]); dtr = f.decision_function(Ztr); sc.append((f.decision_function(Zte) - f.intercept_[0]) / (dtr.std() + 1e-9)); ws.append(max(a - 0.5, 0.0)); oof.append(p)
    if not sc: return np.zeros(len(te))
    ws = np.array(ws)
    if how == 'nnls' and all(p is not None for p in oof):
        from scipy.optimize import nnls
        A = np.array(oof).T; A = A - A.mean(0); w, _ = nnls(np.vstack([A, 0.3 * np.sqrt(len(A)) * np.eye(A.shape[1])]), np.r_[y[tr] - y[tr].mean(), np.zeros(A.shape[1])]); ws = w
    else: ws = ws ** (int(how[3:]) if how.startswith('pow') else 2)
    ws = ws / ws.sum() if ws.sum() > 0 else np.ones(len(ws)) / len(ws); return (np.array(sc) * ws[:, None]).sum(0)

def cv_auc(blocks, y, groups, repeats=20, folds=5, seed=0, fusion=False, how='pow2'):
    """Returns the AUROC of pooled out-of-fold scores for each repeat (array of length `repeats`)."""
    y = np.asarray(y); groups = np.asarray(groups); out = []
    folds = min(folds, np.bincount(np.unique(np.c_[groups, y], axis=0)[:, 1]).min())
    for r in range(repeats):
        p = np.zeros(len(y)); cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed + r)
        for tr, te in cv.split(np.zeros(len(y)), y, groups):
            if fusion and len(blocks) > 1:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore'); p[te] = _fusion(blocks, tr, te, y, groups, seed + r, how=how)
                continue
            X = _fit_blocks(blocks, tr); Xtr, Xte = _span(X[tr], X[te])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); C, _ = _inner(Xtr, y[tr], groups[tr], (0.01, 0.1, 1, 10), seed + r); f = LogisticRegression(C=C, max_iter=2000).fit(Xtr, y[tr]); p[te] = f.decision_function(Xte) - f.intercept_[0]   # no intercept: see _inner
        out.append(roc_auc_score(y, p))
    return np.array(out)

def cv_scores(blocks, y, groups, repeats=20, folds=5, seed=0, how='pow2'):
    """Out-of-fold fused score per sample, averaged over repeats (each repeat standardised first). For reports, not for ranking."""
    y = np.asarray(y); groups = np.asarray(groups); out = np.zeros(len(y))
    for r in range(repeats):
        p = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(folds, shuffle=True, random_state=seed + r).split(np.zeros(len(y)), y, groups):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); p[te] = _fusion(blocks, tr, te, y, groups, seed + r, how=how)
        out += (p - p.mean()) / (p.std() + 1e-9)
    return out / repeats

def cv_auc_select(X, y, groups, k=1, repeats=20, folds=5, seed=0):
    """Single-feature baselines chosen honestly: inside each training fold the k columns with the largest |AUROC - 0.5| are picked,
    standardised on the training fold, sign-aligned and averaged; the held-out samples get that score. AUROC of pooled scores per repeat."""
    from scipy.stats import rankdata
    y = np.asarray(y); groups = np.asarray(groups); out = []; folds = min(folds, np.bincount(np.unique(np.c_[groups, y], axis=0)[:, 1]).min())
    for r in range(repeats):
        p = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(folds, shuffle=True, random_state=seed + r).split(np.zeros(len(y)), y, groups):
            A = X[tr]; n1 = int(y[tr].sum()); n0 = len(tr) - n1; a = (rankdata(A, axis=0)[y[tr] == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0) - 0.5
            a = np.where(A.std(0) > 1e-8, a, 0.0); top = np.argsort(-np.abs(a))[:k]; m = A[:, top].mean(0); sd = A[:, top].std(0) + 1e-9
            p[te] = (((X[te][:, top] - m) / sd) * np.sign(a[top])).mean(1)
        out.append(roc_auc_score(y, p))
    return np.array(out)
