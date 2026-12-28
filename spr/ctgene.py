"""Cell type x gene combinations, a serious attempt. Rules written on 2026-12-27 BEFORE any run; run once; not tuned afterwards.

Tables (label-free, built once per cohort by ctgene_extra.py into runs/ctgene/<cohort>.npz; they never see the outcome):
  ctg      samples x cell types x 2,000 variable genes: mean log-normalised expression of the sample's cells of that type. The cell
           types are the ones every other method uses (runs/prep/<cohort>.npz `types`: authors' annotation, else k-means 12 on the
           30 PCs). The variable genes follow the rule of spr/core.py Prep (dispersion within 20 mean-expression bins, all cells).
  ctpath   samples x cell types x Hallmark sets: mean of the per-cell Hallmark scores of runs/prep/<cohort>_path.npy (the scores
           the mil_*@path models use; raw/genesets/h.all.symbols.gmt, sets with at least 8 measured genes). No other gene set.
  fs32, fs64  samples x states x 200 genes: states are MiniBatchKMeans (k = 32 and k = 64, seed 0, n_init 3, the settings of
           Prep.kmeans) on the 30 PCs of ALL cells of the cohort; genes are the 200 variable genes with the highest standardised
           dispersion. The clustering, like the PCA and the `states.all` block of the repo, is label-free and fitted on all cells
           (training and test patients together): the same transductive convention, no outcome involved.
  Missing, not zero: an entry (sample, group) with fewer than 10 cells is NaN. A group (type or state) is kept in the table when
  at least 25% of the cohort's samples have 10 or more cells in it (a label-free filter; if none qualifies, the largest group).
  The unit is the sample, as everywhere in this repo; all samples of a patient share a fold.

Everything below happens inside the training rows of each fold of the shared splits (spr/protocol.py).

1. ctgene_de        Differential-expression selection on ctg, then L2 logistic regression.
   * Statistic per feature (cell type x gene), on the training samples that have the feature: Welch t with a SAM-style moderation,
     t = (mean1 - mean0) / (sqrt(var1/n1 + var0/n0) + s0), s0 = median of the unmoderated standard errors over the eligible features.
   * Eligible: observed (not missing) in at least max(3, half of the class's training samples, rounded up) samples of EACH class.
   * The top K features by |t| are kept. Missing entries are imputed with the feature's mean over the training samples that have
     it; features are standardised on the training rows and divided by sqrt(K) (the scaling of evaluate._fit_blocks).
   * K in (10, 30, 100) and C in (0.01, 0.1, 1, 10) are chosen jointly by the repo's inner CV (the splitter, seed, C grid,
     intercept convention and tie rule of evaluate._inner: 3-fold StratifiedGroupKFold over the training patients), with the
     selection, imputation and scaling REDONE inside every inner fold. A plain call of evaluate._inner on features already
     selected with the whole training fold would score C on leaked features, hence the joint loop. When the training fold is too
     small to split (the condition of evaluate._inner): K = 30, C = 1. Score = decision function without the intercept.
2. ctpath           ctpath, all types concatenated in one block, missing imputed with the training mean, then the standard
                    classifier (protocol.fp_blocks).
   ctpath+f         one block per cell type, same imputation, the repo's late fusion (fp_blocks(fusion=True)).
3. finestate_gene_de  rule 1 applied to fs32 and fs64 together (every state x gene of both resolutions is a candidate feature).
   finestate_gene+f   one block per state (both resolutions), imputed as in 2, the repo's late fusion.
4. ctgene_pair      Top-scoring-pairs style. Inside each cell type the 50 eligible genes with the largest |t| of rule 1 are taken;
                    every pair (a, b) of them gives the feature x_a - x_b (same cell type, so both are missing together); the pair
                    features are ranked by the same moderated t and the rest is rule 1 (K, C by the joint inner CV, both
                    selection stages redone inside every inner fold).
Repeats: 20 for ctgene_de, ctpath, ctpath+f, finestate_gene_de; 10 for finestate_gene+f and ctgene_pair.
Sanity check: ctgene_perm.py scores every family on shuffled patient labels (fresh splits, nothing saved); expected AUROC 0.5."""
import os, warnings, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from . import protocol as PR
R = PR.R; MIN_CELLS = 10; KS = (10, 30, 100); CS = (0.01, 0.1, 1, 10)
METHODS = ('ctgene_de', 'ctpath', 'ctpath+f', 'finestate_gene_de', 'finestate_gene+f', 'ctgene_pair'); REPEATS = dict(zip(METHODS, (20, 20, 20, 20, 10, 10)))
CHOSEN = {}                                                      # (K, C) -> number of outer folds, for the log

def _t(V, yl):
    """Moderated Welch t of every column of V (training rows x features, NaN = missing) between yl == 1 and yl == 0; 0 where not eligible."""
    M = ~np.isnan(V); c = np.where(M, V, 0).sum(0) / np.maximum(M.sum(0), 1); V0 = np.where(M, V - c, 0).astype(np.float32); st = []
    for cl in (1, 0):
        r = yl == cl; n = M[r].sum(0).astype(np.float32); m = V0[r].sum(0) / np.maximum(n, 1); v = np.maximum((V0[r] ** 2).sum(0) - n * m * m, 0) / np.maximum(n - 1, 1); st.append((n, m, v, max(3, int(np.ceil(0.5 * r.sum())))))
    (n1, m1, v1, k1), (n0, m0, v0, k0) = st; se = np.sqrt(v1 / np.maximum(n1, 1) + v0 / np.maximum(n0, 1)); ok = (n1 >= k1) & (n0 >= k0) & (se > 1e-8)
    if not ok.any(): return np.zeros(V.shape[1], np.float32)
    return np.where(ok, (m1 - m0) / (se + np.median(se[ok])), 0).astype(np.float32)
def _top(t, k):
    o = np.argsort(-np.abs(t), kind='stable')[:k]; return o[t[o] != 0]

class Plain:
    """Candidate features = the columns of X (samples x features, NaN = missing)."""
    def __init__(s, X): s.X = np.ascontiguousarray(X, np.float32)
    def top(s, rows, yl, kmax=max(KS)): return _top(_t(s.X[rows], yl), kmax)
    def vals(s, spec, rows): return s.X[np.ix_(rows, spec)]
class Pairs:
    """Candidate features = differences of two of the 50 top genes inside one cell type (X3: samples x types x genes)."""
    def __init__(s, X3, per=50): s.K, s.G = X3.shape[1:]; s.X = np.ascontiguousarray(X3.reshape(len(X3), -1), np.float32); s.per = per
    def top(s, rows, yl, kmax=max(KS)):
        V = s.X[rows]; t = _t(V, yl).reshape(s.K, s.G); A, B = [], []
        for j in range(s.K):
            o = _top(t[j], s.per); i, k = np.triu_indices(len(o), 1); A.append(j * s.G + o[i]); B.append(j * s.G + o[k])
        A, B = np.concatenate(A), np.concatenate(B)
        if not len(A): return np.zeros((2, 0), int)
        o = _top(_t(V[:, A] - V[:, B], yl), kmax); return np.array([A[o], B[o]])
    def vals(s, spec, rows): return s.X[np.ix_(rows, spec[0])] - s.X[np.ix_(rows, spec[1])]

def _design(sel, spec, a, b):
    """Selected features on rows a (fit) and b (apply): training-mean imputation, standardisation on a, / sqrt(number of features)."""
    if spec.shape[-1] == 0: return None, None
    Va, Vb = sel.vals(spec, a), sel.vals(spec, b); m = np.nanmean(Va, 0); Va = np.where(np.isnan(Va), m, Va); Vb = np.where(np.isnan(Vb), m, Vb); sd = Va.std(0); ok = sd > 1e-8
    if not ok.any(): return None, None
    return (Va[:, ok] - m[ok]) / sd[ok] / np.sqrt(ok.sum()), (Vb[:, ok] - m[ok]) / sd[ok] / np.sqrt(ok.sum())

def fp_de(sel, y, groups, Ks=KS, Cs=CS):
    """Rule 1 (and 3, 4 through `sel`): in-fold selection by moderated t, K and C by the joint inner CV, L2 logistic regression."""
    y = np.asarray(y).astype(int); groups = np.asarray(groups)
    def f(tr, te, r, k):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); ytr = y[tr]; K, C = 30, 1.0
            if len(np.unique(groups[tr])) >= 6 and min(np.bincount(ytr, minlength=2)) >= 3:
                cv = list(StratifiedGroupKFold(3, shuffle=True, random_state=r).split(tr, ytr, groups[tr]))
                if all(len(np.unique(ytr[a])) == 2 for a, _ in cv):
                    P = np.zeros((len(Ks), len(Cs), len(tr)))
                    for a, b in cv:
                        spec = sel.top(tr[a], ytr[a])
                        for i, K_ in enumerate(Ks):
                            Za, Zb = _design(sel, spec[..., :K_], tr[a], tr[b])
                            if Za is None: continue
                            for j, C_ in enumerate(Cs): m = LogisticRegression(C=C_, max_iter=2000).fit(Za, ytr[a]); P[i, j, b] = m.decision_function(Zb) - m.intercept_[0]
                    best = -1
                    for i, K_ in enumerate(Ks):
                        for j, C_ in enumerate(Cs):
                            s = roc_auc_score(ytr, P[i, j])
                            if s > best + 1e-9: best, K, C = s, K_, C_
            CHOSEN[(K, C)] = CHOSEN.get((K, C), 0) + 1; spec = sel.top(tr, ytr); Ztr, Zte = _design(sel, spec[..., :K], tr, te)
            if Ztr is None: return np.zeros(len(te))
            m = LogisticRegression(C=C, max_iter=2000).fit(Ztr, ytr); return m.decision_function(Zte) - m.intercept_[0]
    return f

def fp_impute(blocks, y, groups, fusion=False):
    """Rule 2: blocks with missing entries -> training-mean imputation inside the fold, then the standard classifier or the late fusion."""
    def f(tr, te, r, k):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); B = []
            for n, X in blocks: m = np.nan_to_num(np.nanmean(X[tr], 0)); B.append((n, np.where(np.isnan(X), m, X)))
        return PR.fp_blocks(B, y, groups, fusion=fusion)(tr, te, r, k)
    return f

def load(name): return np.load(f'{R}/runs/ctgene/{name}.npz')
def make(d, m, y, g):
    """fit_predict of method m from the tables d (anything indexable by table name)."""
    ns = len(y); flat = lambda k: d[k].reshape(ns, -1); per = lambda k: [(f'{k}_{j}', d[k][:, j]) for j in range(d[k].shape[1])]
    if m == 'ctgene_de': return fp_de(Plain(flat('ctg')), y, g)
    if m == 'ctpath': return fp_impute([('ctpath', flat('ctpath'))], y, g)
    if m == 'ctpath+f': return fp_impute(per('ctpath'), y, g, fusion=True)
    if m == 'finestate_gene_de': return fp_de(Plain(np.hstack([flat('fs32'), flat('fs64')])), y, g)
    if m == 'finestate_gene+f': return fp_impute(per('fs32') + per('fs64'), y, g, fusion=True)
    if m == 'ctgene_pair': return fp_de(Pairs(d['ctg']), y, g)
    raise KeyError(m)
def run(name, m, y, g, repeats=None):
    """Called by bench.py: scores method m on the shared splits and records it like every other method."""
    d = load(name); assert len(d['y']) == len(y) and (d['y'] == y).all(), 'tables do not match the block file'
    if m.startswith('ctpath') and 'ctpath' not in d.files: raise FileNotFoundError(f'{name}: no per-cell pathway scores')
    CHOSEN.clear(); a = PR.evaluate(name, m, make(d, m, y, g), y, g, repeats or REPEATS[m])
    if CHOSEN: print('   chosen (K, C) -> outer folds:', dict(sorted(CHOSEN.items())), flush=True)
    return a
