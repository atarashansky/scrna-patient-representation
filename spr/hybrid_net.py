"""ours_v4 = the ours_v3 vote (spr.protocol.fp_hybrid, unchanged) plus two bag-network members.
Everything below was fixed on 2026-12-27 before the first run and is not to be changed after results are seen.

Members and weights of ours_v3, exactly as fp_hybrid computes them: one regularised classifier per block of ours_v1 (dense) and, for
each of the three tables genes.all, ct_pseudobulk.ct_pb and states.all, the 10 features most associated with the outcome on the
training patients (sparse). Weight of a member = max(inner AUROC - 0.5, 0)^2, the inner AUROC coming from a 3-fold split of the
training patients (StratifiedGroupKFold(3, shuffle=True, random_state=repeat)); equal weights if all are zero.

Added members: mil_max and mil_abmil (spr.mil) at their untuned default recipe, on the 30-PC bags of runs/prep/<cohort>.npz, cells
standardised on the cells of the outer training patients; training and scoring code are spr.mil_select._fit / _score (the loops of
cv_auc_mil, refit seed 1000 * repeat + fold as in the plain rows, inner fits seed + 7 * q + 1). For each network:
 * inner out-of-fold scores on the SAME 3-fold inner split as the sparse members (raw logits of the three inner models, pooled) give
   its inner AUROC and so its weight, by the same rule;
 * it is refitted on all training patients and scores the test fold; the test scores are centred by the mean and divided by the SD
   of its inner out-of-fold scores on the training patients (not by its in-sample training scores, which are over-confident for a
   network). The centring is a label-free addition of the implementation: a logit, unlike the other members' scores, has an
   offset that differs between folds.
 * if the inner split is not feasible (fp_hybrid's `inner is None`), a network gets a = 0.5 like a sparse member (weight zero unless
   every weight is zero) and its test scores are centred and scaled by its scores of the training patients (no out-of-fold scores exist).
Score = weighted sum over all members, weights normalised over all members. 10 repeats (the first 10 saved splits).
With nets=() the function returns fp_hybrid's scores (checked numerically). The labels of the test fold are never used.
Sanity check, records nothing: python -m spr.hybrid_net <cohort> [--permute SEED] [--repeats N]"""
import warnings, numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from . import evaluate as E
NETS = ('mil_max', 'mil_abmil')
def fp_hybrid_net(blocks, sparse, Z, sidx, y, groups, k_feat=10, nets=NETS):
    """fit_predict for protocol.evaluate. f.log collects, per fold, (member families, normalised weights)."""
    y = np.asarray(y).astype(int); groups = np.asarray(groups); Z = np.asarray(Z, np.float32); cells = [np.flatnonzero(sidx == i) for i in range(len(y))]
    def sel(X, a, b):                                         # as in fp_hybrid
        A = X[a]; n1 = int(y[a].sum()); n0 = len(a) - n1; u = (rankdata(A, axis=0)[y[a] == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0) - 0.5
        u = np.where(A.std(0) > 1e-8, u, 0.0); top = np.argsort(-np.abs(u))[:k_feat]; m = A[:, top].mean(0); sd = A[:, top].std(0) + 1e-9; f = lambda R: (((X[R][:, top] - m) / sd) * np.sign(u[top])).mean(1); return f(b) / (f(a).std() + 1e-9)
    def f(tr, te, r, k):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); sc, ws, fam = [], [], []; inner = None
            if len(np.unique(groups[tr])) >= 6 and min(np.bincount(y[tr])) >= 3:
                inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=r).split(tr, y[tr], groups[tr]))
                if not all(len(np.unique(y[tr][a])) == 2 for a, _ in inner): inner = None
            for _, X in blocks:
                m = X[tr].mean(0); s = X[tr].std(0); ok = s > 1e-8
                if not ok.any(): continue
                Zb = (X[:, ok] - m[ok]) / s[ok] / np.sqrt(ok.sum()); Ztr, Zte = E._span(Zb[tr], Zb[te]); C, a, _ = E._inner_oof(Ztr, y[tr], groups[tr], (0.01, 0.1, 1, 10), r)
                mdl = LogisticRegression(C=C, max_iter=2000).fit(Ztr, y[tr]); sc.append((mdl.decision_function(Zte) - mdl.intercept_[0]) / (mdl.decision_function(Ztr).std() + 1e-9)); ws.append(max(a - 0.5, 0.0) ** 2); fam.append('dense')
            for X in sparse:
                a = 0.5
                if inner is not None:
                    p = np.zeros(len(tr))
                    for ia, ib in inner: p[ib] = sel(X, tr[ia], tr[ib])
                    a = roc_auc_score(y[tr], p)
                sc.append(sel(X, tr, te)); ws.append(max(a - 0.5, 0.0) ** 2); fam.append('sparse')
            if nets:
                from . import mil_select as S
                c = np.concatenate([cells[i] for i in tr]); Zs = (Z - Z[c].mean(0)) / (Z[c].std(0) + 1e-6); seed = 1000 * r + int(k)
                for kind in nets:
                    a = 0.5; mdl, g = S._fit(Zs, cells, y, tr, kind, seed); s = S._score(mdl, kind, Zs, cells, te, g)
                    if inner is not None:
                        p = np.zeros(len(tr))
                        for q, (ia, ib) in enumerate(inner): mi, gi = S._fit(Zs, cells, y, tr[ia], kind, seed + 7 * q + 1); p[ib] = S._score(mi, kind, Zs, cells, tr[ib], gi)
                        a = roc_auc_score(y[tr], p)
                    else: p = S._score(mdl, kind, Zs, cells, tr, g)
                    assert np.isfinite(s).all() and np.isfinite(p).all(); sc.append((s - p.mean()) / (p.std() + 1e-9)); ws.append(max(a - 0.5, 0.0) ** 2); fam.append(kind)
            ws = np.array(ws); ws = ws / ws.sum() if ws.sum() > 0 else np.ones(len(ws)) / len(ws); f.log.append((fam, ws)); return (np.array(sc) * ws[:, None]).sum(0)
    f.log = []; return f
def shares(log):
    """Mean over folds of the weight share of each member family."""
    fams = ('dense', 'sparse') + NETS; return {a: float(np.mean([w[[x == a for x in fam]].sum() for fam, w in log])) for a in fams}
def show(log): print('   weight share: ' + '  '.join(f'{a} {v:.3f}' for a, v in shares(log).items()) + f'   ({len(log)} folds)', flush=True)
if __name__ == '__main__':
    import sys, glob, bench; from . import protocol as PR
    a = sys.argv[1:]; name = a[0]; rp = int(a[a.index('--repeats') + 1]) if '--repeats' in a else 10; pm = int(a[a.index('--permute') + 1]) if '--permute' in a else None
    D = bench.Blocks([f'{PR.R}/runs/blocks/{name}.npz'] + sorted(glob.glob(f'{PR.R}/runs/blocks/{name}.extra_*.npz'))); y = D['y'].astype(int); g = D['groups']; F = PR.get_splits(name, y, g)[:rp]; d = np.load(f'{PR.R}/runs/prep/{name}.npz'); assert (d['y'] == y).all()
    if pm is not None:                                        # labels permuted across patients (across samples if a patient has both labels)
        rg = np.random.default_rng(pm); ug, first, inv = np.unique(g, return_index=True, return_inverse=True); y = rg.permutation(y[first])[inv] if (y[first][inv] == y).all() else rg.permutation(y)
    R = bench.reps(D); sp = [D['genes.all'], D['ct_pseudobulk.ct_pb'], D['states.all']]; out = {}
    for tag, fp in (('ours_v4', fp_hybrid_net(R['ours_v1'], sp, d['Z'], d['sidx'], y, g)), ('ours_v3 rule, this module', fp_hybrid_net(R['ours_v1'], sp, d['Z'], d['sidx'], y, g, nets=())), ('ours_v3 (fp_hybrid)', PR.fp_hybrid(R['ours_v1'], sp, y, g))):
        P = np.zeros((len(F), len(y)))
        for r in range(len(F)):
            for k in np.unique(F[r]): te = np.flatnonzero(F[r] == k); tr = np.flatnonzero(F[r] != k); P[r, te] = fp(tr, te, r, int(k))
        v = np.array([roc_auc_score(y, p) for p in P]); out[tag] = P; print(f'{name} permute {pm}  {tag:26s} AUROC {v.mean():.3f} +- {v.std():.3f}  repeats {len(F)}', flush=True)
        if tag == 'ours_v4': show(fp.log)
    print('   max |nets=() - fp_hybrid| =', float(np.abs(out['ours_v3 rule, this module'] - out['ours_v3 (fp_hybrid)']).max()))
