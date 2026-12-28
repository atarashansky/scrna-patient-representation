"""python inductive.py <cohort> [repeats=2]   How much do the label-free steps gain from seeing the test patients?
For every fold of the shared splits the variable genes, scaling, principal axes, cell groups and the shrinkage reference are
re-estimated on the training patients' cells only, then applied to the test patients. Methods are recorded with the suffix
~infold and compared with their usual versions on the same folds. Still estimated on all cells (label-free): the authors'
cell-type annotation and the per-gene scale used inside the pathway scores."""
import sys, time, numpy as np
from spr.data import load; from spr.core import Prep; from spr import methods as M, protocol as PR
gmt = lambda f: {l.split('\t')[0]: l.rstrip('\n').split('\t')[2:] for l in open(f)}
name = sys.argv[1]; REP = int(sys.argv[2]) if len(sys.argv) > 2 else 2; c = load(name); y, g = c.y.astype(int), np.asarray(c.groups); F = PR.get_splits(name, y, g)[:REP]; H = gmt('raw/genesets/h.all.symbols.gmt'); t0 = time.time()
W = {'ours_v1+f': (lambda P: M.ours_v1(P, sets=H), True), 'pseudobulk': (M.pseudobulk, False), 'pca_mean': (M.pca_mean, False), 'ct_pca_concat': (M.ct_pca_concat, False), 'composition': (M.composition, False)}
out = {k: np.zeros((REP, len(y)), np.float32) for k in W}
for r in range(REP):
    for k in np.unique(F[r]):
        tr = np.flatnonzero(F[r] != k); te = np.flatnonzero(F[r] == k); P = Prep(c, fit=np.isin(c.sidx, tr)); P.ref = tr
        for nm, (f, fus) in W.items(): out[nm][r, te] = PR.fp_blocks(f(P), y, g, fusion=fus)(tr, te, r, int(k))
        print(f'repeat {r} fold {k} {time.time() - t0:.0f}s', flush=True); del P
for nm in W: PR.record(name, nm + '~infold', out[nm], y, t0)
