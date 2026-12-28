"""python ctgene_perm.py <cohort> [shuffles] [method ...]   Shuffled-label sanity check of the methods of spr/ctgene.py. The outcome
is permuted over PATIENTS (every sample of a patient keeps one label), fresh stratified patient-level 5-fold splits are drawn for
each shuffle, and the whole method (selection, K, C, weights) runs on the shuffled labels. Nothing is saved. Expected AUROC: 0.5."""
import sys, numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from spr import ctgene as CG
name = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 20; want = sys.argv[3:] or CG.METHODS
d = CG.load(name); b = np.load(f'runs/blocks/{name}.npz'); y, g = b['y'].astype(int), b['groups']; ug, first, inv = np.unique(g, return_index=True, return_inverse=True); yp = y[first]; assert (yp[inv] == y).all(), 'label varies within a patient'
for m in want:
    if m.startswith('ctpath') and 'ctpath' not in d.files: continue
    a = []
    for s in range(n):
        ys = np.random.default_rng(1000 + s).permutation(yp)[inv]; fp = CG.make(d, m, ys, g); p = np.zeros(len(y)); k = min(5, np.bincount(yp).min())
        for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=s).split(p, ys, g): p[te] = fp(tr, te, s, 0)
        a.append(roc_auc_score(ys, p))
    print(f'PERM {name} {m:20s} shuffles {n}  AUROC mean {np.mean(a):.3f}  sd {np.std(a):.3f}  se {np.std(a) / np.sqrt(n):.3f}', flush=True)
