"""python run_light.py <cohort> <method ...>   Bag-of-cells baselines (mil_*, sc_*, gloscope) from the cache written by
prep_cache.py. Low memory, so several can run side by side. Appends to results/auc.csv under a file lock."""
import sys, os, time, fcntl, types, numpy as np, pandas as pd
name = sys.argv[1]; want = sys.argv[2:]; D = np.load(f'runs/prep/{name}.npz', allow_pickle=False); Z, sidx, lab, y, groups = D['Z'], D['sidx'], D['types'], D['y'], np.unique(D['groups'], return_inverse=True)[1]
have = pd.read_csv('results/auc.csv'); have = set(have[have.cohort == name].method)
for m in want:
    if m in have: print(f'{m:22s} already done', flush=True); continue
    t = time.time()
    if m == 'gloscope':
        from spr.methods import gloscope; from spr.evaluate import cv_auc
        a = cv_auc(gloscope(types.SimpleNamespace(Z=Z, ns=len(y), c=types.SimpleNamespace(sidx=sidx))), y, groups, repeats=20)
    elif m.startswith('sc_'):
        from spr.mil3 import cv_auc_mil3; a = cv_auc_mil3(Z, sidx, lab, y, groups, m)
    else:
        from spr.mil import cv_auc_mil, KINDS; from spr.mil2 import cv_auc_mil2
        a = (cv_auc_mil if m in KINDS else cv_auc_mil2)(Z, sidx, y, groups, m)
    print(f'{m:22s} AUROC {a.mean():.3f} +- {a.std():.3f}   repeats {len(a)}  {time.time() - t:.0f}s', flush=True)
    with open('results/.auc.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX); o = pd.read_csv('results/auc.csv'); o = o[~((o.cohort == name) & (o.method == m))]
        pd.concat([o, pd.DataFrame([dict(cohort=name, method=m, repeat=i, auc=x) for i, x in enumerate(a)])]).to_csv('results/auc.csv', index=False)
