"""python run.py <cohort> [method ...]   Runs methods on one cohort; appends repeat-level AUROCs to results/auc.csv.
Variants: name+f = late fusion of the blocks; ours_v1 uses the Hallmark sets in raw/genesets when present."""
import sys, os, time, numpy as np, pandas as pd
from spr.data import load
from spr.core import Prep
from spr.methods import METHODS, ours_v1, ours_v2
from spr.evaluate import cv_auc, cv_auc_select
from spr.methods import gene_table, state_table
def gmt(f): return {l.split('\t')[0]: l.rstrip('\n').split('\t')[2:] for l in open(f)} if os.path.exists(f) else None
name = sys.argv[1]; want = sys.argv[2:] or [m for m in METHODS if not m.startswith(('geneformer', 'scgpt', 'uce', 'scvi', 'gene_', 'gloscope'))] + ['ours_v1+f', 'ours_v2+f', 'ct_pseudobulk_comp+f']
c = load(name); t = time.time(); P = Prep(c); print(name, c.X.shape, 'samples', len(c.samples), 'patients', len(set(c.groups)), 'pos', int(c.y.sum()), f'prep {time.time() - t:.0f}s', flush=True)
H = gmt('raw/genesets/h.all.symbols.gmt'); rows = []
for m in want:
    base, fus = (m[:-2], True) if m.endswith('+f') else (m, False); t = time.time()
    if base in ('best_gene', 'best10_genes', 'best_state'):
        X = state_table(P) if base == 'best_state' else gene_table(P)[0]; a = cv_auc_select(X, c.y, c.groups, k=10 if base == 'best10_genes' else 1, repeats=20)
        print(f'{m:22s} AUROC {a.mean():.3f} +- {a.std():.3f}   candidates {X.shape[1]}  {time.time() - t:.0f}s', flush=True); rows += [dict(cohort=name, method=m, repeat=i, auc=x) for i, x in enumerate(a)]; continue
    if base.startswith('sc_'):
        from spr.mil3 import cv_auc_mil3; from spr.methods import _types
        a = cv_auc_mil3(P.Z, c.sidx, _types(P), c.y, c.groups, base); print(f'{m:22s} AUROC {a.mean():.3f} +- {a.std():.3f}   repeats {len(a)}  {time.time() - t:.0f}s', flush=True); rows += [dict(cohort=name, method=m, repeat=i, auc=x) for i, x in enumerate(a)]; continue
    if base.startswith('mil_'):
        from spr.mil import cv_auc_mil; from spr.mil2 import cv_auc_mil2, KINDS as K2
        a = (cv_auc_mil2 if base in K2 else cv_auc_mil)(P.Z, c.sidx, c.y, c.groups, base); print(f'{m:22s} AUROC {a.mean():.3f} +- {a.std():.3f}   repeats {len(a)}  {time.time() - t:.0f}s', flush=True); rows += [dict(cohort=name, method=m, repeat=i, auc=x) for i, x in enumerate(a)]; continue
    B = ours_v1(P, sets=H) + METHODS['pseudobulk'](P) if base == 'ours_v1g' else ours_v1(P, sets=H) if base == 'ours_v1' else ours_v2(P, sets=H) if base == 'ours_v2' else METHODS[base](P)
    a = cv_auc(B, c.y, c.groups, repeats=20, fusion=fus)
    print(f'{m:22s} AUROC {a.mean():.3f} +- {a.std():.3f}   dims {sum(b.shape[1] for _, b in B)}  {time.time() - t:.0f}s', flush=True)
    rows += [dict(cohort=name, method=m, repeat=i, auc=x) for i, x in enumerate(a)]
import fcntl
f = 'results/auc.csv'; d = pd.DataFrame(rows)
with open('results/.auc.lock', 'w') as lk:   # run_light.py writes the same file from parallel lanes
    fcntl.flock(lk, fcntl.LOCK_EX)
    if os.path.exists(f): o = pd.read_csv(f); d = pd.concat([o[~((o.cohort == name) & o.method.isin(want))], d])
    d.to_csv(f, index=False)
