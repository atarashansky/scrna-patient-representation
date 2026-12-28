"""python ablate.py <cohort> [repeats]   ours_v2 (fused) with every block family, and with each family left out. Appends to results/ablation.csv."""
import sys, os, time, numpy as np, pandas as pd
from spr.data import load; from spr.core import Prep; from spr.methods import ours_v2, ours_v1; from spr.evaluate import cv_auc
gmt = lambda f: {l.split('\t')[0]: l.rstrip('\n').split('\t')[2:] for l in open(f)}
name = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 10; c = load(name); P = Prep(c); H = gmt('raw/genesets/h.all.symbols.gmt'); rows = []
fam = lambda n: n.rstrip('0123456789').split('_')[0]
B = ours_v2(P, sets=H); fams = sorted({fam(n) for n, _ in B}); cfg = {'v2 all': B, 'v1': ours_v1(P, sets=H)}
for f in fams: cfg[f'v2 no {f}'] = [b for b in B if fam(b[0]) != f]; cfg[f'v2 only {f}'] = [b for b in B if fam(b[0]) == f]
for k, b in cfg.items():
    t = time.time(); a = cv_auc(b, c.y, c.groups, repeats=R, fusion=True); print(f'{name:26s} {k:18s} {a.mean():.3f} +- {a.std():.3f}  blocks {len(b)} {time.time() - t:.0f}s', flush=True)
    rows.append(dict(cohort=name, config=k, auc=a.mean(), sd=a.std(), repeats=R))
f = 'results/ablation.csv'; d = pd.DataFrame(rows)
if os.path.exists(f): o = pd.read_csv(f); d = pd.concat([o[o.cohort != name], d])
d.to_csv(f, index=False)
