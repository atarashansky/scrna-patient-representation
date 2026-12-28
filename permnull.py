"""python permnull.py <cohort> <method> [n]   AUROC under permuted patient labels (same harness), next to the observed value."""
import sys, numpy as np, warnings; warnings.simplefilter('ignore')
from spr.data import load; from spr.core import Prep; from spr.methods import METHODS; from spr.evaluate import cv_auc
c = load(sys.argv[1]); P = Prep(c); g = c.groups; B = METHODS[sys.argv[2]](P); n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
obs = cv_auc(B, c.y, g, repeats=5).mean(); r = np.random.default_rng(0); pl = dict(zip(g, c.y)); ks = sorted(pl); a = []
for i in range(n):
    mp = dict(zip(ks, r.permutation([pl[k] for k in ks]))); a.append(cv_auc(B, np.array([mp[x] for x in g]), g, repeats=2, seed=i).mean())
a = np.array(a); print(f'{sys.argv[1]} {sys.argv[2]}: observed {obs:.3f}; permuted mean {a.mean():.3f} sd {a.std():.3f} 5%..95% {np.quantile(a, .05):.2f}..{np.quantile(a, .95):.2f}; share of permutations <= observed {np.mean(a <= obs):.2f}')
