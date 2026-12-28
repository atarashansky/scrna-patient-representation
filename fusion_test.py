"""python fusion_test.py <cohort> [repeats]   ours_v2 blocks under different fusion rules."""
import sys, numpy as np
from spr.data import load; from spr.core import Prep; from spr.methods import ours_v2; from spr.evaluate import cv_auc
gmt = lambda f: {l.split('\t')[0]: l.rstrip('\n').split('\t')[2:] for l in open(f)}
name = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 10; c = load(name); P = Prep(c); B = ours_v2(P, sets=gmt('raw/genesets/h.all.symbols.gmt'))
for how in ('pow2', 'pow4', 'pow8', 'nnls'):
    a = cv_auc(B, c.y, c.groups, repeats=R, fusion=True, how=how); print(f'{name:26s} {how:6s} {a.mean():.3f} +- {a.std():.3f}', flush=True)
