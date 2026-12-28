"""python prep_cache.py <cohort>   Saves what the bag-of-cells baselines need (principal components, sample index, cell types,
labels, patient ids) to runs/prep/<cohort>.npz, so that those methods run without loading the count matrix."""
import sys, os, numpy as np
from spr.data import load; from spr.core import Prep; from spr.methods import _types
c = load(sys.argv[1]); P = Prep(c); os.makedirs('runs/prep', exist_ok=True)
np.savez(f'runs/prep/{c.name}.npz', Z=np.asarray(P.Z, np.float32), sidx=c.sidx, types=np.asarray(_types(P)), y=np.asarray(c.y), groups=np.asarray(c.groups).astype(str)); print('cached', c.name, P.Z.shape)
