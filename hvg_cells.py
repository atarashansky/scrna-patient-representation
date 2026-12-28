"""python hvg_cells.py <cohort> [cap]   Per-cell gene-space input for the bag-of-cells models: log-normalised expression of the
2,000 variable genes, for the same cells the foundation models embed (at most `cap` = 500 per sample, same random draw).
Saves runs/emb/<cohort>_hvg.npz (idx, E), so `mil_*@hvg` in bench.py runs a model on raw gene space."""
import sys, os, numpy as np
from spr.data import load; from spr.core import Prep
name = sys.argv[1]; CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 500; c = load(name); P = Prep(c)
r = np.random.default_rng(0); idx = np.sort(np.concatenate([ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False) for ix in (np.flatnonzero(c.sidx == s) for s in range(len(c.samples)))]))
E = np.asarray(P.L[:, P.hvg].tocsr()[idx].todense(), np.float16); assert np.isfinite(E).all()
os.makedirs('runs/emb', exist_ok=True); np.savez(f'runs/emb/{name}_hvg.npz', idx=idx, E=E); print('saved', name, E.shape, flush=True)
