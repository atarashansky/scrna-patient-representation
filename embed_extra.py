"""python embed_extra.py <cohort>   Trains parametric MiCS + LMC and parametric UMAP on the cohort's cells (label-free) and saves
the resulting sample blocks to runs/blocks/<cohort>.extra_embed.npz, which bench.py merges into the cohort's block file."""
import sys, time, numpy as np
from spr import embed2 as E2
name = sys.argv[1]; d = np.load(f'runs/prep/{name}.npz'); Z, sidx, lab, ns = d['Z'], d['sidx'], d['types'], len(d['y']); t = time.time(); out = {}
E, c = E2.pmics(Z); print(name, f'pMiCS+LMC: distance correlation at the end {c:.3f}  {time.time() - t:.0f}s', flush=True); out.update(E2.blocks(E, sidx, lab, ns, 'pmics'))
t = time.time(); E = E2.pumap(Z); print(name, f'parametric UMAP {time.time() - t:.0f}s', flush=True); out.update(E2.blocks(E, sidx, lab, ns, 'pumap'))
assert all(np.isfinite(v).all() for v in out.values()); np.savez(f'runs/blocks/{name}.extra_embed.npz', **out); print('saved', name, len(out), 'blocks', flush=True)
