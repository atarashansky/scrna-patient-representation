"""python samplerep2_extra.py <cohort> [cna scslide scitd]   Label-free published sample representations (spr/samplerep2.py), each
computed once on all cells of the cohort: CNA neighbourhood-abundance components (rep `cna`), scSLIDE landmark-density diffusion
components, unsupervised form (rep `scslide`), scITD-like Tucker donor scores (rep `scitd`). Saves
runs/blocks/<cohort>.extra_samplerep2.npz; then `python3 bench.py <cohort> cna scslide scitd`. Methods and departures:
docs/samplerep_methods.md. Naming a subset recomputes only those and keeps the others already in the file."""
import sys, os, time, numpy as np
from spr.data import load; from spr.core import Prep; from spr import samplerep2 as S2
name = sys.argv[1]; want = sys.argv[2:] or ['cna', 'scslide', 'scitd']; f = f'runs/blocks/{name}.extra_samplerep2.npz'; t = time.time(); c = load(name); P = Prep(c); info = []
out = {k: v for k, v in np.load(f).items() if k.split('.')[0] not in want} if os.path.exists(f) else {}
if 'cna' in want: X, steps = S2.cna(P.Z, c.sidx, P.ns); out['cna.nampc'] = X; info.append(f'cna {X.shape[1]} PCs, {steps} steps, {time.time() - t:.0f}s')
if 'scslide' in want: X, nl = S2.scslide(P.Z, c.sidx, P.ns); out['scslide.dc'] = X; info.append(f'scslide {X.shape[1]} components, {nl} landmarks, {time.time() - t:.0f}s')
if 'scitd' in want: X, nt, ng = S2.scitd(P); out['scitd.donor'] = X; info.append(f'scitd {X.shape[1]} factors, {nt} cell types, {ng} genes, {time.time() - t:.0f}s')
assert all(np.isfinite(v).all() and len(v) == P.ns for v in out.values()); np.savez(f, **out); print('saved', name, '; '.join(info), flush=True)
