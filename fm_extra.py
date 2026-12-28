"""python fm_extra.py <cohort> <tag>   Sample blocks for a cell-embedding model added after the cohort's block file was built:
reads runs/emb/<cohort>_<tag>.npz and writes runs/blocks/<cohort>.extra_fm_<tag>.npz with the same three representations that
build_blocks.py writes for the original models (<tag>_mean, <tag>_ct, <tag>_ctf), which bench.py merges into the block file."""
import sys, os, numpy as np
from spr.data import load; from spr.core import Prep; from spr import methods as M
name, tag = sys.argv[1], sys.argv[2]; assert os.path.exists(f'runs/emb/{name}_{tag}.npz'); c = load(name); P = Prep(c); out = {}
def put(rep, blocks):
    for n, X in blocks: X = np.asarray(X, np.float32); assert np.isfinite(X).all(), (rep, n); out[f'{rep}.{n}'] = X
put(tag + '_mean', M._fm_mean(tag)(P)); put(tag + '_ct', M._fm_ct(tag)(P)); idx, E = M._fm(P, tag)
Q = type('Q', (), {})(); Q.ns = P.ns; Q.c = type('C', (), {})(); Q.c.sidx = c.sidx[idx]; Q.by_group = lambda lab, Mx, Q=Q: Prep.by_group(Q, lab, Mx)
lab = M._types(P)[idx]; cnt, m = Q.by_group(lab, E); ok = np.flatnonzero(M._populated(cnt, 5))
for j in ok: g = (m[:, j] * cnt[:, j:j + 1]).sum(0) / max(cnt[:, j].sum(), 1); out[f'{tag}_ctf.t{j}'] = np.where(cnt[:, j:j + 1] >= 5, m[:, j], g[None]).astype(np.float32)
tmp = f'runs/blocks/.tmp_{name}_{tag}_{os.getpid()}.npz'; np.savez(tmp, **out); os.replace(tmp, f'runs/blocks/{name}.extra_fm_{tag}.npz'); print('saved', name, tag, len(out), 'blocks', flush=True)
