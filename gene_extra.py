"""python gene_extra.py <cohort>   Our block recipe in gene space, as the counterpart of ours_v1 (which works on 30 principal
components): the same data-driven groups at k = 4, 8, 16, 32, the same log-ratio composition blocks, but the global block is the
sample's mean log-normalised expression of the 2,000 variable genes and each state block is the shrunk per-group shift of those
genes. The groups themselves still come from k-means on the PCA space. Saves runs/blocks/<cohort>.extra_gene.npz (rep `ours_gene`)."""
import sys, time, numpy as np
from spr.data import load; from spr.core import Prep, shrunk_shift; from spr import methods as M
name = sys.argv[1]; t = time.time(); c = load(name); P = Prep(c); Lh = P.L[:, P.hvg].tocsr(); out = {}
out['ours_gene.global'] = np.asarray((P.S @ Lh).todense(), np.float32) / P.ncell[:, None]
for k in (4, 8, 16, 32):
    lab = P.kmeans(k); cnt, gm = P.by_group(lab, Lh); ok = M._populated(cnt, frac=0.5)
    out[f'ours_gene.comp{k}'] = np.asarray(M.clr(cnt), np.float32); out[f'ours_gene.state{k}'] = shrunk_shift(cnt, gm, 10.0)[:, ok].reshape(P.ns, -1).astype(np.float32)
assert all(np.isfinite(v).all() for v in out.values()); np.savez(f'runs/blocks/{name}.extra_gene.npz', **out)
print('saved', name, {k.split('.')[1]: v.shape[1] for k, v in out.items()}, f'{time.time() - t:.0f}s', flush=True)
