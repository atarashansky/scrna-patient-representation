"""python build_blocks.py <cohort>   Computes every label-free sample representation once and saves the feature blocks to
runs/blocks/<cohort>.npz (keys '<representation>.<block>'), with the labels and patient groups, so that bench.py can score
methods, ablations and fusions without loading the count matrix. Also saves per-cell pathway scores for the bag models."""
import sys, os, time, numpy as np, scipy.sparse as sp
from spr.data import load; from spr.core import Prep; from spr import methods as M, baselines2 as B2
gmt = lambda f: {l.split('\t')[0]: l.rstrip('\n').split('\t')[2:] for l in open(f)}
name = sys.argv[1]; t0 = time.time(); c = load(name); P = Prep(c); H = gmt('raw/genesets/h.all.symbols.gmt'); out = {}; print(name, c.X.shape, f'prep {time.time() - t0:.0f}s', flush=True)
def put(rep, blocks):
    for n, X in blocks: X = np.asarray(X, np.float32); assert np.isfinite(X).all(), (rep, n); out[f'{rep}.{n}'] = X
for rep in ('pca_mean', 'pseudobulk', 'composition', 'ct_pca_concat', 'ct_pseudobulk', 'gloscope'): put(rep, M.METHODS[rep](P))
put('ours_v1', M.ours_v1(P, sets=H)); put('ours_v2', M.ours_v2(P, sets=H)); print(f'ours {time.time() - t0:.0f}s', flush=True)
for rep, f in (('qc', B2.qc), ('kme', B2.kme), ('pilot', B2.pilot), ('mfa_ct', B2.mfa_ct)): put(rep, f(P))
put('ctpca_f', [(f't{j}', X) for j, X in B2.ct_blocks(P, P.Z)]); print(f'baselines {time.time() - t0:.0f}s', flush=True)
for tag in ('geneformer_v1', 'geneformer_v2', 'geneformer_v2big', 'geneformer_v2cancer', 'scgpt', 'uce4', 'scvi_census'):
    if not os.path.exists(f'runs/emb/{name}_{tag}.npz'): continue
    put(tag + '_mean', M._fm_mean(tag)(P)); put(tag + '_ct', M._fm_ct(tag)(P)); idx, E = M._fm(P, tag)
    Q = type('Q', (), {})(); Q.ns = P.ns; Q.c = type('C', (), {})(); Q.c.sidx = c.sidx[idx]; Q.by_group = lambda lab, Mx, Q=Q: Prep.by_group(Q, lab, Mx)                 # the same per-type means on the embedded cells
    lab = M._types(P)[idx]; cnt, m = Q.by_group(lab, E); ok = np.flatnonzero(M._populated(cnt, 5))
    for j in ok: g = (m[:, j] * cnt[:, j:j + 1]).sum(0) / max(cnt[:, j].sum(), 1); out[f'{tag}_ctf.t{j}'] = np.where(cnt[:, j:j + 1] >= 5, m[:, j], g[None]).astype(np.float32)
G, gn = M.gene_table(P); out['genes.all'] = G.astype(np.float32); out['states.all'] = M.state_table(P).astype(np.float32)
# written beside the target and renamed: a bench.py that has the old block file open keeps reading the old file instead of a truncated one
os.makedirs('runs/blocks', exist_ok=True); tmp = f'runs/blocks/.tmp_{name}_{os.getpid()}.npz'; np.savez(tmp, y=c.y, groups=np.asarray(c.groups), gene_names=np.asarray(gn).astype(str), **out); os.replace(tmp, f'runs/blocks/{name}.npz')
Gs = M._gene_sets(P, H)
if Gs is not None: tmp = f'runs/prep/.tmp_{name}_{os.getpid()}_path.npy'; np.save(tmp, np.asarray((P.L @ Gs).todense(), np.float32).astype(np.float16)); os.replace(tmp, f'runs/prep/{name}_path.npy')
d = np.load(f'runs/prep/{name}.npz'); assert (d['y'] == c.y).all() and len(d['sidx']) == len(c.sidx) and (d['sidx'] == c.sidx).all(), 'bag cache does not match'
print('saved', name, len(out), 'blocks', f'{time.time() - t0:.0f}s', flush=True)
