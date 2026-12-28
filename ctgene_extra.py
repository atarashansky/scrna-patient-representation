"""python ctgene_extra.py <cohort>   Label-free tables for the cell type x gene methods of spr/ctgene.py (rules there), saved to
runs/ctgene/<cohort>.npz. Not written to runs/blocks: the tables hold NaN for missing (sample, group) entries and are large, and
bench.py loads every array of every runs/blocks/<cohort>.extra_*.npz for every method.
Reads the count matrix once and walks it in chunks of 20,000 cells (normalisation and log as in spr/core.py Prep), so the peak
memory is the stored matrix plus one chunk. Pass 1: mean, variance and detection of every gene -> the 2,000 variable genes by
Prep's rule. Pass 2: per (sample, group) sums of those genes for the cell types, and of the top 200 for the k-means states."""
import sys, os, json, time, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans
MIN_CELLS, FRAC, CH = 10, 0.25, 20000
name = sys.argv[1]; t0 = time.time(); d = f'data/{name}'; meta = json.load(open(f'{d}/meta.json')) if os.path.exists(f'{d}/meta.json') else {}
cells = pd.read_csv(f'{d}/cells.csv', dtype={'sample': str}, usecols=['sample']); samples = pd.read_csv(f'{d}/samples.csv', dtype={'sample': str, 'patient': str})
keep = cells['sample'].isin(samples['sample']).to_numpy(); samples = samples[samples['sample'].isin(cells['sample'][keep])].reset_index(drop=True)          # as spr/data.py Cohort
sidx = pd.Categorical(cells['sample'][keep], categories=samples['sample']).codes.astype(np.int64); rows = np.flatnonzero(keep); ns = len(samples); nc = len(rows)
p = np.load(f'runs/prep/{name}.npz'); y = np.load(f'runs/blocks/{name}.npz')['y']; assert len(p['sidx']) == nc and (p['sidx'] == sidx).all() and (p['y'] == y).all() and len(y) == ns, 'bag cache does not match the cohort'
genes = np.array(open(f'{d}/genes.txt').read().rstrip('\n').split('\n')); X = sp.load_npz(f'{d}/counts.npz').tocsr(); assert X.shape == (len(cells), len(genes)); ng = len(genes)
def chunks():
    for i in range(0, nc, CH):
        C = X[rows[i:i + CH]].astype(np.float32)
        if not meta.get('normalized'): lib = np.asarray(C.sum(1)).ravel(); lib[lib == 0] = 1; C = sp.diags((1e4 / lib).astype(np.float32)).dot(C).tocsr()
        if not meta.get('logged'): C.data = np.log1p(C.data)
        yield i, C
s1 = np.zeros(ng); s2 = np.zeros(ng); nz = np.zeros(ng)
for i, C in chunks(): s1 += np.asarray(C.sum(0)).ravel(); s2 += np.asarray(C.multiply(C).sum(0)).ravel(); nz += np.bincount(C.indices[C.data > 0], minlength=ng)
m = s1 / nc; v = s2 / nc - m ** 2; ok = nz >= max(5, 0.002 * nc); disp = np.where(ok, v / np.maximum(m, 1e-6), -1)
bins = np.digitize(m, np.quantile(m[ok], np.linspace(0, 1, 21)[1:-1])); z = np.full(ng, -np.inf)
for b in np.unique(bins):
    j = np.where((bins == b) & ok)[0]
    if len(j) > 1: z[j] = (disp[j] - disp[j].mean()) / (disp[j].std() + 1e-9)
hvg = np.sort(np.argsort(-z)[:min(2000, int(ok.sum()))]); top = np.sort(np.argsort(-z[hvg], kind='stable')[:200]); print(name, 'cells', nc, 'genes', ng, f'pass 1 {time.time() - t0:.0f}s', flush=True)
Z = p['Z']; labs = {'ct': np.unique(p['types'], return_inverse=True)[1]}
for k in (32, 64): labs[f'fs{k}'] = MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit_predict(Z)
K = {a: int(l.max()) + 1 for a, l in labs.items()}; S = {a: np.zeros((ns * K[a], len(hvg) if a == 'ct' else len(top))) for a in labs}; print(f'states {time.time() - t0:.0f}s', flush=True)
def add(acc, gid, M):
    u, inv = np.unique(gid, return_inverse=True); A = sp.csr_matrix((np.ones(len(gid), np.float32), (inv, np.arange(len(gid)))), shape=(len(u), len(gid))); B = A @ M; acc[u] += B.toarray() if sp.issparse(B) else np.asarray(B)
for i, C in chunks():
    H = C[:, hvg].tocsr(); T = H[:, top].tocsr(); sl = slice(i, i + C.shape[0])
    for a in labs: add(S[a], sidx[sl] * K[a] + labs[a][sl], H if a == 'ct' else T)
del X
out = dict(y=y, hvg=hvg, hvg_names=genes[hvg].astype(str), top200=hvg[top])
def table(a, acc):
    cnt = np.bincount(sidx * K[a] + labs[a], minlength=ns * K[a]).reshape(ns, K[a]); kp = (cnt >= MIN_CELLS).mean(0) >= FRAC
    if not kp.any(): kp = np.arange(K[a]) == np.argmax(cnt.sum(0))
    M = (acc / np.maximum(cnt.reshape(-1, 1), 1)).reshape(ns, K[a], -1)[:, kp].astype(np.float32); M[cnt[:, kp] < MIN_CELLS] = np.nan; return M, np.flatnonzero(kp), cnt
for a, key in (('ct', 'ctg'), ('fs32', 'fs32'), ('fs64', 'fs64')): out[key], out[key + '_ids'], out[key + '_cnt'] = table(a, S[a])
f = f'runs/prep/{name}_path.npy'
if os.path.exists(f):
    Pm = np.load(f, mmap_mode='r'); assert len(Pm) == nc, 'pathway scores do not match the bag cache'; acc = np.zeros((ns * K['ct'], Pm.shape[1]))
    for i in range(0, nc, CH): add(acc, sidx[i:i + CH] * K['ct'] + labs['ct'][i:i + CH], np.asarray(Pm[i:i + CH], np.float32))
    out['ctpath'] = table('ct', acc)[0]
assert all(np.isfinite(out[k][~np.isnan(out[k])]).all() for k in ('ctg', 'fs32', 'fs64', 'ctpath') if k in out)
os.makedirs('runs/ctgene', exist_ok=True); tmp = f'runs/ctgene/.{name}.tmp.npz'; np.savez(tmp, **out); os.replace(tmp, f'runs/ctgene/{name}.npz')
print('saved', name, {k: (out[k].shape, f'{np.isnan(out[k]).any(2).mean():.2f} missing') for k in ('ctg', 'fs32', 'fs64', 'ctpath') if k in out}, f'{time.time() - t0:.0f}s', flush=True)
