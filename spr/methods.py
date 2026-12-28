"""Sample representations. Each function takes a Prep and returns a list of feature blocks [(name, samples x d array)].
None of them sees the outcome. Baselines first, then ours."""
import numpy as np, scipy.sparse as sp
from .core import clr, shrunk_shift

def _types(P, k=12):
    a = P.authors(); return a if a is not None else P.kmeans(k)

# ---------------- baselines ----------------
def pca_mean(P):                                   # owner's baseline: mean pooling on PCA
    return [('pca_mean', np.asarray(P.S @ P.Z) / P.ncell[:, None])]
def pseudobulk(P):                                 # whole-sample pseudobulk on the variable genes
    return [('pb', np.asarray((P.S @ P.L[:, P.hvg]).todense()) / P.ncell[:, None])]
def composition(P):                                # cell-type proportions, centred log-ratio
    lab = _types(P); cnt = np.zeros((P.ns, lab.max() + 1)); np.add.at(cnt, (P.c.sidx, lab), 1); return [('comp', clr(cnt))]
def _populated(cnt, min_cells=5, frac=0.8):
    """Groups with at least min_cells cells in at least `frac` of the samples. Within-group features of sparsely populated groups
    were anti-predictive on real data (Sade-Feldman: AUROC 0.25 for per-group pseudobulk with all groups, see docs/log.md);
    their information is whether the group is there at all, which the composition features carry."""
    ok = (cnt >= min_cells).mean(0) >= frac
    return ok if ok.any() else (np.arange(cnt.shape[1]) == np.argmax(cnt.sum(0)))
def _ct_means(P, M, min_cells=5):
    cnt, m = P.by_group(_types(P), M); ok = _populated(cnt, min_cells); cnt, m = cnt[:, ok], m[:, ok]
    g = (m * cnt[:, :, None]).sum(0) / np.maximum(cnt.sum(0), 1)[:, None]; return np.where(cnt[:, :, None] >= min_cells, m, g[None]).reshape(P.ns, -1)
def ct_pca_concat(P):                              # owner's baseline: an embedding per cell type, concatenated
    return [('ct_pca', _ct_means(P, P.Z))]
def ct_pseudobulk(P):                              # per-cell-type pseudobulk on the variable genes, concatenated
    return [('ct_pb', _ct_means(P, P.L[:, P.hvg]))]
def ct_pseudobulk_comp(P): return ct_pseudobulk(P) + composition(P)

# ---------------- ours, version 1 ----------------
def ours_v1(P, ks=(4, 8, 16, 32), tau=10.0, sets=None, lr=None, use=('comp', 'state', 'path', 'lr', 'global')):
    """Multi-resolution groups from the data (k-means on the PCA space at several k). Per group: its proportion (CLR),
    the shrunk shift of its cells in PCA space, and shrunk pathway scores; plus ligand-receptor scores between the coarse groups."""
    B = []
    if 'global' in use: B.append(('global', np.asarray(P.S @ P.Z) / P.ncell[:, None]))
    G = _gene_sets(P, sets) if (sets and 'path' in use) else None
    for k in ks:
        lab = P.kmeans(k); cnt, m = P.by_group(lab, P.Z)
        if 'comp' in use: B.append((f'comp{k}', clr(cnt)))
        ok = _populated(cnt, frac=0.5)
        if 'state' in use: B.append((f'state{k}', shrunk_shift(cnt, m, tau, getattr(P, 'ref', None))[:, ok].reshape(P.ns, -1)))
        if G is not None and k <= 16:
            _, pm = P.by_group(lab, P.L @ G); B.append((f'path{k}', shrunk_shift(cnt, pm, tau, getattr(P, 'ref', None))[:, ok].reshape(P.ns, -1)))
    if lr and 'lr' in use:
        b = _lr_block(P, lr, P.kmeans(ks[1] if len(ks) > 1 else ks[0]))
        if b is not None: B.append(('lr', b))
    return B

# ---------------- ours, version 2: the patient as a landscape of cell states, at every scale ----------------
def _balances(P, k=64, tau=20.0, pseudo=0.5):
    """One feature per branch point of the state tree: log ratio of the sample's cells on the two sides, shrunk to the cohort's
    ratio when the sample has few cells under that branch. Returns (coarse: the 15 highest branch points, fine: the rest)."""
    lab, Zl = P.tree(k); K = int(lab.max()) + 1; cnt = np.zeros((P.ns, K)); np.add.at(cnt, (P.c.sidx, lab), 1)
    node = [cnt[:, i] for i in range(K)]; F = []
    for a, b, _, _ in Zl:
        l, r = node[int(a)], node[int(b)]; n = l + r; ref = np.log((l.sum() + pseudo) / (r.sum() + pseudo))
        F.append((np.log((l + pseudo) / (r + pseudo)) - ref) * (n / (n + tau))); node.append(n)
    F = np.array(F).T[:, ::-1]; return F[:, :15], F[:, 15:]                      # the last merges are the top of the tree
def _sliced(P, n_dir=64, q=np.linspace(0.05, 0.95, 19)):
    """The sample's whole cell distribution without any clustering: quantiles of its cells along the PCA axes and random directions.
    Euclidean distance between two such vectors approximates the sliced Wasserstein distance between the two samples."""
    r = np.random.default_rng(P.seed); D = r.normal(size=(P.Z.shape[1], n_dir)); D /= np.linalg.norm(D, axis=0); D = np.hstack([np.eye(P.Z.shape[1]), D]).astype(np.float32)
    s = P.Z.std(0); out = np.zeros((P.ns, D.shape[1] * len(q)), np.float32); order = np.argsort(P.c.sidx, kind='stable'); b = np.r_[0, np.cumsum(np.bincount(P.c.sidx, minlength=P.ns))]
    for i in range(P.ns):
        ix = order[b[i]:b[i + 1]]
        if len(ix): out[i] = np.quantile((P.Z[ix] / s) @ D, q, axis=0).T.ravel()
    return out
def _spread(P, lab, tau=20.0, n_pc=10):
    """Heterogeneity inside each group: log standard deviation of the sample's cells along the leading PCA axes, relative to the cohort."""
    cnt, m1 = P.by_group(lab, P.Z[:, :n_pc]); _, m2 = P.by_group(lab, P.Z[:, :n_pc] ** 2); v = np.log(np.maximum(m2 - m1 ** 2, 1e-4)) / 2
    return cnt, shrunk_shift(np.maximum(cnt - 1, 0), v, tau)
def ours_v2(P, cuts=(4, 8, 16, 32), tau=10.0, sets=None, lr=None, use=('global', 'tree', 'state', 'path', 'sliced', 'spread', 'genes')):
    B = []
    if 'global' in use: B.append(('global', np.asarray(P.S @ P.Z) / P.ncell[:, None]))
    if 'tree' in use: c, f = _balances(P); B += [('tree_top', c), ('tree_fine', f)]
    if 'sliced' in use: B.append(('sliced', _sliced(P)))
    G = _gene_sets(P, sets) if (sets and 'path' in use) else None
    for k in cuts:
        lab = P.cut(k); cnt, m = P.by_group(lab, P.Z); ok = _populated(cnt, frac=0.5)
        if 'state' in use: B.append((f'state{k}', shrunk_shift(cnt, m, tau)[:, ok].reshape(P.ns, -1)))
        if G is not None and k <= 16: _, pm = P.by_group(lab, P.L @ G); B.append((f'path{k}', shrunk_shift(cnt, pm, tau)[:, ok].reshape(P.ns, -1)))
        if 'spread' in use and k <= 8: c2, sp_ = _spread(P, lab); B.append((f'spread{k}', sp_[:, ok].reshape(P.ns, -1)))
        if 'genes' in use and k == cuts[0]: _, gm = P.by_group(lab, P.L[:, P.hvg]); B.append((f'genes{k}', shrunk_shift(cnt, gm, tau)[:, ok].reshape(P.ns, -1)))
    if lr and 'lr' in use:
        b = _lr_block(P, lr, P.cut(8))
        if b is not None: B.append(('lr', b))
    return B

def _gene_sets(P, sets, min_genes=8):
    """sets: {name: [symbols]} -> sparse genes x sets matrix whose columns average the standardised expression of the set's genes."""
    pos = {g: i for i, g in enumerate(P.c.genes)}; L = P.L; m = np.asarray(L.mean(0)).ravel(); s = np.sqrt(np.maximum(np.asarray(L.multiply(L).mean(0)).ravel() - m ** 2, 1e-8))
    r, c, v, j = [], [], [], 0
    for name, genes in sets.items():
        idx = [pos[g] for g in genes if g in pos and m[pos[g]] > 0]
        if len(idx) < min_genes: continue
        r += idx; c += [j] * len(idx); v += list(1 / (s[idx] * len(idx))); j += 1
    return sp.csc_matrix((v, (r, c)), shape=(len(P.c.genes), j), dtype=np.float32) if j else None

def _lr_block(P, pairs, lab, top=200):
    """pairs: [(ligand, receptor)]. Score for (sender group a, receiver group b, pair) = mean ligand in a x mean receptor in b,
    per sample; the `top` most variable scores across samples are kept (variance is label-free)."""
    pos = {g: i for i, g in enumerate(P.c.genes)}; pr = [(pos[a], pos[b]) for a, b in pairs if a in pos and b in pos]
    if not pr: return None
    genes = sorted({i for p in pr for i in p}); gi = {g: i for i, g in enumerate(genes)}; cnt, m = P.by_group(lab, P.L[:, genes]); K = m.shape[1]
    w = (cnt / (cnt + 10.0))[:, :, None]; m = m * w
    li = np.array([gi[a] for a, _ in pr]); ri = np.array([gi[b] for _, b in pr])
    F = (m[:, :, None, li] * m[:, None, :, ri]).reshape(P.ns, -1); v = F.var(0); keep = np.argsort(-v)[:top]; return np.sqrt(F[:, keep])


# ---------------- foundation-model baselines (embeddings computed by fm/*.py on a capped draw of cells per sample) ----------------
def _fm(P, tag):
    import os; f = f'runs/emb/{P.c.name}_{tag}.npz'
    if not os.path.exists(f): raise FileNotFoundError(f'{f}: run the embedding script first')
    d = np.load(f); return d['idx'], d['E'].astype(np.float32)
def _fm_mean(tag):
    def f(P):
        idx, E = _fm(P, tag); A = sp.csr_matrix((np.ones(len(idx), np.float32), (P.c.sidx[idx], np.arange(len(idx)))), shape=(P.ns, len(idx)))
        return [(tag + '_mean', np.asarray(A @ E) / np.maximum(np.asarray(A.sum(1)), 1))]
    return f
def _fm_ct(tag, min_cells=5):
    def f(P):
        idx, E = _fm(P, tag); lab = _types(P)[idx]; K = int(lab.max()) + 1; g = P.c.sidx[idx] * K + lab
        A = sp.csr_matrix((np.ones(len(idx), np.float32), (g, np.arange(len(idx)))), shape=(P.ns * K, len(idx))); cnt = np.asarray(A.sum(1)).ravel().reshape(P.ns, K)
        m = (np.asarray(A @ E) / np.maximum(cnt.reshape(-1, 1), 1)).reshape(P.ns, K, -1); ok = _populated(cnt, min_cells); cnt, m = cnt[:, ok], m[:, ok]
        gm = (m * cnt[:, :, None]).sum(0) / np.maximum(cnt.sum(0), 1)[:, None]; return [(tag + '_ct', np.where(cnt[:, :, None] >= min_cells, m, gm[None]).reshape(P.ns, -1))]
    return f
METHODS = {'pca_mean': pca_mean, 'pseudobulk': pseudobulk, 'composition': composition, 'ct_pca_concat': ct_pca_concat,
           'ct_pseudobulk': ct_pseudobulk, 'ct_pseudobulk_comp': ct_pseudobulk_comp, 'ours_v1': ours_v1, 'ours_v2': ours_v2}
for _t in ('geneformer_v1', 'geneformer_v2', 'geneformer_v2big', 'geneformer_v2cancer', 'scgpt', 'uce4', 'scvi_census'): METHODS[_t + '_mean'] = _fm_mean(_t); METHODS[_t + '_ct'] = _fm_ct(_t)

# ---------------- single-feature baselines ----------------
BIOMARKERS = ('CXCL13', 'CD274', 'PDCD1', 'IFNG', 'GZMB', 'TCF7', 'FOXP3', 'CCR8', 'MKI67')
def gene_table(P, min_frac=0.01):
    """Whole-sample mean log expression of every gene detected in at least min_frac of the cells: (samples x genes, gene names)."""
    ok = np.asarray((P.L > 0).mean(0)).ravel() >= min_frac; return np.asarray((P.S @ P.L[:, ok]).todense()) / P.ncell[:, None], np.asarray(P.c.genes)[ok]
def state_table(P, k=64):
    lab, _ = P.tree(k); cnt = np.zeros((P.ns, int(lab.max()) + 1)); np.add.at(cnt, (P.c.sidx, lab), 1); return clr(cnt)
def _one_gene(g):
    def f(P):
        i = np.flatnonzero(np.asarray(P.c.genes) == g)
        return [('gene_' + g, np.asarray((P.S @ P.L[:, i[:1]]).todense()) / P.ncell[:, None] if len(i) else np.zeros((P.ns, 1)))]
    return f
for _g in BIOMARKERS: METHODS['gene_' + _g] = _one_gene(_g)

# ---------------- GloScope (Wang, Torous, Gong, Purdom, Genome Biol 2024) ----------------
def gloscope(P, dims=10, k=25, cap=500, mds=10):
    """Each sample is a density over the first `dims` principal components; the dissimilarity of two samples is the symmetrised
    Kullback-Leibler divergence with the k-nearest-neighbour estimator (the paper's kNN variant; k = 25 as in the patpy port),
    square-rooted. As in the paper's demonstration the samples are then placed by classical MDS (10 coordinates), which uses no
    labels; the usual classifier is trained on those coordinates. At most `cap` cells per sample (seeded)."""
    from sklearn.neighbors import NearestNeighbors
    r = np.random.default_rng(0); Z = np.asarray(P.Z[:, :dims], np.float64); S = [Z[ix if len(ix) <= cap else r.choice(ix, cap, replace=False)] for ix in (np.flatnonzero(P.c.sidx == s) for s in range(P.ns))]
    n = len(S); m = np.array([len(x) for x in S]); kk = [min(k, len(x) - 1) for x in S]; own = []; A = np.zeros((n, n)); allc = np.concatenate(S); st = np.r_[0, np.cumsum(m)]
    for j in range(n):
        nn_ = NearestNeighbors(n_neighbors=kk[j] + 1).fit(S[j]); own.append(np.log(nn_.kneighbors(S[j])[0][:, kk[j]] + 1e-12)); d = np.log(nn_.kneighbors(allc, n_neighbors=kk[j])[0][:, -1] + 1e-12)
        A[:, j] = [d[st[i]:st[i + 1]].mean() for i in range(n)]                              # mean log distance of i's cells to their k-th neighbour in j
    KL = dims * (A - np.array([o.mean() for o in own])[:, None]) + np.log(m[None, :] / (m[:, None] - 1)); np.fill_diagonal(KL, 0); D = np.sqrt(np.clip(KL + KL.T, 0, None))
    J = np.eye(n) - 1.0 / n; w, v = np.linalg.eigh(-0.5 * J @ (D ** 2) @ J); o = np.argsort(-w)[:mds]; return [('gloscope', v[:, o] * np.sqrt(np.clip(w[o], 0, None)))]
METHODS['gloscope'] = gloscope
