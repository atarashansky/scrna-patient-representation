"""More label-free sample representations used as baselines. Each takes a Prep and returns [(name, samples x d)].
All are my re-implementations from the papers' descriptions; departures are stated in each docstring."""
import numpy as np, scipy.sparse as sp
from .core import clr
from .methods import _types, _populated

def qc(P):
    """Technical covariates only: log cells per sample, mean log library size, mean genes detected, mitochondrial share.
    If this predicts the outcome, part of the signal is sample handling or batch rather than biology."""
    X = P.c.X.tocsr(); lib = np.asarray(X.sum(1)).ravel(); ng = np.diff(X.indptr).astype(np.float64); mt = np.flatnonzero(np.char.startswith(np.char.upper(np.asarray(P.c.genes).astype(str)), 'MT-'))
    mito = np.asarray(X[:, mt].sum(1)).ravel() / np.maximum(lib, 1e-9) if len(mt) else np.zeros(len(lib)); f = lambda v: np.asarray(P.S @ v).ravel() / P.ncell
    return [('qc', np.c_[np.log(P.ncell), f(np.log1p(lib)), f(np.log1p(ng)), f(mito)])]

def kme(P, D=512, seed=0):
    """Kernel mean embedding: each sample is the mean of random Fourier features of its cells (Gaussian kernel on the standardised
    principal components, bandwidth by the median heuristic on 2,000 cells). Distances between samples approximate the MMD."""
    r = np.random.default_rng(seed); Z = P.Z / (P.Z.std(0) + 1e-9); s = Z[r.choice(len(Z), min(2000, len(Z)), replace=False)]; d2 = ((s[:, None] - s[None]) ** 2).sum(-1); g = 1.0 / np.median(d2[d2 > 0])
    W = r.normal(size=(Z.shape[1], D)).astype(np.float32) * np.sqrt(2 * g); b = r.uniform(0, 2 * np.pi, D).astype(np.float32); out = np.zeros((P.ns, D), np.float32)
    for a in range(0, len(Z), 100000): sl = slice(a, a + 100000); np.add.at(out, P.c.sidx[sl], np.cos(Z[sl] @ W + b) * np.sqrt(2.0 / D))
    return [('kme', out / P.ncell[:, None])]

def _sinkhorn(a, B, C, eps=0.05, it=300):
    """Entropic optimal-transport cost between histogram a and every column of B (ground cost C scaled to max 1)."""
    K = np.exp(-C / eps); u = np.ones((len(a), B.shape[1])) / len(a)
    for _ in range(it): v = B / (K.T @ u + 1e-300); u = a[:, None] / (K @ v + 1e-300)
    return ((u * ((K * C) @ v)).sum(0))

def pilot(P, mds=10):
    """PILOT (Joodaki et al., Mol Syst Biol 2024): a sample is its cell-type proportions; the distance between two samples is the
    Wasserstein distance with the cosine distance between cell-type centroids (in PCA space) as ground cost. Departures: entropic
    (Sinkhorn, eps 0.05) instead of exact transport, and classical MDS (10 coordinates) in place of the paper's diffusion map."""
    lab = _types(P); K = int(lab.max()) + 1; cnt = np.zeros((P.ns, K)); np.add.at(cnt, (P.c.sidx, lab), 1); keep = cnt.sum(0) > 0; cnt = cnt[:, keep]; pr = (cnt + 1e-6) / (cnt + 1e-6).sum(1, keepdims=True)
    A = sp.csr_matrix((np.ones(len(lab), np.float32), (lab, np.arange(len(lab)))), shape=(K, len(lab))); cen = (np.asarray(A @ P.Z) / np.maximum(np.asarray(A.sum(1)), 1))[keep]
    cn = cen / (np.linalg.norm(cen, axis=1, keepdims=True) + 1e-9); C = np.clip(1 - cn @ cn.T, 0, None); C = C / max(C.max(), 1e-9); n = P.ns; Dm = np.zeros((n, n))
    for i in range(n): Dm[i] = _sinkhorn(pr[i], pr.T, C)
    Dm = np.clip((Dm + Dm.T) / 2 - (np.diag(Dm)[:, None] + np.diag(Dm)[None]) / 2, 0, None); J = np.eye(n) - 1.0 / n; w, v = np.linalg.eigh(-0.5 * J @ Dm @ J); o = np.argsort(-w)[:mds]      # Dm is a squared-distance-like cost (debiased)
    return [('pilot', v[:, o] * np.sqrt(np.clip(w[o], 0, None)))]

def mfa_ct(P, k=10, min_cells=5):
    """Multi-view factors across cell types, in the spirit of MOFAcell (Ramirez Flores et al., eLife 2023): one view per cell type
    (its pseudobulk on the variable genes), each view centred and scaled to unit total variance, then the leading k joint factors.
    Departure: classical multiple factor analysis (an SVD) instead of MOFA's sparse Bayesian factor model. Label-free."""
    cnt, m = P.by_group(_types(P), P.L[:, P.hvg]); ok = _populated(cnt, min_cells); cnt, m = cnt[:, ok], m[:, ok]
    g = (m * cnt[:, :, None]).sum(0) / np.maximum(cnt.sum(0), 1)[:, None]; m = np.where(cnt[:, :, None] >= min_cells, m, g[None]); V = []
    for j in range(m.shape[1]): x = m[:, j] - m[:, j].mean(0); V.append(x / (np.linalg.norm(x) + 1e-9))
    U, S, _ = np.linalg.svd(np.hstack(V), full_matrices=False); k = min(k, len(S) - 1); return [('mfa_ct', U[:, :k] * S[:k])]

def ct_blocks(P, M, min_cells=5):
    """One block per cell type (mean of the rows of M over the sample's cells of that type; cohort mean where the sample has
    fewer than min_cells), for late fusion. Returns [(index of the type, samples x d)]."""
    cnt, m = P.by_group(_types(P), M); ok = np.flatnonzero(_populated(cnt, min_cells)); out = []
    for j in ok: g = (m[:, j] * cnt[:, j:j + 1]).sum(0) / max(cnt[:, j].sum(), 1); out.append((int(j), np.where(cnt[:, j:j + 1] >= min_cells, m[:, j], g[None])))
    return out
