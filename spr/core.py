"""Shared, label-free preprocessing of one cohort: normalisation, variable genes, PCA, cell groups, and group-by-sample summaries.
Everything here is unsupervised (it never sees the outcome), so it is computed once on all cells of the cohort."""
import numpy as np, scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans

class Prep:
    def __init__(self, c, n_hvg=2000, n_pc=30, seed=0, fit=None):
        """fit: optional boolean mask over cells. When given, the variable genes, the scaling, the principal axes and the cell
        groups are estimated on those cells only (the training patients) and then applied to all cells."""
        self.c, self.seed, self.fit = c, seed, fit; X = c.X.tocsr().astype(np.float32)
        if not c.meta.get('normalized'):
            lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1; X = sp.diags(1e4 / lib).dot(X).tocsr()
        if not c.meta.get('logged'): X.data = np.log1p(X.data)
        self.L = X                                   # log-normalised, all genes, sparse
        Xf = X if fit is None else X[fit]; m = np.asarray(Xf.mean(0)).ravel(); v = np.asarray(Xf.multiply(Xf).mean(0)).ravel() - m ** 2
        ok = np.asarray((Xf > 0).sum(0)).ravel() >= max(5, 0.002 * Xf.shape[0])
        disp = np.where(ok, v / np.maximum(m, 1e-6), -1)                        # dispersion within 20 mean-expression bins
        bins = np.digitize(m, np.quantile(m[ok], np.linspace(0, 1, 21)[1:-1])) if ok.any() else np.zeros_like(m, int); z = np.full(len(m), -np.inf)
        for b in np.unique(bins):
            i = np.where((bins == b) & ok)[0]
            if len(i) > 1: z[i] = (disp[i] - disp[i].mean()) / (disp[i].std() + 1e-9)
        self.hvg = np.sort(np.argsort(-z)[:min(n_hvg, int(ok.sum()))]); H = X[:, self.hvg].tocsc()
        Hf = H if fit is None else H[fit]; self.hm = np.asarray(Hf.mean(0)).ravel(); self.hs = np.sqrt(np.maximum(np.asarray(Hf.multiply(Hf).mean(0)).ravel() - self.hm ** 2, 1e-8))
        Hs = H.dot(sp.diags(1 / self.hs)).tocsr(); mu = self.hm / self.hs; Hc = Hs if fit is None else Hs[fit]; n = Hc.shape[0]            # exact PCA from the gene-gene covariance
        C = (Hc.T @ Hc).toarray().astype(np.float64) - n * np.outer(mu, mu); w, V = np.linalg.eigh(C); k = min(n_pc, len(w) - 1)
        self.V = V[:, ::-1][:, :k].astype(np.float32); self.Z = np.asarray(Hs @ self.V - (mu @ self.V)[None], np.float32); self.mu = mu
        self.ns = len(c.samples); self.S = sp.csr_matrix((np.ones(len(c.sidx), np.float32), (c.sidx, np.arange(len(c.sidx)))), shape=(self.ns, len(c.sidx)))
        self.ncell = np.asarray(self.S.sum(1)).ravel(); self._km = {}
    def kmeans(self, k):
        if k not in self._km: km = MiniBatchKMeans(k, random_state=self.seed, n_init=3, batch_size=4096); self._km[k] = km.fit_predict(self.Z) if self.fit is None else km.fit(self.Z[self.fit]).predict(self.Z)
        return self._km[k]
    def tree(self, k=64):
        """A hierarchy of cell states: k fine states (k-means in PCA space), merged by Ward linkage of their centres.
        Returns (leaf label per cell, linkage matrix). cut(n) gives the nested labelling with n groups."""
        if not hasattr(self, '_tree'):
            from scipy.cluster.hierarchy import linkage
            lab = self.kmeans(k); K = int(lab.max()) + 1; A = sp.csr_matrix((np.ones(len(lab), np.float32), (lab, np.arange(len(lab)))), shape=(K, len(lab)))
            cen = np.asarray(A @ self.Z) / np.maximum(np.asarray(A.sum(1)), 1); self._tree = (lab, linkage(cen, 'ward'))
        return self._tree
    def cut(self, n, k=64):
        from scipy.cluster.hierarchy import fcluster
        lab, Zl = self.tree(k); return (fcluster(Zl, n, 'maxclust') - 1)[lab]
    def authors(self):
        """Authors' cell types as integer codes, or None."""
        if 'celltype' not in self.c.cells or self.c.cells['celltype'].isna().all(): return None
        import pandas as pd; return pd.factorize(self.c.cells['celltype'].fillna('unknown'))[0]
    def by_group(self, lab, M):
        """Counts (samples x groups) and per-(sample, group) means of the rows of M (cells x d, dense or sparse) -> (ns, K, d)."""
        K = int(lab.max()) + 1; idx = self.c.sidx * K + lab
        A = sp.csr_matrix((np.ones(len(idx), np.float32), (idx, np.arange(len(idx)))), shape=(self.ns * K, len(idx)))
        cnt = np.asarray(A.sum(1)).ravel().reshape(self.ns, K); Sm = A @ M; Sm = Sm.toarray() if sp.issparse(Sm) else np.asarray(Sm)
        return cnt, (Sm / np.maximum(cnt.reshape(-1, 1), 1)).reshape(self.ns, K, -1)

def clr(cnt, pseudo=0.5):
    p = (cnt + pseudo) / (cnt + pseudo).sum(1, keepdims=True); l = np.log(p); return l - l.mean(1, keepdims=True)

def shrunk_shift(cnt, mean, tau=10.0, rows=None):
    """Per-(sample, group) mean minus the group's mean over samples (weighted by cells), shrunk to zero when the sample has few cells there."""
    w = cnt[:, :, None]; wr, mr = (w, mean) if rows is None else (w[rows], mean[rows]); g = (mr * wr).sum(0, keepdims=True) / np.maximum(wr.sum(0, keepdims=True), 1); return (mean - g) * (w / (w + tau))        # rows: samples that define the reference (training samples)
