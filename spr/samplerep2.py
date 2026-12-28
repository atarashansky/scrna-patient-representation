"""Four published baselines that were missing (docs/missing_baselines.md M3, M4, M7, M8), re-implemented in Python from the papers
and the official sources (read, not copied, not run). Citations, what was matched and every departure: docs/samplerep_methods.md.
  cna(Z, sidx, ns)            CNA neighbourhood-abundance matrix -> sample loadings of its principal components   (label-free)
  scslide(Z, sidx, ns)        scSLIDE landmark-density matrix, chi-square residuals -> principal components        (label-free)
  fp_scslide_pls(...)         the supervised scSLIDE form: PLS on the residual matrix, fitted on the training samples only
  scitd(P)                    scITD-like Tucker decomposition of the sample x gene x cell-type tensor -> donor scores (label-free)
  precise_oof(E, sidx, y, F)  PRECISE-like: boosted trees on cells labelled with their sample's label, Boruta-style gene selection
                              inside each training fold, sample score = share of cells predicted positive
The three label-free ones never see the outcome and are computed once on all cells of the cohort (transductive, like every block
of build_blocks.py). Everything that sees the outcome is fitted on the training samples of the fold."""
import os, numpy as np, scipy.sparse as sp, torch
NT = min(4, len(os.sched_getaffinity(0))); torch.set_num_threads(NT)

# ---------------- shared: exact nearest neighbours ----------------
def knn(Q, X, k, skip_self=False, budget=1.5e8):
    """The k nearest rows of X (Euclidean) for every row of Q, exact, in chunks on the CPU. skip_self: Q is X and a row is not its
    own neighbour. Returns (indices, distances), both (len(Q), k), nearest first."""
    Xt = torch.from_numpy(np.ascontiguousarray(X, np.float32)); x2 = (Xt ** 2).sum(1); n = len(Q); step = max(16, int(budget // len(X))); I = np.zeros((n, k), np.int64); D = np.zeros((n, k), np.float32)
    for a in range(0, n, step):
        q = Xt[a:a + step] if skip_self else torch.from_numpy(np.ascontiguousarray(Q[a:a + step], np.float32)); d = (q ** 2).sum(1)[:, None] + x2[None] - 2 * q @ Xt.T
        if skip_self: d[torch.arange(len(q)), torch.arange(a, a + len(q))] = float('inf')
        v, i = torch.topk(d, k, dim=1, largest=False); I[a:a + step] = i.numpy(); D[a:a + step] = v.clamp_(min=0).sqrt_().numpy()
    return I, D

# ---------------- 1. CNA ----------------
def umap_graph(Z, n_neighbors=15):
    """The fuzzy nearest-neighbour graph that scanpy's `pp.neighbors` builds by default (UMAP connectivities; n_neighbors counts the
    cell itself): per cell, the distance to its nearest neighbour is subtracted and a bandwidth is found by bisection so that the
    weights of its neighbours sum to log2(n_neighbors); the directed graph is symmetrised by the probabilistic union a + b - ab."""
    n = len(Z); k = n_neighbors - 1; I, D = knn(Z, Z, k, skip_self=True); D = D.astype(np.float64); pos = D > 0
    rho = np.where(pos.any(1), D[np.arange(n), pos.argmax(1)], 0.0); target = np.log2(n_neighbors); lo = np.zeros(n); hi = np.full(n, np.inf); sig = np.ones(n); G = np.maximum(D - rho[:, None], 0)
    for _ in range(64):
        ps = np.exp(-G / sig[:, None]).sum(1); ok = np.abs(ps - target) < 1e-5
        if ok.all(): break
        up = (ps > target) & ~ok; dn = (ps <= target) & ~ok; hi[up] = sig[up]; lo[dn] = sig[dn]; sig = np.where(ok, sig, np.where(np.isinf(hi), sig * 2, (lo + hi) / 2))
    sig = np.maximum(sig, 1e-3 * np.where(rho > 0, D.mean(1), D.mean())); W = np.exp(-G / sig[:, None]).astype(np.float32)
    A = sp.csr_matrix((W.ravel(), (np.repeat(np.arange(n), k), I.ravel())), shape=(n, n)); return (A + A.T - A.multiply(A.T)).tocsr()
def _row_kurtosis(X, step=65536):
    out = np.zeros(len(X))
    for a in range(0, len(X), step): x = X[a:a + step].astype(np.float64); x -= x.mean(1, keepdims=True); m2 = (x ** 2).mean(1); out[a:a + step] = (x ** 4).mean(1) / np.maximum(m2, 1e-300) ** 2 - 3
    return out
def cna_npcs(n):
    """The largest number of components CNA's association test tries for n samples (its default `ks`)."""
    incr = max(int(0.02 * n), 1); return max(min(4 * incr, n // 5), 1)
def cna(Z, sidx, ns, n_neighbors=15, max_steps=15, npcs=None, verbose=False):
    """Co-varying neighbourhood analysis, the representation part. Every cell anchors a neighbourhood; the abundance of a sample in
    a neighbourhood is the probability that a random walk on the cell graph started from the sample's cells is at the anchor after
    s steps. s is chosen by CNA's rule (stop when the median kurtosis of the neighbourhoods drops by less than 3 in a step; at
    least 3, at most 15 steps). The samples x neighbourhoods matrix is centred and scaled per neighbourhood and decomposed;
    returns the sample loadings of the leading components (unit norm), samples x npcs."""
    A = umap_graph(Z, n_neighbors); n = len(Z); C = np.bincount(sidx, minlength=ns).astype(np.float32); s = np.zeros((n, ns), np.float32); s[np.arange(n), sidx] = 1
    cs = (np.asarray(A.sum(0)).ravel() + 1).astype(np.float32)[:, None]; prev = np.inf
    for i in range(max_steps):
        s /= cs; s = A @ s + s; med = float(np.median(_row_kurtosis(s / C)))
        if verbose: print(f'  cna step {i + 1} median kurtosis {med:.2f}', flush=True)
        if prev - med < 3 and i + 1 >= 3: break
        prev = med
    s /= C; G = np.zeros((ns, ns))                                           # Gram matrix of the standardised neighbourhood columns
    for a in range(0, n, 65536): x = s[a:a + 65536].astype(np.float64); x -= x.mean(1, keepdims=True); x /= np.maximum(x.std(1, keepdims=True), 1e-300); G += x.T @ x
    w, U = np.linalg.eigh(G); U = U[:, ::-1]; k = min(npcs or cna_npcs(ns), ns - 1); return U[:, :k].astype(np.float32), i + 1

# ---------------- 2. scSLIDE ----------------
def landmarks(Z, n_land=5000, max_share=0.25, seed=0):
    """Landmark cells drawn without replacement with probability proportional to their statistical leverage in the PC matrix."""
    n = len(Z); m = int(min(n_land, max(10, n * max_share))); Q = np.linalg.qr(np.asarray(Z, np.float64) - np.mean(Z, 0))[0]; lev = (Q ** 2).sum(1); return np.sort(np.random.default_rng(seed).choice(n, m, replace=False, p=lev / lev.sum()))
def landmark_counts(X, land, sidx, ns, k=5):
    """Samples x landmarks: how many cells of the sample have the landmark among their k nearest landmarks (binary links; the
    landmark cells themselves are not counted as query cells)."""
    q = np.setdiff1d(np.arange(len(X)), land); I, _ = knn(X[q], X[land], k); M = np.zeros((ns, len(land))); np.add.at(M, (np.repeat(sidx[q], k), I.ravel()), 1); return M
def chisq(M):
    """Chi-square (Pearson) residuals of a count table: (observed - expected) / sqrt(expected), expected = row total x column total / total."""
    E = M.sum(1, keepdims=True) * M.sum(0, keepdims=True) / M.sum()
    with np.errstate(divide='ignore', invalid='ignore'): R = (M - E) / np.sqrt(E)
    R[~np.isfinite(R)] = 0; return R
def diffmap(X, ncomp=10, n_local=(5, 6, 7)):
    """Diffusion map of the rows of X (columns standardised first; cosine distance; locally scaled Gaussian kernel; density
    normalisation). Returns the leading non-trivial components, rows x ncomp."""
    X = np.asarray(X, np.float64); X = X[:, X.std(0) > 1e-12]; X = (X - X.mean(0)) / X.std(0); n = len(X); Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12); D = np.clip(1 - Xn @ Xn.T, 0, None); np.fill_diagonal(D, 0)
    srt = np.sort(D, 1); sg = np.maximum(np.median(srt[:, [min(j, n - 1) for j in n_local]], 1), 1e-12); s2 = sg[:, None] ** 2 + sg[None] ** 2; W = np.sqrt(2 * sg[:, None] * sg[None] / s2) * np.exp(-D ** 2 / s2); np.fill_diagonal(W, 0)
    q = W.sum(1); H = W / np.outer(q, q); d = H.sum(1); w, v = np.linalg.eigh(H / np.sqrt(np.outer(d, d))); o = np.argsort(-w)[1:1 + min(ncomp, n - 2)]; return (v[:, o] / np.sqrt(d)[:, None]).astype(np.float32)
def scslide(Z, sidx, ns, n_land=5000, k=5, ncomp=10, seed=0):
    """The unsupervised form (u-scSLIDE): landmarks, cell-to-landmark links in PC space, chi-square residuals of the samples x
    landmarks table, diffusion components of the samples. Returns (samples x ncomp, number of landmarks)."""
    land = landmarks(Z, n_land, seed=seed); return diffmap(chisq(landmark_counts(np.asarray(Z, np.float32), land, sidx, ns, k)), ncomp), len(land)
def fp_scslide_pls(E, Z, sidx, y, groups, ncomp_pls=10, ncomp=10, n_land=5000, k=5, max_fit=40000, seed=0):
    """The supervised form as a method for spr.protocol.evaluate. E: cells x genes (log-normalised variable genes), Z: the same
    cells' PCs. Inside each fold a partial-least-squares model of the sample's label (repeated over its cells) on the genes is
    fitted on cells of the TRAINING samples only; all cells are projected on its components; cell-to-landmark links are found in
    the joint space of the PCs and the PLS components (each L2-normalised per cell, equal weights); then residuals and diffusion
    components as in the unsupervised form, and the benchmark's standard classifier trained on the training samples."""
    from sklearn.cross_decomposition import PLSRegression
    from . import protocol as PR
    y = np.asarray(y).astype(int); ns = len(y); l2 = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12); Zn = l2(np.asarray(Z, np.float32)); land = landmarks(Z, n_land, seed=seed)
    def f(tr, te, r, kf):
        rng = np.random.default_rng(1000 * r + kf); cap = max(1, max_fit // len(tr)); fit = np.sort(np.concatenate([ix if len(ix) <= cap else rng.choice(ix, cap, replace=False) for ix in (np.flatnonzero(sidx == s) for s in tr)]))
        pls = PLSRegression(n_components=min(ncomp_pls, len(fit) - 1, E.shape[1])).fit(E[fit].astype(np.float32), y[sidx[fit]].astype(np.float64))
        T = np.vstack([pls.transform(E[a:a + 20000].astype(np.float32)) for a in range(0, len(E), 20000)]).astype(np.float32); X = np.hstack([Zn, l2(T)]) * np.float32(np.sqrt(0.5))
        B = diffmap(chisq(landmark_counts(X, land, sidx, ns, k)), ncomp); return PR.fp_blocks([('scslide_pls', B)], y, groups)(tr, te, r, kf)
    return f

# ---------------- 3. scITD-like ----------------
def varimax(L, eps=1e-15, it=1000):
    """Rotation matrix of the varimax criterion with Kaiser normalisation (the algorithm of R's stats::varimax)."""
    sc = np.sqrt((L ** 2).sum(1)); sc[sc == 0] = 1; x = L / sc[:, None]; p, k = x.shape; R = np.eye(k); d = 0.0
    for _ in range(it):
        z = x @ R; u, s, vt = np.linalg.svd(x.T @ (z ** 3 - z * ((z ** 2).sum(0) / p)[None])); R = u @ vt; dp, d = d, s.sum()
        if d < dp * (1 + eps): break
    return R
def _top_left(M, r):
    """Leading r left singular vectors of M, from the smaller Gram matrix."""
    if M.shape[0] <= M.shape[1]: w, v = np.linalg.eigh(M @ M.T); return v[:, ::-1][:, :r]
    w, v = np.linalg.eigh(M.T @ M); v = v[:, ::-1][:, :r]; w = np.sqrt(np.maximum(w[::-1][:r], 1e-300)); return (M @ v) / w[None]
def tucker2(T, r1, r2, max_iter=25, tol=1e-5):
    """Tucker decomposition of a 3-way array with the third mode at full rank (as scITD sets it), by higher-order orthogonal
    iteration from a truncated higher-order SVD. Returns the orthonormal factor matrices of modes 1 and 2."""
    n, g, k = T.shape; U1 = _top_left(T.reshape(n, -1), r1); U2 = _top_left(T.transpose(1, 0, 2).reshape(g, -1), r2); tot = np.linalg.norm(T); prev = None
    for _ in range(max_iter):
        U1 = _top_left(np.einsum('igk,gb->ibk', T, U2).reshape(n, -1), r1); W = np.einsum('igk,ia->gak', T, U1); U2 = _top_left(W.reshape(g, -1), r2)
        fit = np.linalg.norm(np.einsum('gak,gb->abk', W, U2)) / tot
        if prev is not None and abs(fit - prev) < tol: break
        prev = fit
    return U1, U2
def scitd(P, ranks=(10, 20), min_cells=6, frac=0.8, n_var=500, power=0.5, seed=0):
    """Donor scores of a Tucker decomposition of the samples x genes x cell types tensor of pseudobulk expression, after scITD:
    per cell type, counts summed per sample, library-size normalised (x 1e4, log1p); overdispersed genes (variance above a trend
    on the mean; top n_var per cell type; union over cell types); every gene-by-cell-type fibre centred, scaled to unit variance
    across samples and multiplied by its normalised variance to the power 0.5; Tucker with ranks (donor, gene, all cell types);
    'hybrid' rotation (ICA of the gene factors, then varimax of the loadings, applied to the donor scores).
    Returns (samples x donor rank, number of cell types used, number of genes)."""
    from sklearn.decomposition import FastICA
    from .methods import _types, _populated
    import warnings
    c = P.c; lab = np.asarray(_types(P)); ns = P.ns; X = c.X.tocsr(); cnt = np.zeros((ns, int(lab.max()) + 1)); np.add.at(cnt, (c.sidx, lab), 1); use = np.flatnonzero(_populated(cnt, min_cells, frac)); slabs, genes = [], []
    from .data import linear_values; X = linear_values(X, c.meta)                 # declared transform inverted (base 2 or e), raw counts unchanged
    for j in use:
        ix = np.flatnonzero(lab == j); A = sp.csr_matrix((np.ones(len(ix), np.float32), (c.sidx[ix], np.arange(len(ix)))), shape=(ns, len(ix))); pb = np.asarray((A @ X[ix]).todense(), np.float64)
        have = cnt[:, j] >= min_cells; lib = pb.sum(1, keepdims=True); lib[lib == 0] = 1; pb = np.log1p(pb / lib * 1e4); m = pb[have].mean(0); v = pb[have].var(0, ddof=1); g = (v > 1e-12) & (m > 0)
        nv = np.zeros(len(m)); nv[g] = v[g] / np.exp(np.polyval(np.polyfit(np.log(m[g]), np.log(v[g]), 2), np.log(m[g]))); top = np.argsort(-nv)[:n_var]; genes.append(top[nv[top] > 1])
        z = np.where(g, (pb - m) / np.sqrt(np.where(g, v, 1)) * nv ** power, 0); z[~have] = 0; slabs.append(z.astype(np.float32))        # a sample without the cell type sits at the cohort mean
    gu = np.unique(np.concatenate(genes)); T = np.stack([s[:, gu] for s in slabs], 2).astype(np.float64); del slabs; r1 = min(ranks[0], ns - 1); r2 = min(ranks[1], len(gu)); U1, U2 = tucker2(T, r1, r2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); S = FastICA(n_components=r2, algorithm='deflation', whiten='unit-variance', random_state=seed, max_iter=1000).fit_transform(U2)
    S = S / np.maximum(np.linalg.norm(S, axis=0, keepdims=True), 1e-12); core = np.einsum('gak,gb->abk', np.einsum('igk,ia->gak', T, U1), S).reshape(r1, -1); return (U1 @ varimax(core.T)).astype(np.float32), len(use), len(gu)

# ---------------- 4. PRECISE-like ----------------
def boruta(X, y, w=None, rounds=20, alpha=0.02, trees=100, depth=5, seed=0):
    """Boruta feature selection with a random forest: in every round each still-undecided or confirmed feature gets a shadow (its
    values permuted over the rows), a forest is fitted on features and shadows, and a feature scores a hit when its importance
    exceeds the largest shadow importance. Hits are tested against Binomial(round, 1/2) (false-discovery rate over features, then
    Bonferroni over rounds, as in the boruta_py package): significantly many hits confirm a feature, significantly few reject it
    and remove it from later rounds. Returns status per feature (1 confirmed, 0 undecided, -1 rejected)."""
    from sklearn.ensemble import RandomForestClassifier
    from scipy.stats import binom
    rng = np.random.default_rng(seed); p = X.shape[1]; hits = np.zeros(p, int); st = np.zeros(p, int); st[X.std(0) < 1e-12] = -1
    def bh(pv):
        o = np.argsort(pv); q = pv[o] * len(pv) / np.arange(1, len(pv) + 1); q = np.minimum.accumulate(q[::-1])[::-1]; out = np.zeros(len(pv), bool); out[o] = q <= alpha; return out
    for t in range(1, rounds + 1):
        act = np.flatnonzero(st >= 0)
        if not len(act) or not (st == 0).any(): break
        Xa = X[:, act]; imp = RandomForestClassifier(trees, max_depth=depth, n_jobs=NT, random_state=int(rng.integers(1 << 30))).fit(np.hstack([Xa, rng.permuted(Xa, axis=0)]), y, sample_weight=w).feature_importances_
        hits[act] += imp[:len(act)] > imp[len(act):].max(); ten = np.flatnonzero(st == 0); pc = binom.sf(hits[ten] - 1, t, 0.5); pr = binom.cdf(hits[ten], t, 0.5)
        st[ten[bh(pc) & (pc <= alpha / t)]] = 1; st[ten[bh(pr) & (pr <= alpha / t) & (st[ten] == 0)]] = -1
    return st
def precise_oof(E, sidx, y, F, select=True, boruta_cells=10000, lr=0.2, depth=7, iters=100, verbose=False):
    """Out-of-fold sample scores (repeats x samples). E: cells x genes, sidx: sample of each cell, F: test fold of every sample per
    repeat. Per fold, on cells of the training samples only: genes are chosen by Boruta (on at most boruta_cells cells, the same
    number from every training sample), then gradient-boosted trees are trained on all training cells with each cell labelled
    by its sample's label and the positive class weighted by (negative cells / positive cells). The score of a test sample is
    the share of its cells predicted positive."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    y = np.asarray(y).astype(int); n = len(y); ncell = np.bincount(sidx, minlength=n); P = np.zeros((len(F), n), np.float32); yc = y[sidx]; nsel = []
    for r in range(len(F)):
        for k in np.unique(F[r]):
            trs = np.flatnonzero(F[r] != k); tes = F[r] == k; seed = 1000 * r + int(k); rng = np.random.default_rng(seed); ctr = np.flatnonzero(np.isin(sidx, trs)); cte = np.flatnonzero(tes[sidx])
            spw = max((yc[ctr] == 0).sum(), 1) / max((yc[ctr] == 1).sum(), 1); wt = lambda ix: np.where(yc[ix] == 1, spw, 1.0); cols = np.arange(E.shape[1])
            if select:
                cap = max(1, boruta_cells // len(trs)); sub = np.sort(np.concatenate([ix if len(ix) <= cap else rng.choice(ix, cap, replace=False) for ix in (np.flatnonzero(sidx == s) for s in trs)]))
                st = boruta(E[sub].astype(np.float32), yc[sub], wt(sub), seed=seed); cols = np.flatnonzero(st == 1) if (st == 1).any() else np.flatnonzero(st == 0) if (st == 0).any() else cols
            nsel.append(len(cols)); m = HistGradientBoostingClassifier(learning_rate=lr, max_iter=iters, max_depth=depth, max_leaf_nodes=None, min_samples_leaf=5, l2_regularization=1.0, early_stopping=False, random_state=seed)
            m.fit(E[ctr][:, cols].astype(np.float32), yc[ctr], sample_weight=wt(ctr)); pred = m.predict(E[cte][:, cols].astype(np.float32)).astype(np.float64)
            sc = np.bincount(sidx[cte], weights=pred, minlength=n) / np.maximum(ncell, 1); P[r, tes] = sc[tes]
            if verbose: print(f'  precise repeat {r} fold {k}: {len(cols)} genes', flush=True)
    precise_oof.last_genes = nsel; return P
