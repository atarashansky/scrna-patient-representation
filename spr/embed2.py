"""Two learned, label-free cell embeddings used as baselines: parametric MiCS + LMC and parametric UMAP. Both are small networks
trained on the cohort's cells (principal components as input) and then applied to every cell; the patient representation is
the mean embedding (whole sample, and per cell type for late fusion), exactly as for the PCA and foundation-model baselines.

pMiCS + LMC is re-implemented from the maintainer's earlier implementation for imaging data:
the same network family (linear - batch norm - GELU - residual blocks), the same loss: minus the Pearson correlation, per cell,
between its distances to a fixed set of reference cells in the embedding and in the input space, scaled by beta / |correlation|,
plus the mean cross-entropy of linear heads that predict k-means labels at several resolutions from the embedding (temperature 10).
Departures: no spatial sampling (cells have no image grid; cells and reference cells are drawn at random), width 512, AdamW.
Parametric UMAP follows Sainburg et al. 2021: fuzzy k-nearest-neighbour graph (k = 15), cross-entropy with negative sampling
(5 per edge), a = 1.577, b = 0.895 (min_dist 0.1); my own compact implementation."""
import numpy as np, torch, torch.nn as nn
from sklearn.cluster import MiniBatchKMeans
class Res(nn.Module):
    def __init__(s, d): super().__init__(); s.l = nn.Sequential(nn.Linear(d, d), nn.BatchNorm1d(d), nn.GELU())
    def forward(s, x): return x + s.l(x)
def net(d_in, d_out, w=512): return nn.Sequential(nn.Linear(d_in, w), nn.BatchNorm1d(w), nn.GELU(), Res(w), nn.BatchNorm1d(w), nn.GELU(), Res(w), nn.Linear(w, d_out))
def _corr(a, b): a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True); return ((a / a.norm(dim=1, keepdim=True)) * (b / b.norm(dim=1, keepdim=True))).sum(1).mean()
def _apply(m, Z, dev):
    m.eval(); out = []
    with torch.no_grad():
        for a in range(0, len(Z), 65536): out.append(m(torch.from_numpy(Z[a:a + 65536]).to(dev)).cpu().numpy())
    return np.concatenate(out)
def pmics(Z, d=8, n_ref=500, n_train=60000, ks=(4, 8, 16, 32), epochs=40, beta=5.0, temp=10.0, seed=0):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; r = np.random.default_rng(seed); torch.manual_seed(seed); Z = np.asarray(Z, np.float32); ix = r.choice(len(Z), min(n_train, len(Z)), replace=False); X = torch.from_numpy(Z[ix]).to(dev)
    ref = torch.from_numpy(r.choice(len(ix), min(n_ref, len(ix)), replace=False)).to(dev); hd = torch.cdist(X, X[ref]); labs = [torch.from_numpy(MiniBatchKMeans(k, random_state=seed, n_init=3, batch_size=4096).fit_predict(Z[ix]).astype(np.int64)).to(dev) for k in ks]
    m = net(Z.shape[1], d).to(dev); heads = nn.ModuleList([nn.Linear(d, k) for k in ks]).to(dev); opt = torch.optim.AdamW(list(m.parameters()) + list(heads.parameters()), 1e-3); last = 0.0
    for e in range(epochs):
        m.train(); o = torch.randperm(len(ix), device=dev)
        for a in range(0, len(o) - 1, 4096):
            b = o[a:a + 4096]; m.eval(); er = m(X[ref]); m.train(); eb = m(X[b]); c = -_corr(torch.cdist(eb, er), hd[b]); al = max(-float(c), 1e-6)       # reference cells embedded with running statistics
            l = sum(nn.functional.cross_entropy(h(eb) / temp, lb[b]) for h, lb in zip(heads, labs)) / len(ks) + c * beta / al; opt.zero_grad(); l.backward(); opt.step(); last = -float(c)
    return _apply(m, Z, dev), last
def _fuzzy(Zs, k=15):
    from sklearn.neighbors import NearestNeighbors
    D, I = NearestNeighbors(n_neighbors=k + 1).fit(Zs).kneighbors(Zs); D, I = D[:, 1:], I[:, 1:]; rho = D[:, 0:1]; lo = np.zeros((len(D), 1)); hi = np.full((len(D), 1), 1e3); t = np.log2(k)
    for _ in range(40): s = (lo + hi) / 2; v = np.exp(-np.maximum(D - rho, 0) / s).sum(1, keepdims=True); hi = np.where(v > t, s, hi); lo = np.where(v > t, lo, s)
    W = np.exp(-np.maximum(D - rho, 0) / ((lo + hi) / 2)); return np.repeat(np.arange(len(D)), k), I.ravel(), W.ravel()
def pumap(Z, d=8, n_train=60000, epochs=12, neg=5, a=1.577, b=0.895, seed=0):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; r = np.random.default_rng(seed); torch.manual_seed(seed); Z = np.asarray(Z, np.float32); ix = r.choice(len(Z), min(n_train, len(Z)), replace=False); i, j, w = _fuzzy(Z[ix])
    X = torch.from_numpy(Z[ix]).to(dev); m = net(Z.shape[1], d).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3); p = torch.from_numpy(w / w.sum()).to(dev); ti, tj = torch.from_numpy(i).to(dev), torch.from_numpy(j).to(dev); n_e = len(i)
    q = lambda x, y: 1.0 / (1.0 + a * ((x - y) ** 2).sum(-1).clamp(min=1e-12) ** b); m.train()
    for e in range(epochs):
        for _ in range(n_e // 4096 // 4):                                   # edges drawn in proportion to their weight
            s = torch.multinomial(p, 4096, replacement=True); ei, ej = m(X[ti[s]]), m(X[tj[s]]); en = m(X[torch.randint(0, len(ix), (4096 * neg,), device=dev)])
            l = -torch.log(q(ei, ej).clamp(min=1e-6)).mean() - torch.log((1 - q(ei.repeat(neg, 1), en)).clamp(min=1e-6)).mean() * neg; opt.zero_grad(); l.backward(); opt.step()
    return _apply(m, Z, dev)
def blocks(E, sidx, lab, ns, tag, min_cells=5):
    """Whole-sample mean and one block per populated cell type (cohort mean where a sample has too few cells of the type)."""
    out = {}; n = np.bincount(sidx, minlength=ns); S = np.zeros((ns, E.shape[1])); np.add.at(S, sidx, E); out[f'{tag}_mean.{tag}_mean'] = (S / np.maximum(n, 1)[:, None]).astype(np.float32)
    for t in range(int(lab.max()) + 1):
        k = lab == t; c = np.bincount(sidx[k], minlength=ns)
        if (c >= min_cells).mean() < 0.8: continue
        M = np.zeros((ns, E.shape[1])); np.add.at(M, sidx[k], E[k]); g = M.sum(0) / max(c.sum(), 1); out[f'{tag}_ctf.t{t}'] = np.where(c[:, None] >= min_cells, M / np.maximum(c, 1)[:, None], g[None]).astype(np.float32)
    return out
