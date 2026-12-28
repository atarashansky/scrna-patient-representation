"""Four later multiple-instance learning models, re-implemented from the papers and adapted from image patches to bags of cells.
Same data, folds, optimiser, epochs, bag size and scoring as spr.mil (one fixed recipe, not tuned); instance encoder 30 -> 64 -> 64.
  mil_clam   CLAM-SB (Lu et al. 2021): gated attention pooling plus an instance-level loss: in each bag the 8 most and 8 least
             attended cells are trained as positive / negative evidence for the bag's own class. Loss 0.7 bag + 0.3 instance.
  mil_dsmil  DSMIL (Li et al. 2021): an instance classifier with max pooling finds the critical cell; every cell is weighted by
             the similarity of its query to the critical cell's; loss and score average the two streams.
  mil_dtfd   DTFD-MIL (Zhang et al. 2022), aggregated-feature variant: each bag is split at random into 4 pseudo-bags; a first
             attention model is trained on the pseudo-bags with the bag's label, a second on the 4 pseudo-bag features.
  mil_acmil  ACMIL (Zhang et al. 2024): 5 attention branches kept different by a similarity penalty, each with its own classifier;
             the bag is pooled with the mean attention; during training the 10 most attended cells are masked with probability 0.6.
Not carried over: anything that uses patch positions, and CLAM's smooth-SVM instance loss (cross-entropy here)."""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
KINDS = ('mil_clam', 'mil_dsmil', 'mil_dtfd', 'mil_acmil'); H = 64
def enc(d): return nn.Sequential(nn.Linear(d, H), nn.ReLU(), nn.Dropout(0.25), nn.Linear(H, H), nn.ReLU(), nn.Dropout(0.25))
class Gated(nn.Module):
    def __init__(s, k=1): super().__init__(); s.v = nn.Linear(H, 32); s.u = nn.Linear(H, 32); s.w = nn.Linear(32, k)
    def forward(s, h): return s.w(torch.tanh(s.v(h)) * torch.sigmoid(s.u(h)))            # (B, n, k) attention logits
def bce(l, y, pw): return F.binary_cross_entropy_with_logits(l, y, pos_weight=pw)
class Clam(nn.Module):
    def __init__(s, d): super().__init__(); s.enc = enc(d); s.att = Gated(); s.out = nn.Linear(H, 1); s.inst = nn.ModuleList([nn.Linear(H, 1), nn.Linear(H, 1)])
    def fwd(s, x): h = s.enc(x); a = s.att(h); return h, a, s.out((torch.softmax(a, 1) * h).sum(1)).squeeze(-1)
    def loss(s, x, y, pw):
        h, a, l = s.fwd(x); k = 8; top = a.squeeze(-1).topk(k, 1).indices; bot = (-a.squeeze(-1)).topk(k, 1).indices; li = 0.0
        for b in range(len(x)):
            hh = torch.cat([h[b, top[b]], h[b, bot[b]]]); li = li + F.binary_cross_entropy_with_logits(s.inst[int(y[b])](hh).squeeze(-1), torch.cat([torch.ones(k, device=h.device), torch.zeros(k, device=h.device)]))
        return 0.7 * bce(l, y, pw) + 0.3 * li / len(x)
    def score(s, x): return s.fwd(x)[2]
class Dsmil(nn.Module):
    def __init__(s, d): super().__init__(); s.enc = enc(d); s.ic = nn.Linear(H, 1); s.q = nn.Linear(H, 32); s.v = nn.Sequential(nn.Dropout(0.25), nn.Linear(H, H)); s.out = nn.Linear(H, 1)
    def fwd(s, x):
        h = s.enc(x); c = s.ic(h).squeeze(-1); m = c.argmax(1); Q = s.q(h); qm = Q[torch.arange(len(x)), m].unsqueeze(1)
        A = torch.softmax((Q * qm).sum(-1) / 32 ** 0.5, 1).unsqueeze(-1); return c.max(1).values, s.out((A * s.v(h)).sum(1)).squeeze(-1)
    def loss(s, x, y, pw): a, b = s.fwd(x); return 0.5 * bce(a, y, pw) + 0.5 * bce(b, y, pw)
    def score(s, x): a, b = s.fwd(x); return 0.5 * (a + b)
class Dtfd(nn.Module):
    def __init__(s, d, m=4): super().__init__(); s.m = m; s.enc = enc(d); s.a1 = Gated(); s.o1 = nn.Linear(H, 1); s.a2 = Gated(); s.o2 = nn.Linear(H, 1)
    def fwd(s, x):
        B, n, _ = x.shape; n = n - n % s.m; h = s.enc(x[:, torch.randperm(n, device=x.device)]).reshape(B * s.m, n // s.m, H); f = (torch.softmax(s.a1(h), 1) * h).sum(1)
        g = f.reshape(B, s.m, H); return s.o1(f).squeeze(-1), s.o2((torch.softmax(s.a2(g), 1) * g).sum(1)).squeeze(-1)
    def loss(s, x, y, pw): a, b = s.fwd(x); return bce(a, y.repeat_interleave(s.m), pw) + bce(b, y, pw)
    def score(s, x): return s.fwd(x)[1]
class Acmil(nn.Module):
    def __init__(s, d, m=5): super().__init__(); s.m = m; s.enc = enc(d); s.att = Gated(m); s.heads = nn.ModuleList([nn.Linear(H, 1) for _ in range(m)]); s.out = nn.Linear(H, 1)
    def fwd(s, x, mask=False):
        h = s.enc(x); a = s.att(h)                                                         # (B, n, m)
        if mask:
            top = a.topk(10, 1).indices; drop = torch.zeros_like(a, dtype=torch.bool).scatter_(1, top, torch.rand(top.shape, device=a.device) < 0.6); a = a.masked_fill(drop, -1e9)
        w = torch.softmax(a, 1); br = torch.stack([s.heads[j]((w[..., j:j + 1] * h).sum(1)).squeeze(-1) for j in range(s.m)], 1); return w, br, s.out((w.mean(-1, keepdim=True) * h).sum(1)).squeeze(-1)
    def loss(s, x, y, pw):
        w, br, l = s.fwd(x, True); wn = F.normalize(w, dim=1); sim = torch.einsum('bni,bnj->bij', wn, wn); div = (sim.sum((1, 2)) - sim.diagonal(dim1=1, dim2=2).sum(1)).mean() / (s.m * (s.m - 1))
        return bce(l, y, pw) + bce(br.reshape(-1), y.repeat_interleave(s.m), pw) + div
    def score(s, x): return s.fwd(x)[2]
MODELS = dict(mil_clam=Clam, mil_dsmil=Dsmil, mil_dtfd=Dtfd, mil_acmil=Acmil)
def _draw(Z, cells, ids, n, r): return torch.from_numpy(np.stack([Z[r.choice(cells[i], n, replace=len(cells[i]) < n)] for i in ids]))
def _folds(F, rep, folds, seed, y, groups):
    """Train/test rows of each fold: from the shared split file when F is given, otherwise drawn here."""
    if F is not None: return [(np.flatnonzero(F[rep] != k), np.flatnonzero(F[rep] == k)) for k in np.unique(F[rep])]
    return list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed + rep).split(np.zeros(len(y)), y, groups))
def cv_auc_mil2(Z, sidx, y, groups, kind, repeats=10, folds=5, seed=0, epochs=60, bag=256, batch=16, F=None):
    y = np.asarray(y); groups = np.asarray(groups); Z = np.asarray(Z, np.float32); cells = [np.flatnonzero(sidx == i) for i in range(len(y))]; out = []
    folds = min(folds, np.bincount(np.unique(np.c_[groups, y], axis=0)[:, 1]).min())
    oofs = []; repeats = min(repeats, len(F)) if F is not None else repeats
    for rep in range(repeats):
        p = np.zeros(len(y))
        for f, (tr, te) in enumerate(_folds(F, rep, folds, seed, y, groups)):
            r = np.random.default_rng(1000 * rep + f); torch.manual_seed(1000 * rep + f); c = np.concatenate([cells[i] for i in tr]); Zs = (Z - Z[c].mean(0)) / (Z[c].std(0) + 1e-6)
            m = MODELS[kind](Z.shape[1]); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); pw = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32); m.train()
            for e in range(epochs):
                o = r.permutation(tr)
                for a in range(0, len(o), batch):
                    b = o[a:a + batch]; loss = m.loss(_draw(Zs, cells, b, bag, r), torch.from_numpy(y[b].astype(np.float32)), pw); opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                for i in te: n = max(16, min(1024, len(cells[i]))); p[i] = float(np.mean([m.score(_draw(Zs, cells, [i], n, r)).item() for _ in range(4)]))
        assert np.isfinite(p).all(); out.append(roc_auc_score(y, p)); oofs.append(p.copy())
    return (np.array(out), np.array(oofs)) if F is not None else np.array(out)
