"""Patient-level methods published for single-cell data, re-implemented from the papers / official code as described in
docs/mil_methods.md, on the cohort's 30 principal components. Same folds and pooled-score AUROC as the other baselines.
Our harness has no inner validation split for network training, so every model uses one fixed recipe; departures from the
published settings are listed per method.
  sc_hier_cta / sc_hier_ha  Hier-MIL (Do & Lahdesmaki 2025). Linear(d, 32)-ReLU; cells are pooled within each cell type by the mean
        (CTA) or by attention (HA); the cell types are then pooled by attention; linear output. 100 epochs, learning rate 1e-3,
        weight decay 1e-3 (their defaults). Departures: no hyperparameter search; 512 cells drawn per patient per step.
  sc_scrat    ScRAT (Mao et al. 2024, following the official code): Linear(d, 128), one post-norm transformer block (8 heads, width 256,
        dropout 0.3), mean pooling, MLP head, one logit. Training only on 300 mixed pseudo-patients: two patients of opposite outcome,
        lambda ~ Beta(0.5, 0.5), cells mixed within cell type, soft label. Crops of 500 cells; test = mean probability of 50 crops.
        Adam 3e-3, weight decay 1e-4, 100 epochs, step decay. Departures: pseudo-patients of 1,000 cells (10,000 in the code), 5 fresh
        crops per pseudo-patient per epoch (20 fixed), no early stopping, patients with fewer than 500 cells are kept.
  sc_cloudpred  CloudPred (He et al. 2022): diagonal Gaussian mixture on the training cells; patient = mean responsibility per
        component; degree-2 polynomial without cross terms; then everything is fine-tuned end to end. Departures: 15 components (the
        paper chooses among 5-25 on validation data), Adam for stage 1 in place of their learning-rate sweep, 100 fine-tuning passes.
GloScope (Wang et al. 2024) is an unsupervised patient-patient divergence and lives in spr.methods as `gloscope`."""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
KINDS = ('sc_hier_cta', 'sc_hier_ha', 'sc_scrat', 'sc_cloudpred')
class Hier(nn.Module):
    def __init__(s, d, T, ha): super().__init__(); s.T = T; s.ha = ha; s.enc = nn.Sequential(nn.Linear(d, 32), nn.ReLU()); s.cell = nn.Linear(32, 1); s.typ = nn.Linear(32, 1); s.out = nn.Linear(32, 1)
    def forward(s, x, t):                              # x (B, n, d), t (B, n) cell-type index
        h = s.enc(x); M = F.one_hot(t, s.T).float()                                         # (B, n, T)
        if s.ha: a = s.cell(h); w = torch.exp(a - a.max(1, keepdim=True).values) * M; w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
        else: w = M / M.sum(1, keepdim=True).clamp_min(1)
        v = torch.einsum('bnt,bnh->bth', w, h); sc = s.typ(v).squeeze(-1).masked_fill(M.sum(1) == 0, -1e9); return s.out((torch.softmax(sc, 1).unsqueeze(-1) * v).sum(1)).squeeze(-1)
class Scrat(nn.Module):
    def __init__(s, d):
        super().__init__(); s.inp = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 128)); s.tr = nn.TransformerEncoderLayer(128, 8, 256, dropout=0.3, batch_first=True)
        s.head = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))
    def forward(s, x): return s.head(s.tr(s.inp(x)).mean(1)).squeeze(-1)
class Cloud(nn.Module):
    def __init__(s, g):
        super().__init__(); s.mu = nn.Parameter(torch.tensor(g.means_, dtype=torch.float32)); s.liv = nn.Parameter(torch.tensor(-np.log(g.covariances_), dtype=torch.float32)); s.lw = nn.Parameter(torch.tensor(np.log(g.weights_), dtype=torch.float32))
        K = len(g.weights_); s.a1 = nn.Parameter(torch.zeros(K)); s.a2 = nn.Parameter(torch.zeros(K)); s.c = nn.Parameter(torch.zeros(1))
    def feat(s, x): lp = -0.5 * (((x.unsqueeze(-2) - s.mu) ** 2) * s.liv.exp()).sum(-1) + 0.5 * s.liv.sum(-1) + torch.log_softmax(s.lw, 0); return torch.softmax(lp, -1).mean(-2)
    def forward(s, x): f = s.feat(x); return (f * s.a1 + f * f * s.a2).sum(-1) + s.c
def _draw_idx(cells, i, n, r): return r.choice(cells[i], n, replace=len(cells[i]) < n)
def _mix(Zs, lab, cells, ya, yb, T, r, n=1000):
    """One ScRAT pseudo-patient: cells mixed within cell type between a patient of each outcome; returns (cells x d, soft label)."""
    a, b = r.choice(ya), r.choice(yb); lam = r.beta(0.5, 0.5); out = []
    ca, cb = cells[a], cells[b]; la, lb = lab[ca], lab[cb]; sa = np.bincount(la, minlength=T) / len(ca); sb = np.bincount(lb, minlength=T) / len(cb)
    for t in np.flatnonzero(sa + sb):
        k = int(round(n * (lam * sa[t] + (1 - lam) * sb[t])))
        if k == 0: continue
        xa = Zs[r.choice(ca[la == t], k)] if sa[t] > 0 else r.normal(0, 1e-5 ** 0.5, (k, Zs.shape[1])).astype(np.float32); xb = Zs[r.choice(cb[lb == t], k)] if sb[t] > 0 else r.normal(0, 1e-5 ** 0.5, (k, Zs.shape[1])).astype(np.float32)
        out.append(lam * xa + (1 - lam) * xb)
    return np.concatenate(out).astype(np.float32), lam                                    # label 1 = patient a's class (positives)
def _folds(F, rep, folds, seed, y, groups):
    """Train/test rows of each fold: from the shared split file when F is given, otherwise drawn here."""
    if F is not None: return [(np.flatnonzero(F[rep] != k), np.flatnonzero(F[rep] == k)) for k in np.unique(F[rep])]
    return list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed + rep).split(np.zeros(len(y)), y, groups))
def cv_auc_mil3(Z, sidx, lab, y, groups, kind, repeats=10, folds=5, seed=0, splits=None):
    y = np.asarray(y); groups = np.asarray(groups); Z = np.asarray(Z, np.float32); lab = np.asarray(lab); T = int(lab.max()) + 1; cells = [np.flatnonzero(sidx == i) for i in range(len(y))]; out = []
    folds = min(folds, np.bincount(np.unique(np.c_[groups, y], axis=0)[:, 1]).min()); dev = 'cuda' if (kind == 'sc_scrat' and torch.cuda.is_available()) else 'cpu'
    oofs = []; repeats = min(repeats, len(splits)) if splits is not None else repeats
    for rep in range(repeats):
        p = np.zeros(len(y))
        for f, (tr, te) in enumerate(_folds(splits, rep, folds, seed, y, groups)):
            r = np.random.default_rng(1000 * rep + f); torch.manual_seed(1000 * rep + f); c = np.concatenate([cells[i] for i in tr]); Zs = (Z - Z[c].mean(0)) / (Z[c].std(0) + 1e-6)
            yt = torch.from_numpy(y.astype(np.float32)); pw = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32)
            if kind.startswith('sc_hier'):
                m = Hier(Z.shape[1], T, kind.endswith('ha')); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
                def batch(ids, n): ix = np.stack([_draw_idx(cells, i, n, r) for i in ids]); return torch.from_numpy(Zs[ix]), torch.from_numpy(lab[ix].astype(np.int64))
                for e in range(100):
                    o = r.permutation(tr)
                    for a in range(0, len(o), 16): b = o[a:a + 16]; loss = F.binary_cross_entropy_with_logits(m(*batch(b, 512)), yt[b], pos_weight=pw); opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    for i in te: p[i] = float(np.mean([m(*batch([i], max(16, min(2048, len(cells[i]))))).item() for _ in range(4)]))
            elif kind == 'sc_scrat':
                m = Scrat(Z.shape[1]).to(dev); opt = torch.optim.Adam(m.parameters(), 3e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.StepLR(opt, 50, 0.5); pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
                pseudo = [_mix(Zs, lab, cells, pos, neg, T, r) for _ in range(300)]; m.train()
                for e in range(100):
                    X = np.stack([x[r.choice(len(x), 500, replace=len(x) < 500)] for x, _ in pseudo for _ in range(5)]); L = np.repeat([l for _, l in pseudo], 5).astype(np.float32); o = r.permutation(len(X))
                    for a in range(0, len(o), 256): b = o[a:a + 256]; loss = F.binary_cross_entropy_with_logits(m(torch.from_numpy(X[b]).to(dev)), torch.from_numpy(L[b]).to(dev)); opt.zero_grad(); loss.backward(); opt.step()
                    sch.step()
                m.eval()
                with torch.no_grad():
                    for i in te: p[i] = float(torch.sigmoid(m(torch.from_numpy(Zs[np.stack([_draw_idx(cells, i, 500, r) for _ in range(50)])]).to(dev))).mean())
            else:
                g = GaussianMixture(15, covariance_type='diag', random_state=1000 * rep + f, max_iter=50).fit(Zs[r.choice(c, min(len(c), 50000), replace=False)]); m = Cloud(g)
                def bag(i, n=1024): return torch.from_numpy(Zs[_draw_idx(cells, i, min(n, max(len(cells[i]), 16)), r)])
                with torch.no_grad(): Ftr = torch.stack([m.feat(torch.from_numpy(Zs[cells[i]])) for i in tr])
                opt = torch.optim.Adam([m.a1, m.a2, m.c], 0.05)
                for it in range(300): loss = F.binary_cross_entropy_with_logits((Ftr * m.a1 + Ftr * Ftr * m.a2).sum(-1) + m.c, yt[tr], pos_weight=pw); opt.zero_grad(); loss.backward(); opt.step()
                opt = torch.optim.SGD(m.parameters(), 1e-4, momentum=0.9)
                for e in range(100):
                    for i in r.permutation(tr): loss = F.binary_cross_entropy_with_logits(m(bag(i)), yt[i:i + 1], pos_weight=pw); opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    for i in te: p[i] = float(m(torch.from_numpy(Zs[cells[i]])).item())
        assert np.isfinite(p).all(); out.append(roc_auc_score(y, p)); oofs.append(p.copy())
    return (np.array(out), np.array(oofs)) if splits is not None else np.array(out)
