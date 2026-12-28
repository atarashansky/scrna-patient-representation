"""Multiple-instance learning baselines: a patient is a bag of cells, the network is trained end to end on the outcome.
Instance features are the cohort's 30 principal components (the same space the other methods start from), standardised on the
training cells. Five standard models, all with a two-layer instance encoder (30 -> 64 -> 64, ReLU, dropout 0.25):
  mil_mean   mean pooling (DeepSets, Zaheer et al. 2017)          mil_max    max pooling
  mil_abmil  attention pooling (Ilse et al. 2018)                 mil_gated  gated attention pooling (Ilse et al. 2018)
  mil_trans  class token + one self-attention layer (4 heads) over the encoded cells
One fixed recipe for every cohort, set before any run and not tuned: AdamW, learning rate 1e-3, weight decay 1e-2, 60 epochs,
16 patients per step, 256 cells drawn per patient per step, class-balanced loss, no early stopping (so no inner validation split).
A test patient's score is the mean logit over 4 draws of up to 1,024 cells. Same folds and pooled-score AUROC as spr.evaluate."""
import os, numpy as np, torch, torch.nn as nn
torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))   # small models: more threads only add overhead
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
KINDS = ('mil_mean', 'mil_max', 'mil_abmil', 'mil_gated', 'mil_trans')
class Net(nn.Module):
    def __init__(s, d, kind, h=64):
        super().__init__(); s.kind = kind; s.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.25), nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.25)); s.out = nn.Linear(h, 1)
        if kind == 'mil_abmil': s.att = nn.Sequential(nn.Linear(h, 32), nn.Tanh(), nn.Linear(32, 1))
        if kind == 'mil_gated': s.av = nn.Linear(h, 32); s.au = nn.Linear(h, 32); s.aw = nn.Linear(32, 1)
        if kind == 'mil_trans': s.cls = nn.Parameter(torch.zeros(1, 1, h)); s.tr = nn.TransformerEncoderLayer(h, 4, 2 * h, dropout=0.25, batch_first=True, norm_first=True)
    def forward(s, x):                               # x: (patients, cells, d)
        h = s.enc(x)
        if s.kind == 'mil_mean': z = h.mean(1)
        elif s.kind == 'mil_max': z = h.max(1).values
        elif s.kind == 'mil_abmil': z = (torch.softmax(s.att(h), 1) * h).sum(1)
        elif s.kind == 'mil_gated': z = (torch.softmax(s.aw(torch.tanh(s.av(h)) * torch.sigmoid(s.au(h))), 1) * h).sum(1)
        else: z = s.tr(torch.cat([s.cls.expand(len(h), -1, -1), h], 1))[:, 0]
        return s.out(z).squeeze(-1)
def _draw(Z, cells, ids, n, r): return torch.from_numpy(np.stack([Z[r.choice(cells[i], n, replace=len(cells[i]) < n)] for i in ids]))
def _folds(F, rep, folds, seed, y, groups):
    """Train/test rows of each fold: from the shared split file when F is given, otherwise drawn here."""
    if F is not None: return [(np.flatnonzero(F[rep] != k), np.flatnonzero(F[rep] == k)) for k in np.unique(F[rep])]
    return list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed + rep).split(np.zeros(len(y)), y, groups))
def cv_auc_mil(Z, sidx, y, groups, kind, repeats=10, folds=5, seed=0, epochs=60, bag=256, batch=16, F=None):
    y = np.asarray(y); groups = np.asarray(groups); Z = np.asarray(Z, np.float32); cells = [np.flatnonzero(sidx == i) for i in range(len(y))]; out = []
    folds = min(folds, np.bincount(np.unique(np.c_[groups, y], axis=0)[:, 1]).min())
    oofs = []; repeats = min(repeats, len(F)) if F is not None else repeats
    for rep in range(repeats):
        p = np.zeros(len(y))
        for f, (tr, te) in enumerate(_folds(F, rep, folds, seed, y, groups)):
            r = np.random.default_rng(1000 * rep + f); torch.manual_seed(1000 * rep + f); c = np.concatenate([cells[i] for i in tr]); mu = Z[c].mean(0); sd = Z[c].std(0) + 1e-6; Zs = (Z - mu) / sd
            dev = 'cuda' if (kind == 'mil_trans' and torch.cuda.is_available()) else 'cpu'; m = Net(Z.shape[1], kind).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); pw = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32)
            m.train()
            for e in range(epochs):
                o = r.permutation(tr)
                for a in range(0, len(o), batch):
                    b = o[a:a + batch]; loss = nn.functional.binary_cross_entropy_with_logits(m(_draw(Zs, cells, b, bag, r).to(dev)), torch.from_numpy(y[b].astype(np.float32)).to(dev), pos_weight=pw.to(dev)); opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                for i in te: n = min(1024, len(cells[i])); p[i] = float(np.mean([m(_draw(Zs, cells, [i], n, r).to(dev)).item() for _ in range(4)]))
        out.append(roc_auc_score(y, p)); oofs.append(p.copy())
    return (np.array(out), np.array(oofs)) if F is not None else np.array(out)
