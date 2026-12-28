"""Bag models with their hyper-parameters chosen inside each training fold (nested patient-level cross-validation).
Grid: learning rate, weight decay, width and number of epochs. For every outer fold the training patients are split 3 ways;
each configuration is scored by the AUROC of its pooled inner predictions; the best one is refitted on all training patients."""
import numpy as np, torch, torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from .mil import Net, _draw
GRID = [dict(lr=1e-3, wd=1e-2, h=64, ep=60), dict(lr=3e-4, wd=1e-2, h=64, ep=60), dict(lr=1e-3, wd=1e-1, h=64, ep=60), dict(lr=1e-3, wd=1e-2, h=16, ep=60), dict(lr=1e-3, wd=1e-2, h=64, ep=20), dict(lr=1e-3, wd=1e-2, h=128, ep=120)]
AUTO = [dict(kind=k, lr=1e-3, wd=1e-2, h=64, ep=60) for k in ('mil_max', 'mil_mean', 'mil_abmil', 'mil_gated')]   # mil_auto: the pooling rule is the only thing chosen in-fold; every other setting is the untuned default
def _fit_score(Zs, cells, y, tr, te, kind, hp, seed, bag=256, batch=16):
    r = np.random.default_rng(seed); torch.manual_seed(seed); m = Net(Zs.shape[1], hp.get('kind', kind), hp['h']); opt = torch.optim.AdamW(m.parameters(), hp['lr'], weight_decay=hp['wd']); pw = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32); m.train()
    for e in range(hp['ep']):
        o = r.permutation(tr)
        for a in range(0, len(o), batch): b = o[a:a + batch]; l = nn.functional.binary_cross_entropy_with_logits(m(_draw(Zs, cells, b, bag, r)), torch.from_numpy(y[b].astype(np.float32)), pos_weight=pw); opt.zero_grad(); l.backward(); opt.step()
    m.eval()
    with torch.no_grad(): return np.array([np.mean([m(_draw(Zs, cells, [i], min(1024, max(len(cells[i]), 16)), r)).item() for _ in range(4)]) for i in te])
def tuned_oof(Z, sidx, y, groups, kind, F, grid=GRID):
    y = np.asarray(y).astype(int); groups = np.asarray(groups); Z = np.asarray(Z, np.float32); n = len(y); cells = [np.flatnonzero(sidx == i) for i in range(n)]; P = np.zeros((len(F), n), np.float32); picks = []
    for r in range(len(F)):
        for k in np.unique(F[r]):
            tr = np.flatnonzero(F[r] != k); te = np.flatnonzero(F[r] == k); c = np.concatenate([cells[i] for i in tr]); Zs = (Z - Z[c].mean(0)) / (Z[c].std(0) + 1e-6); seed = 1000 * r + int(k); best, bh = -1, 0
            if len(np.unique(groups[tr])) >= 6 and min(np.bincount(y[tr])) >= 3:
                inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=r).split(tr, y[tr], groups[tr]))
                if all(len(np.unique(y[tr][a])) == 2 for a, _ in inner):
                    for j, hp in enumerate(grid):
                        p = np.zeros(len(tr))
                        for q, (a, b) in enumerate(inner): p[b] = _fit_score(Zs, cells, y, tr[a], tr[b], kind, hp, seed + 7 * q + 1)
                        s = roc_auc_score(y[tr], p)
                        if s > best + 1e-9: best, bh = s, j
            picks.append(bh); P[r, te] = _fit_score(Zs, cells, y, tr, te, kind, grid[bh], seed)
    print('   configurations chosen:', np.bincount(picks, minlength=len(grid)).tolist(), flush=True); return P
