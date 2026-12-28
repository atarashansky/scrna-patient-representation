"""Cell-level probe trained inside each training fold: every cell inherits its patient's outcome; a small network (one hidden
layer) is trained on the cell embeddings with each patient given equal total weight and the classes balanced; the patient score
is the mean logit of its cells. This is the cheapest way to adapt a frozen embedding to the task per split."""
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(min(4, len(__import__('os').sched_getaffinity(0))))
def cellmlp_oof(E, sidx, y, F, h=128, epochs=8, lr=1e-3, wd=1e-2, batch=1024):
    y = np.asarray(y).astype(int); E = np.asarray(E, np.float32); n = len(y); ncell = np.bincount(sidx, minlength=n); P = np.zeros((len(F), n), np.float32); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    for r in range(len(F)):
        for k in np.unique(F[r]):
            trs = F[r] != k; ctr = np.flatnonzero(trs[sidx]); torch.manual_seed(1000 * r + int(k)); rng = np.random.default_rng(1000 * r + int(k)); mu = E[ctr].mean(0); sd = E[ctr].std(0) + 1e-6
            X = torch.from_numpy((E - mu) / sd).to(dev); yc = torch.from_numpy(y[sidx].astype(np.float32)).to(dev); w = 1.0 / ncell[sidx]; cw = np.where(y[sidx] == 1, 0.5 / max(y[trs].sum(), 1), 0.5 / max((1 - y[trs]).sum(), 1)); w = torch.from_numpy((w * cw).astype(np.float32)).to(dev)
            m = nn.Sequential(nn.Dropout(0.1), nn.Linear(E.shape[1], h), nn.ReLU(), nn.Dropout(0.5), nn.Linear(h, 1)).to(dev); opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=wd); m.train()
            for e in range(epochs):
                o = torch.from_numpy(rng.permutation(ctr)).to(dev)
                for a in range(0, len(o), batch):
                    b = o[a:a + batch]; l = (nn.functional.binary_cross_entropy_with_logits(m(X[b]).squeeze(-1), yc[b], reduction='none') * w[b]).sum() / w[b].sum(); opt.zero_grad(); l.backward(); opt.step()
            m.eval()
            with torch.no_grad(): s = m(X).squeeze(-1).cpu().numpy()
            sc = np.bincount(sidx, weights=s, minlength=n) / np.maximum(ncell, 1); P[r, ~trs] = sc[~trs]
    return P
