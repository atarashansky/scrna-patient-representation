"""More bag-of-cells baselines, re-implemented from the papers / official code (read 2026-12-26; nothing copied) on the cohort's
principal components. Same call as spr.mil3: cv_auc_mil4(Z, sidx, lab, y, groups, kind, splits=F) -> (AUROC per repeat, out-of-fold
scores). Same folds, seeds (1000 * repeat + fold), standardisation on the training cells and pooled-score AUROC as spr.mil / spr.mil3.
Nothing is fitted on test patients; no network uses a validation split, so every model has ONE fixed recipe (no early stopping, final
epoch kept). Unless a method says otherwise the recipe is spr.mil's: encoder d -> 64 -> 64 (ReLU, dropout 0.25), AdamW 1e-3, weight
decay 1e-2, 60 epochs, 16 patients per step, 256 cells drawn per patient per step, class-balanced loss, test score = mean logit over
4 draws of up to 1,024 cells.

Cell-type-aware models (ours, not from a paper; `lab` is the cell-type or cluster index of each cell)
  mil_ctatt   attention within each cell type, then attention across cell types. Differences from Hier-MIL HA (sc_hier_ha): the
              cell-level attention is the two-layer tanh attention of ABMIL and is conditioned on the cell type (a learned type
              vector is added before the tanh; HA uses one linear scorer shared by all types); a learned type-identity vector is added
              to every pooled type vector, so the second attention knows which type it is looking at (HA's is blind to identity);
              a missing type is represented by a learned vector that takes part in the second attention (HA masks it out); the
              encoder is spr.mil's (HA: Linear(d, 32)-ReLU).
  mil_ctcat   the same per-type pooling, but the type vectors are concatenated and read by one linear layer.
  mil_abmil_comp  ABMIL bag embedding concatenated with the centred-log-ratio cell-type proportions of the patient (all of the
              patient's cells, pseudocount 0.5 per type, standardised on the training patients), linear output.
Published methods
  sc_protocell / sc_protocell_noct  ProtoCell4P (Xiong, Bekiranov, Zhang 2023), following src/model.py, config.py and run.sh:
              encoder d-128-128-32 (LeakyReLU), mirrored decoder, importance network d-128-128-(prototypes x 2) with sigmoid,
              8 prototypes; cell logit = sum_k importance_k / (||z - p_k||^2 + 0.5); patient logit = mean over cells.
              50 pretraining epochs (Adam 1e-2): reconstruction + cell-to-prototype + prototype-to-cell (30% random masking) +
              prototype separation hinge (d_min 1) + cell-type cross-entropy; then 75 epochs (Adam 1e-4) of patient cross-entropy +
              cell-type cross-entropy; 8 sub-bags per patient per epoch, 32 sub-bags per step. `_noct` drops both cell-type terms.
              Departures: input is PCs, not normalised counts, so the decoder's final ReLU is removed; sub-bags are 256 cells
              (theirs: a fifth of the mean bag); final epoch, not the best validation epoch; class-balanced patient loss.
  sc_scmild   scMILD (Jeong, Choi, Kim 2025), simplified. Stage 1: autoencoder on the training cells (25 epochs, Adam 1e-3, batches
              of 128 cells). Stage 2: frozen encoder -> Linear-Tanh-Linear-Tanh-Linear (64); teacher = attention MIL + 3-layer tanh
              head, two logits; every 3rd epoch a student cell classifier is trained on pseudo-labels (teacher attention score,
              min-max normalised over the last teacher epoch, 0 for cells of negative patients; weights 0.3 / 0.7) plus the
              orthogonal projection loss (weight 0.5, gamma 0.5; groups from a 2-component 1-D Gaussian mixture on the pseudo-labels
              of cells from positive patients). Three Adam optimisers, 1e-3. Departures: a plain mean-squared-error autoencoder
              d-64-32 on PCs replaces the negative-binomial variational autoencoder on 2,000 genes (2000-512-256-128-128); at most
              200 autoencoder steps per epoch; 60 epochs without early stopping (theirs: up to 500, patience 15 on validation
              data); the student sees the cells of the drawn bags in chunks of 256.
  mil_mixmil  MixMIL (Engelmann et al. 2024), following mixmil/model.py: logit = alpha + b * standardise(sum_i softmax(x_i' beta_u)
              x_i' beta_z / b), b = rms(beta_z); Gaussian priors with learned variances; full-covariance Gaussian posterior over
              (beta_u, beta_z); loss = - Bernoulli log-likelihood (8 posterior samples) + KL / number of training patients; Adam
              1e-3, 64 patients per step; prediction with the posterior mean. Departures: the posterior is initialised from an L2
              logistic regression (C = 1) on mean-pooled training bags, mapped back to the instance scale (theirs: a Bayesian
              mixed model from statsmodels, or LogisticRegressionCV); 2,000 optimisation steps (theirs: 2,000 epochs, the same
              thing when the training patients fit in one step); 256 cells drawn per patient per step in training; the
              standardisation of the bag effect at prediction uses the training patients, computed on all their cells.
  mil_abmil_recipe / mil_abmil_recipe_sel  RECIPE (Dasdelen et al. 2026), `augment` scenario of the official code, on spr.mil's
              ABMIL: a 50-component diagonal Gaussian mixture on the training cells; per class, mean and standard deviation over
              patients of the number of cells in each component; a synthetic patient draws a count per component from that normal
              (truncated to an integer, floored at 0) and resamples that many real cells of the class from the component; 23
              synthetic patients per class (their default) are added to the real training patients. `_sel` adds their filter:
              an ABMIL trained on the real patients scores the synthetic ones with 20 dropout passes and the 25% with the highest
              standard deviation of the predicted probability are kept. Departures: the mixture is fitted on at most 50,000
              training cells; without `_sel` no filter is applied; `_sel` uses one setting of their grid (three uncertainty
              measures x two strategies x seven percentages), fixed here and not tuned; the cells are PCs, not scVI embeddings.
  mil_abmil_aem  AEM (Zhang et al. 2025): ABMIL + 0.1 * (negative attention entropy), as in main.py of the official code (their
              default weight). Departure: constant weight (the abstract's cosine weight annealing is not in the main.py we read).
  sc_cellcnn  CellCnn (Arvaniti & Claassen 2017), following cellCnn/model.py: linear filters -> ReLU -> mean of the top k% of
              cells per filter -> dropout 0.5 -> linear output. One network per pooling percentage (0.01, 1, 5, 20, 100: their
              list); the percentages are ranked by a 3-fold split of the TRAINING patients and the scores (probabilities) of the
              three best, refitted on all training patients, are averaged (theirs: three best of several random configurations
              by validation accuracy). Departures: 8 filters and learning rate 3e-3 fixed (theirs: random in 3-9 and 1e-3-1e-2);
              Adam with weight decay 1e-4 for their L2 penalty; 60 epochs without early stopping; bags of 256 cells (theirs 200).
Not implemented: MIL2Het (needs pretrained gene embeddings and a gene-level graph encoder; its pooling is gated attention, which is
mil_gated)."""
import os, warnings, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
KINDS = ('mil_ctatt', 'mil_ctcat', 'mil_abmil_comp', 'sc_protocell', 'sc_protocell_noct', 'sc_scmild', 'mil_mixmil', 'mil_abmil_recipe', 'mil_abmil_recipe_sel', 'mil_abmil_aem', 'sc_cellcnn')
H = 64
def enc(d): return nn.Sequential(nn.Linear(d, H), nn.ReLU(), nn.Dropout(0.25), nn.Linear(H, H), nn.ReLU(), nn.Dropout(0.25))
def att(): return nn.Sequential(nn.Linear(H, 32), nn.Tanh(), nn.Linear(32, 1))
def bce(l, y, pw): return F.binary_cross_entropy_with_logits(l, y, pos_weight=pw)
# ---- models: loss(x, t, c, y, pw) and score(x, t, c); x (B, n, d) cells, t (B, n) cell types, c (B, T) composition ----
class Abmil(nn.Module):
    """spr.mil's mil_abmil; lam > 0 adds AEM's negative attention entropy; T > 0 appends the composition vector to the bag embedding."""
    def __init__(s, d, T=0, lam=0.0): super().__init__(); s.lam = lam; s.T = T; s.enc = enc(d); s.att = att(); s.out = nn.Linear(H + T, 1)
    def fwd(s, x, c):
        h = s.enc(x); la = torch.log_softmax(s.att(h), 1); z = (la.exp() * h).sum(1)
        return s.out(torch.cat([z, c], 1) if s.T else z).squeeze(-1), (la.exp() * la).sum((1, 2)).mean()
    def loss(s, x, t, c, y, pw): l, ne = s.fwd(x, c); return bce(l, y, pw) + s.lam * ne
    def score(s, x, t, c): return s.fwd(x, c)[0]
class CtAtt(nn.Module):
    def __init__(s, d, T, cat):
        super().__init__(); s.T = T; s.cat = cat; s.enc = enc(d); s.v = nn.Linear(H, 32); s.temb = nn.Parameter(0.02 * torch.randn(T, 32)); s.w = nn.Linear(32, 1)
        s.tid = nn.Parameter(0.02 * torch.randn(T, H)); s.miss = nn.Parameter(0.02 * torch.randn(T, H)); s.att2 = att(); s.out = nn.Linear(H * T if cat else H, 1)
    def score(s, x, t, c=None):
        h = s.enc(x); M = F.one_hot(t, s.T).bool()                                                          # (B, n, T)
        a = s.w(torch.tanh(s.v(h) + M.float() @ s.temb)).expand(-1, -1, s.T).masked_fill(~M, -1e9); w = torch.softmax(a, 1) * M   # softmax over the cells of each type
        v = torch.einsum('bnt,bnh->bth', w, h); v = torch.where(M.any(1).unsqueeze(-1), v + s.tid, s.miss.expand_as(v))  # (B, T, H); learned vector for a missing type
        return s.out(v.flatten(1) if s.cat else (torch.softmax(s.att2(v), 1) * v).sum(1)).squeeze(-1)
    def loss(s, x, t, c, y, pw): return bce(s.score(x, t), y, pw)
class Proto(nn.Module):
    def __init__(s, d, T, ct=True, K=8, h=128, zd=32):
        super().__init__(); L = nn.LeakyReLU; s.K = K; s.ct = ct
        s.enc = nn.Sequential(nn.Linear(d, h), L(), nn.Linear(h, h), L(), nn.Linear(h, zd), L()); s.dec = nn.Sequential(nn.Linear(zd, h), L(), nn.Linear(h, h), L(), nn.Linear(h, d))
        s.imp = nn.Sequential(nn.Linear(d, h), L(), nn.Linear(h, h), L(), nn.Linear(h, K * 2)); s.proto = nn.Parameter(torch.empty(K, zd)); s.ct1 = nn.Linear(K, T); s.ct2 = nn.Linear(K * 2, T)
        nn.init.xavier_normal_(s.proto); [nn.init.xavier_normal_(m.weight) for m in s.modules() if isinstance(m, nn.Linear)]
    def pre(s, x, t, c=None, y=None, pw=None):                                                          # pretraining loss, no outcome
        x = x.flatten(0, 1); t = t.flatten(); z = s.enc(x); c2p = ((z[:, None] - s.proto[None]) ** 2).sum(-1)                # (cells, K)
        p2c = torch.stack([c2p[t == k].mean(0) for k in t.unique()], 1) if s.ct else c2p.T; p2p = (((s.proto[:, None] - s.proto[None]) ** 2).sum(-1) + 1e-16).sqrt()
        l = ((x - s.dec(z)) ** 2).mean() + c2p.min(1).values.mean() + (p2c + (torch.rand_like(p2c) < 0.3) * 1e9).min(1).values.mean() + (F.relu(1 - p2p) ** 2).sum() / (s.K * s.K - s.K)
        return l + F.cross_entropy(s.ct1(1 / (c2p + 0.5)), t) if s.ct else l
    def fwd(s, x):
        B, n, d = x.shape; x = x.flatten(0, 1); c2p = ((s.enc(x)[:, None] - s.proto[None]) ** 2).sum(-1); imp = torch.sigmoid(s.imp(x)).view(-1, s.K, 2)
        return ((1 / (c2p + 0.5))[:, None] @ imp).squeeze(1).view(B, n, 2).mean(1), imp
    def loss(s, x, t, c, y, pw):
        l, imp = s.fwd(x); o = F.cross_entropy(l, y.long(), weight=torch.stack([torch.ones(()), pw]))
        return o + F.cross_entropy(s.ct2(imp.flatten(1)), t.flatten()) if s.ct else o
    def score(s, x, t, c): l = s.fwd(x)[0]; return l[:, 1] - l[:, 0]
class ScMild(nn.Module):
    def __init__(s, ae):
        super().__init__(); s.ae = ae; mlp = lambda i, o: nn.Sequential(nn.Linear(i, H), nn.Tanh(), nn.Linear(H, H), nn.Tanh(), nn.Linear(H, o))
        s.enc = mlp(32, H); s.att = nn.Sequential(nn.Linear(H, H), nn.Tanh(), nn.Linear(H, 1)); s.bag = mlp(H, 2); s.stu = mlp(H, 2)
        for m in [s.enc, s.att, s.bag, s.stu]: [(nn.init.xavier_normal_(q.weight), nn.init.zeros_(q.bias)) for q in m if isinstance(q, nn.Linear)]
    def feat(s, x):
        with torch.no_grad(): z = s.ae(x)
        return s.enc(z)
    def teacher(s, x): f = s.feat(x); a = s.att(f); return s.bag((torch.softmax(a, 1) * f).sum(1)), a
    def score(s, x, t, c): l = s.teacher(x)[0]; return l[:, 1] - l[:, 0]
def _opl(f, g, gamma=0.5):
    """Orthogonal projection loss: same-group cell features aligned, different groups orthogonal."""
    f = F.normalize(f, dim=1); same = g[:, None] == g[None]; pos = (same & ~torch.eye(len(g), dtype=torch.bool)).float(); neg = (~same).float(); dp = f @ f.T
    return 1.0 - (pos * dp).sum() / (pos.sum() + 1e-6) + gamma * (neg * dp).abs().sum() / (neg.sum() + 1e-6)
class CellCnn(nn.Module):
    def __init__(s, d, pct, nf=8): super().__init__(); s.pct = pct; s.f = nn.Linear(d, nf); s.dr = nn.Dropout(0.5); s.out = nn.Linear(nf, 1)
    def score(s, x, t=None, c=None): k = max(1, int(s.pct / 100.0 * x.shape[1])); return s.out(s.dr(F.relu(s.f(x)).topk(k, 1).values.mean(1))).squeeze(-1)
    def loss(s, x, t, c, y, pw): return bce(s.score(x), y, pw)
class MixMil(nn.Module):
    def __init__(s, Q, mu, sd, var_z, alpha):
        super().__init__(); s.Q = Q; f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32); s.alpha = nn.Parameter(f32(alpha)); s.lsu = nn.Parameter(torch.tensor(0.5 * np.log(0.5), dtype=torch.float32)); s.lsz = nn.Parameter(f32(0.5 * np.log(var_z)))
        s.mu = nn.Parameter(torch.cat([torch.zeros(Q), f32(mu)])); s.L = nn.Parameter(torch.diag(torch.cat([torch.full((Q,), 0.1 ** 0.5), f32(sd)])) + 1e-4 * torch.randn(2 * Q, 2 * Q))
    def kl(s):
        post = torch.distributions.LowRankMultivariateNormal(s.mu, s.L, torch.full((2 * s.Q,), 1e-4)); o = torch.ones(s.Q)
        prior = torch.distributions.LowRankMultivariateNormal(torch.zeros(2 * s.Q), torch.zeros(2 * s.Q, 1), torch.cat([o * (2 * s.lsu).exp(), o * (2 * s.lsz).exp()]))
        return torch.distributions.kl_divergence(post, prior), post
    def effect(s, x, beta):                                    # x (B, n, Q), beta (S, 2Q) -> unscaled bag effect (B, S) and b (S,)
        bu, bz = beta[:, :s.Q], beta[:, s.Q:]; b = (bz ** 2).mean(1).sqrt(); return (torch.softmax(x @ bu.T, 1) * (x @ (bz / b[:, None]).T)).sum(1), b
# ---- shared training / scoring ----
class Ctx: pass
def _fit(C, loss, params, ids, epochs=60, batch=16, bag=256, opt=None, pw=None):
    opt = opt or torch.optim.AdamW(params, 1e-3, weight_decay=1e-2); pw = C.pw if pw is None else pw
    for e in range(epochs):
        o = C.r.permutation(ids)
        for a in range(0, len(o), batch): b = o[a:a + batch]; l = loss(*C.draw(b, bag), C.comp[b], C.yt[b], pw); opt.zero_grad(); l.backward(); opt.step()
def _score(C, m, ids):
    m.eval()
    with torch.no_grad(): return np.array([np.mean([m.score(*C.draw([i], max(16, min(1024, len(C.cells[i])))), C.comp[[i]]).item() for _ in range(4)]) for i in ids])
def _recipe(C, tr, seed, n_syn=23, K=50):
    """RECIPE synthetic patients, from the training patients only: list of (cell rows, class)."""
    c = np.concatenate([C.cells[i] for i in tr]); K = max(2, min(K, len(c) // 20)); g = GaussianMixture(K, covariance_type='diag', init_params='kmeans', random_state=seed).fit(C.Zs[C.r.choice(c, min(len(c), 50000), replace=False)]); out = []
    for k in (0, 1):
        P = tr[C.y[tr] == k]; cl = [g.predict(C.Zs[C.cells[i]]) for i in P]; N = np.array([np.bincount(a, minlength=K) for a in cl]); pool = np.concatenate([C.cells[i] for i in P]); pc = np.concatenate(cl); by = [pool[pc == j] for j in range(K)]
        mean = N.mean(0); sd = N.std(0, ddof=1) if len(P) > 1 else np.zeros(K)
        for _ in range(n_syn):
            n = np.maximum(C.r.normal(mean, sd).astype(int), 0); rows = [C.r.choice(by[j], n[j], replace=n[j] > len(by[j])) for j in range(K) if n[j] > 0 and len(by[j])]
            if rows: out.append((np.concatenate(rows), k))
    return out
def _fold(C, kind, tr, te, seed, rep):
    """Trains `kind` on the training patients `tr` and returns the scores of `te`."""
    d = C.Zs.shape[1]; T = C.T
    if kind in ('mil_ctatt', 'mil_ctcat', 'mil_abmil_comp', 'mil_abmil_aem'):
        m = CtAtt(d, T, kind == 'mil_ctcat') if kind.startswith('mil_ct') else Abmil(d, T if kind == 'mil_abmil_comp' else 0, 0.1 if kind == 'mil_abmil_aem' else 0.0)
        if kind == 'mil_abmil_comp': mu = C.clr[tr].mean(0); C.comp = torch.from_numpy(((C.clr - mu) / (C.clr[tr].std(0) + 1e-6)).astype(np.float32))
        m.train(); _fit(C, m.loss, m.parameters(), tr); return _score(C, m, te)
    if kind.startswith('mil_abmil_recipe'):
        syn = _recipe(C, tr, seed); n0 = len(C.y)
        def add(S): C.cells = C.cells[:n0] + [a for a, _ in S]; C.y = np.r_[C.y[:n0], [k for _, k in S]].astype(int); C.yt = torch.from_numpy(C.y.astype(np.float32)); C.comp = torch.zeros(len(C.y), 0); return np.arange(n0, len(C.y))
        ids = add(syn)
        if kind.endswith('_sel') and len(syn):                                               # dropout-uncertainty filter: keep the most uncertain quarter
            s = Abmil(d); s.train(); _fit(C, s.loss, s.parameters(), tr)
            with torch.no_grad(): u = np.array([torch.sigmoid(torch.stack([s.score(*xb, None) for _ in range(20)])).std().item() for xb in (C.draw([i], max(16, min(1024, len(C.cells[i])))) for i in ids)])
            ids = add([syn[j] for j in np.sort(np.argsort(-u)[:max(2, int(round(0.25 * len(syn))))])])
        both = np.r_[tr, ids]; pw = torch.tensor((C.y[both] == 0).sum() / max((C.y[both] == 1).sum(), 1), dtype=torch.float32); m = Abmil(d); m.train(); _fit(C, m.loss, m.parameters(), both, pw=pw); return _score(C, m, te)
    if kind.startswith('sc_protocell'):
        m = Proto(d, T, not kind.endswith('_noct')); sub = np.repeat(tr, 8); m.train()
        _fit(C, m.pre, None, sub, epochs=50, batch=32, opt=torch.optim.Adam(m.parameters(), 1e-2)); _fit(C, m.loss, None, sub, epochs=75, batch=32, opt=torch.optim.Adam(m.parameters(), 1e-4)); return _score(C, m, te)
    if kind == 'sc_scmild':
        c = np.concatenate([C.cells[i] for i in tr]); e1 = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32)); d1 = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, d)); opt = torch.optim.Adam([*e1.parameters(), *d1.parameters()], 1e-3)
        for e in range(25):
            o = C.r.permutation(c)[:128 * 200]
            for a in range(0, len(o), 128): x = torch.from_numpy(C.Zs[o[a:a + 128]]); l = ((d1(e1(x)) - x) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
        for q in e1.parameters(): q.requires_grad_(False)
        m = ScMild(e1); oe, ot, os_ = (torch.optim.Adam(q, 1e-3) for q in (m.enc.parameters(), [*m.att.parameters(), *m.bag.parameters()], m.stu.parameters())); lo, hi = 0.0, 1.0
        for e in range(60):
            o = C.r.permutation(tr); A = []
            for a in range(0, len(o), 16):                                                  # teacher: bag loss
                b = o[a:a + 16]; l, at = m.teacher(C.draw(b, 256)[0]); loss = F.cross_entropy(l, C.yt[b].long()); oe.zero_grad(); ot.zero_grad(); loss.backward(); oe.step(); ot.step(); A.append(at.detach().flatten())
            A = torch.cat(A); lo, hi = A.min().item(), A.max().item()
            if e % 3: continue
            for a in range(0, len(o), 16):                                                  # student: cell loss on pseudo-labels from the teacher's attention
                b = o[a:a + 16]; x = C.draw(b, 256)[0]; pos = C.yt[b].bool().repeat_interleave(x.shape[1]); x = x.flatten(0, 1); pm = torch.randperm(len(x))
                for j in range(0, len(x), 256):
                    ix = pm[j:j + 256]; f = m.feat(x[ix]); ps = pos[ix]
                    with torch.no_grad(): pl = ((m.att(f).squeeze(-1) - lo) / max(hi - lo, 1e-12)).clamp(1e-5, 1 - 1e-5); pl[~ps] = 0
                    pr = torch.softmax(m.stu(f), 1); loss = -(0.3 * (1 - pl) * torch.log(pr[:, 0] + 1e-5) + 0.7 * pl * torch.log(pr[:, 1] + 1e-5)).mean()
                    if ps.sum() > 2:
                        v = pl[ps].numpy().reshape(-1, 1).astype(np.float64)
                        with warnings.catch_warnings(): warnings.simplefilter('ignore'); gm = GaussianMixture(2, random_state=seed).fit(v)
                        rank = np.argsort(np.argsort(gm.means_.ravel())); g = torch.from_numpy(rank[gm.predict(pl.numpy().reshape(-1, 1).astype(np.float64))]).float(); g[~ps] = 0
                        if (g == 1).any(): loss = loss + 0.5 * _opl(f, g)
                    oe.zero_grad(); os_.zero_grad(); loss.backward(); oe.step(); os_.step()
        return _score(C, m, te)
    if kind == 'mil_mixmil':
        Q = d; Xm = np.stack([C.Zs[C.cells[i]].mean(0) for i in tr]); s_ = Xm.std(0) * np.sqrt(Q) + 1e-9; lr = LogisticRegression(C=1.0, max_iter=2000).fit((Xm - Xm.mean(0)) / s_, C.y[tr])
        beta = lr.coef_[0] / s_; u = Xm @ beta; mu = u.std() * beta / np.sqrt((beta ** 2).mean() + 1e-30); sd = np.full(Q, np.sqrt(0.1 * (mu ** 2).mean()) + 1e-6)
        m = MixMil(Q, mu, sd, (mu ** 2 + sd ** 2).mean(), lr.intercept_[0] + u.mean()); opt = torch.optim.Adam(m.parameters(), 1e-3); B = min(64, len(tr)); step = 0
        while step < 2000:
            o = C.r.permutation(tr)
            for a in range(0, len(o), B):
                b = o[a:a + B]; kl, post = m.kl(); u, sc = m.effect(C.draw(b, 256)[0], post.rsample([8])); u = sc * (u - u.mean(0)) / (u.std(0) if len(b) > 1 else 1.0)
                loss = F.binary_cross_entropy_with_logits(m.alpha + u, C.yt[b][:, None].expand_as(u)) + kl / len(tr); opt.zero_grad(); loss.backward(); opt.step(); step += 1
        with torch.no_grad():
            eff = lambda ids: torch.cat([m.effect(torch.from_numpy(C.Zs[C.cells[i]])[None], m.mu[None])[0] for i in ids]).squeeze(-1); ut = eff(tr); b = (m.mu[Q:] ** 2).mean().sqrt()
            return (m.alpha + b * (eff(te) - ut.mean()) / (ut.std() + 1e-12)).numpy()
    if kind == 'sc_cellcnn':
        PCT = (0.01, 1.0, 5.0, 20.0, 100.0); yy, gg = C.y[tr], C.groups[tr]; keep = list(range(len(PCT)))
        def one(pct, a, b): m = CellCnn(d, pct); m.train(); _fit(C, m.loss, None, a, opt=torch.optim.Adam(m.parameters(), 3e-3, weight_decay=1e-4), pw=torch.tensor((C.y[a] == 0).sum() / max((C.y[a] == 1).sum(), 1), dtype=torch.float32)); return 1 / (1 + np.exp(-_score(C, m, b)))
        if len(np.unique(gg)) >= 6 and min(np.bincount(yy, minlength=2)) >= 3:
            inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=rep).split(tr, yy, gg))
            if all(len(np.unique(yy[a])) == 2 for a, _ in inner):
                auc = []
                for pct in PCT:
                    p = np.zeros(len(tr))
                    for a, b in inner: p[b] = one(pct, tr[a], tr[b])
                    auc.append(roc_auc_score(yy, p))
                keep = list(np.argsort(-np.array(auc), kind='stable')[:3])
        return np.mean([one(PCT[j], tr, te) for j in keep], 0)
    raise ValueError(kind)
def _folds(S, rep, folds, seed, y, groups):
    """Train/test rows of each fold: from the shared split file when S is given, otherwise drawn here."""
    if S is not None: return [(np.flatnonzero(S[rep] != k), np.flatnonzero(S[rep] == k)) for k in np.unique(S[rep])]
    return list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed + rep).split(np.zeros(len(y)), y, groups))
def cv_auc_mil4(Z, sidx, lab, y, groups, kind, repeats=10, folds=5, seed=0, splits=None):
    y = np.asarray(y).astype(int); groups = np.asarray(groups); Z = np.asarray(Z, np.float32); lab = np.asarray(lab).astype(np.int64); T = int(lab.max()) + 1; cells = [np.flatnonzero(sidx == i) for i in range(len(y))]; out = []; oofs = []
    folds = min(folds, min(len(np.unique(groups[y == k])) for k in (0, 1))); repeats = min(repeats, len(splits)) if splits is not None else repeats
    cnt = np.array([np.bincount(lab[c], minlength=T) for c in cells]) + 0.5; clr = np.log(cnt / cnt.sum(1, keepdims=True)); clr = clr - clr.mean(1, keepdims=True)   # label-free, per patient
    for rep in range(repeats):
        p = np.zeros(len(y))
        for f, (tr, te) in enumerate(_folds(splits, rep, folds, seed, y, groups)):
            C = Ctx(); C.r = np.random.default_rng(1000 * rep + f); torch.manual_seed(1000 * rep + f); c = np.concatenate([cells[i] for i in tr]); C.Zs = (Z - Z[c].mean(0)) / (Z[c].std(0) + 1e-6)
            C.cells = list(cells); C.y = y; C.groups = groups; C.T = T; C.clr = clr; C.lab = lab; C.yt = torch.from_numpy(y.astype(np.float32)); C.comp = torch.zeros(len(y), 0); C.pw = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32)
            def draw(ids, n, C=C): ix = np.stack([C.r.choice(C.cells[i], n, replace=len(C.cells[i]) < n) for i in ids]); return torch.from_numpy(C.Zs[ix]), torch.from_numpy(C.lab[ix])
            C.draw = draw; p[te] = _fold(C, kind, tr, te, 1000 * rep + f, rep)
        assert np.isfinite(p).all(), kind; out.append(roc_auc_score(y, p)); oofs.append(p.copy())
    return (np.array(out), np.array(oofs)) if splits is not None else np.array(out)
