"""Automatic choice between bag-of-cells pooling architectures, and two ensembles of them, from ONE set of inner fits.
Everything below was fixed on 2026-12-27 before the first run and is not to be changed after results are seen.

Candidates (8): mil_max, mil_mean, mil_abmil, mil_gated (spr.mil) and mil_clam, mil_dsmil, mil_dtfd, mil_acmil (spr.mil2), each at
the untuned default recipe of those modules (AdamW, learning rate 1e-3, weight decay 1e-2, 60 epochs, 16 patients per step, 256
cells per patient per step, class-balanced loss, width 64). The training and scoring loops are those of cv_auc_mil / cv_auc_mil2
with the same seeds (1000 * repeat + fold), so a candidate refitted here on a training fold is the same model as the stand-alone row.

For every outer fold of the saved splits (spr.protocol.get_splits; first 5 repeats unless told otherwise):
 1. Cells are standardised on the cells of the outer training patients (no labels involved), as in spr.mil_tuned.
 2. Inner CV: the training patients are split 3 ways (StratifiedGroupKFold, shuffle, random_state = repeat; the same split and the
    same feasibility rule as spr.mil_tuned and protocol.fp_hybrid: at least 6 training patients, at least 3 samples of each class,
    both classes in every inner training part). Every candidate is fitted on each inner training part (seed + 7 * q + 1) and scores
    the held-out inner part.
 3. Every candidate is refitted on all training patients (seed = 1000 * repeat + fold) and scores the test fold.
 4. Common scale: a score is always expressed in units of the fitting model's own training scores, z = (s - mean) / (SD + 1e-9),
    with mean and SD taken over that model's scores of the patients it was trained on. This is applied to the inner held-out
    scores (inner model) and to the test scores (refitted model) alike.
 5. Inner AUROC of a candidate = AUROC of its pooled inner held-out z over the training patients.
 Rows:
  mil_select  the candidate with the highest inner AUROC (ties: the earlier one in the list above); its test z.
  mil_vote    all candidates; test z averaged with weights max(inner AUROC - 0.5, 0)^2, normalised (the rule of fp_hybrid);
              equal weights if all are zero.
  mil_stack   learned ensemble, the repo's existing 'nnls' fusion rule (spr.evaluate._fusion) unchanged: non-negative least squares
              of (y - mean y) on the column-centred inner held-out z of the 8 candidates with ridge rows 0.3 * sqrt(n) * I; weights
              normalised to sum 1 (equal weights if all are zero); applied to the test z.
 Fallback when the inner split is not feasible: mil_select = mil_max (first candidate, as mil_tuned falls back to its first
 configuration), mil_vote and mil_stack = equal weights. Fallbacks are counted and printed.
Nothing uses the labels of the test fold. Diagnostics (choices, inner AUROCs, weights, every candidate's test scores) are written to
runs/select/<cohort>.npz, which is also the per-repeat checkpoint. `permute=seed` runs the same computation on labels permuted
across patients (sanity check; the caller must not record it).
Command line (sanity check only, records nothing): python -m spr.mil_select <cohort> [--permute SEED] [--repeats N]"""
import os, time, numpy as np, torch, torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from scipy.optimize import nnls
from . import mil as M1, mil2 as M2
torch.set_num_threads(min(2, len(os.sched_getaffinity(0))))
CANDS = ('mil_max', 'mil_mean', 'mil_abmil', 'mil_gated', 'mil_clam', 'mil_dsmil', 'mil_dtfd', 'mil_acmil'); ROWS = ('mil_select', 'mil_vote', 'mil_stack')
def _fit(Zs, cells, y, tr, kind, seed, epochs=60, bag=256, batch=16):
    """The training loop of cv_auc_mil (spr.mil kinds) / cv_auc_mil2 (spr.mil2 kinds), same order of random draws. Returns model and generator."""
    r = np.random.default_rng(seed); torch.manual_seed(seed); old = kind in M1.KINDS; m = M1.Net(Zs.shape[1], kind) if old else M2.MODELS[kind](Zs.shape[1])
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); pw = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32); m.train()
    for e in range(epochs):
        o = r.permutation(tr)
        for a in range(0, len(o), batch):
            b = o[a:a + batch]; x = M1._draw(Zs, cells, b, bag, r); t = torch.from_numpy(y[b].astype(np.float32))
            loss = nn.functional.binary_cross_entropy_with_logits(m(x), t, pos_weight=pw) if old else m.loss(x, t, pw); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m, r
def _score(m, kind, Zs, cells, rows, r):
    """Mean logit over 4 draws of up to 1,024 cells, as in the two modules (spr.mil2 draws at least 16 cells)."""
    old = kind in M1.KINDS; out = np.zeros(len(rows))
    with torch.no_grad():
        for j, i in enumerate(rows):
            n = min(1024, len(cells[i])) if old else max(16, min(1024, len(cells[i]))); out[j] = float(np.mean([(m(x) if old else m.score(x)).item() for x in (M1._draw(Zs, cells, [i], n, r) for _ in range(4))]))
    return out
def _fit_z(Zs, cells, y, tr, te, kind, seed):
    """Fit on tr; returns the raw scores of te and their z in units of the model's training scores."""
    m, r = _fit(Zs, cells, y, tr, kind, seed); s = _score(m, kind, Zs, cells, te, r); t = _score(m, kind, Zs, cells, tr, r); return s, (s - t.mean()) / (t.std() + 1e-9)
def _inner(y, groups, tr, r):
    if len(np.unique(groups[tr])) >= 6 and min(np.bincount(y[tr], minlength=2)) >= 3:
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=r).split(tr, y[tr], groups[tr]))
        if all(len(np.unique(y[tr][a])) == 2 for a, _ in inner): return inner
    return None
def combine(A, ytr, auc, Zte):
    """A: inner held-out z (training patients x candidates) or None; auc: inner AUROCs; Zte: test z (candidates x test rows).
    Returns the three test scores, the chosen index, the vote weights and the stack weights."""
    C = len(Zte); eq = np.ones(C) / C
    if A is None: return Zte[0], eq @ Zte, eq @ Zte, 0, eq, eq
    pick = 0
    for j in range(1, C):
        if auc[j] > auc[pick] + 1e-9: pick = j
    wv = np.maximum(auc - 0.5, 0.0) ** 2; wv = wv / wv.sum() if wv.sum() > 0 else eq
    B = A - A.mean(0); ws, _ = nnls(np.vstack([B, 0.3 * np.sqrt(len(B)) * np.eye(C)]), np.r_[ytr - ytr.mean(), np.zeros(C)]); ws = ws / ws.sum() if ws.sum() > 0 else eq
    return Zte[pick], wv @ Zte, ws @ Zte, pick, wv, ws
def select_oof(Z, sidx, y, groups, F, ckpt=None, permute=None, cands=CANDS, verbose=True):
    """Returns ({row: out-of-fold scores (repeats x samples)}, diagnostics, labels used)."""
    y = np.asarray(y).astype(int).copy(); groups = np.asarray(groups); Z = np.asarray(Z, np.float32); n = len(y); cells = [np.flatnonzero(sidx == i) for i in range(n)]; C = len(cands)
    if permute is not None:                                   # sanity check: labels permuted across patients (across samples if a patient has both labels)
        rg = np.random.default_rng(permute); ug, first, inv = np.unique(groups, return_index=True, return_inverse=True)
        y = rg.permutation(y[first])[inv] if (y[first][inv] == y).all() else rg.permutation(y)
    nf = int(F.max()) + 1; P = {k: np.zeros((len(F), n), np.float32) for k in ROWS}; cand = np.zeros((len(F), C, n), np.float32)
    D = dict(picks=np.zeros((len(F), nf), np.int8), fallback=np.zeros((len(F), nf), bool), inner_auc=np.full((len(F), nf, C), np.nan, np.float32), w_vote=np.zeros((len(F), nf, C), np.float32), w_stack=np.zeros((len(F), nf, C), np.float32)); r0 = 0
    if ckpt and os.path.exists(ckpt):
        d = np.load(ckpt, allow_pickle=False)
        if list(d['cands']) == list(cands) and (d['y'] == y).all() and d['F'].shape[1] == n and (d['F'][:int(d['done'])] == F[:int(d['done'])]).all():
            r0 = min(int(d['done']), len(F))
            for k in ROWS: P[k][:r0] = d[k][:r0]
            cand[:r0] = d['cand'][:r0]
            for k in D: D[k][:r0] = d[k][:r0]
    for r in range(r0, len(F)):
        t0 = time.time()
        for k in np.unique(F[r]):
            tr = np.flatnonzero(F[r] != k); te = np.flatnonzero(F[r] == k); c = np.concatenate([cells[i] for i in tr]); Zs = (Z - Z[c].mean(0)) / (Z[c].std(0) + 1e-6); seed = 1000 * r + int(k)
            inner = _inner(y, groups, tr, r) if len(np.unique(y[tr])) == 2 else None; A = None; auc = np.full(C, np.nan); Zte = np.zeros((C, len(te)))
            if inner is not None:
                A = np.zeros((len(tr), C))
                for j, kind in enumerate(cands):
                    for q, (a, b) in enumerate(inner): A[b, j] = _fit_z(Zs, cells, y, tr[a], tr[b], kind, seed + 7 * q + 1)[1]
                    auc[j] = roc_auc_score(y[tr], A[:, j])
            for j, kind in enumerate(cands): cand[r, j, te], Zte[j] = _fit_z(Zs, cells, y, tr, te, kind, seed)
            assert np.isfinite(Zte).all() and (A is None or np.isfinite(A).all())
            P['mil_select'][r, te], P['mil_vote'][r, te], P['mil_stack'][r, te], D['picks'][r, k], D['w_vote'][r, k], D['w_stack'][r, k] = combine(A, y[tr], auc, Zte); D['fallback'][r, k] = A is None; D['inner_auc'][r, k] = auc
        if verbose: print(f'   repeat {r}: ' + '  '.join(f'{k} {roc_auc_score(y, P[k][r]):.3f}' for k in ROWS) + f'  {time.time() - t0:.0f}s', flush=True)
        if ckpt: os.makedirs(os.path.dirname(ckpt), exist_ok=True); np.savez(ckpt + '.tmp.npz', done=r + 1, cands=np.array(cands), y=y, F=F, cand=cand, **P, **D); os.replace(ckpt + '.tmp.npz', ckpt)
    if verbose: report(cands, D, len(F))
    D['cand'] = cand; return P, D, y
def report(cands, D, nrep):
    ok = ~D['fallback'][:nrep]; pk = D['picks'][:nrep][ok]; print(f'   folds {ok.size}, inner split not feasible (fallback) in {int((~ok).sum())}')
    print('   chosen:       ' + '  '.join(f'{c[4:]} {int((pk == j).sum())}' for j, c in enumerate(cands)))
    if ok.any():
        print('   inner AUROC:  ' + '  '.join(f'{c[4:]} {v:.3f}' for c, v in zip(cands, np.nanmean(D['inner_auc'][:nrep][ok], 0))))
        print('   vote weight:  ' + '  '.join(f'{c[4:]} {v:.3f}' for c, v in zip(cands, D['w_vote'][:nrep][ok].mean(0))))
        print('   stack weight: ' + '  '.join(f'{c[4:]} {v:.3f}' for c, v in zip(cands, D['w_stack'][:nrep][ok].mean(0))), flush=True)
if __name__ == '__main__':
    import sys; from . import protocol as PR
    a = sys.argv[1:]; name = a[0]; rp = int(a[a.index('--repeats') + 1]) if '--repeats' in a else 5; pm = int(a[a.index('--permute') + 1]) if '--permute' in a else None
    d = np.load(f'{PR.R}/runs/prep/{name}.npz'); y = d['y'].astype(int); g = np.load(f'{PR.R}/runs/blocks/{name}.npz')['groups']; F = PR.get_splits(name, y, g)[:rp]
    print(f'{name}  repeats {rp}  permute {pm}  (nothing is recorded)', flush=True); P, D, yy = select_oof(d['Z'], d['sidx'], y, g, F, permute=pm)
    for k in ROWS: v = np.array([roc_auc_score(yy, p) for p in P[k]]); print(f'{k:12s} AUROC {v.mean():.3f} +- {v.std():.3f}')
    for j, c in enumerate(CANDS): v = np.array([roc_auc_score(yy, p) for p in D['cand'][:, j]]); print(f'   {c:12s} refit AUROC {v.mean():.3f}')
