"""Geneformer fine-tuned inside each training fold.  python fm/geneformer_ft.py <cohort> [repeats=1] [cells per sample=200] [tokens=1024]
A REDUCED, UNTUNED fine-tune, NOT the authors' classification recipe (geneformer/classifier.py: all layers trainable, 10 epochs
with the best epoch chosen on a validation split, 4,096 tokens, BertForSequenceClassification head, and a recommendation to tune
hyperparameters per task). Here, per split: the pretrained model (V2-104M) with its lower layers frozen and the top two
layers plus a linear head on the mean of all token states, trained on the cells of the training patients, each cell carrying its
patient's outcome; the patient score is the mean logit over its cells. One epoch, AdamW 5e-5 with linear warm-up, no
hyperparameter tuning, no early stopping, class-balanced loss with every patient given equal weight. To bound the cost the input
is the top `tokens` ranked genes (default 1,024) and at most `cells per sample` cells (default 200, seeded draw).
The method was dropped by the owner on 2026-12-27 and this script is no longer run. It still inverts a log-scaled cohort with
expm1 whatever the base (line with `logged` below), which is wrong for log2 data (docs/fm_preprocessing_audit.md, section 6);
the embedding scripts use spr.data.linear_values instead.
The lower layers are frozen, so their output is computed once per cell batch without gradients.
Uses the shared splits; writes results through spr.protocol as method geneformer_v2~finetune."""
import sys, os, json, time, copy, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import load; from spr import protocol as PR
from transformers import BertModel
name = sys.argv[1]; REP = int(sys.argv[2]) if len(sys.argv) > 2 else 1; CAP = int(sys.argv[3]) if len(sys.argv) > 3 else 200; L = int(sys.argv[4]) if len(sys.argv) > 4 else 1024; G = 'raw/geneformer/geneformer/'; sfx = 'gc104M'
tok = json.load(open(f'{G}token_dictionary_{sfx}.json')); med = json.load(open(f'{G}gene_median_dictionary_{sfx}.json')); n2id = json.load(open(f'{G}gene_name_id_dict_{sfx}.json'))
c = load(name); X = c.X.tocsr().astype(np.float32); y = c.y.astype(int); F = PR.get_splits(name, y, c.groups)[:REP]
if c.meta.get('logged'): X.data = np.expm1(X.data)
from spr.genes import map_genes; mg = map_genes(c.genes, lambda s: s.startswith('ENSG') or (n2id.get(s) in tok and n2id.get(s) in med)); ens = [None if g is None else g if g.startswith('ENSG') else n2id[g] for g in mg]; col_tok = np.array([tok.get(e, -1) if e in med else -1 for e in ens]); col_med = np.array([med.get(e, 1.0) if e else 1.0 for e in ens], np.float32)
r = np.random.default_rng(0); idx = np.sort(np.concatenate([ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False) for ix in (np.flatnonzero(c.sidx == s) for s in range(len(c.samples)))]))
lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1; ids = np.zeros((len(idx), L), np.int64); ln = np.zeros(len(idx), np.int64)
for q, i in enumerate(idx):
    a, b = X.indptr[i], X.indptr[i + 1]; j = X.indices[a:b]; v = X.data[a:b] / lib[i] * 1e4 / col_med[j]; ok = (col_tok[j] >= 0) & (v > 0); j, v = j[ok], v[ok]
    t = np.concatenate([[tok['<cls>']], col_tok[j[np.argsort(-v, kind='stable')]][:L - 2], [tok['<eos>']]]); ids[q, :len(t)] = t; ln[q] = len(t)
sid = c.sidx[idx]; n = len(y); ncell = np.bincount(sid, minlength=n); del X, c; print(name, 'cells', len(idx), 'median tokens', int(np.median(ln)), flush=True)
base = BertModel.from_pretrained('raw/geneformer/Geneformer-V2-104M', add_pooling_layer=False).cuda().eval(); NL = len(base.encoder.layer); K = 2; H = base.config.hidden_size
def lower(b):                                                        # frozen part: embeddings and all but the top K layers
    mx = int(ln[b].max()); x = torch.from_numpy(ids[b, :mx]).cuda(); att = (torch.arange(mx, device='cuda')[None] < torch.from_numpy(ln[b]).cuda()[:, None])
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        h = base.embeddings(input_ids=x); ext = torch.zeros(att.shape, device='cuda').masked_fill(~att, -1e9)[:, None, None, :]             # additive mask over padded positions
        for l in base.encoder.layer[:NL - K]: h = l(h, attention_mask=ext)
    return h.float(), ext, att
class Top(nn.Module):
    def __init__(s): super().__init__(); s.layers = copy.deepcopy(base.encoder.layer[NL - K:]).float(); s.drop = nn.Dropout(0.1); s.out = nn.Linear(H, 1)
    def forward(s, h, ext, att):
        for l in s.layers: h = l(h, attention_mask=ext)
        w = att.float()[:, :, None]; return s.out(s.drop((h * w).sum(1) / w.sum(1))).squeeze(-1)
with torch.no_grad():                                                # the split forward pass must reproduce the library's own
    b = np.arange(min(8, len(idx))); h, ext, att = lower(b); t = Top().cuda().eval(); hh = h
    for l in t.layers: hh = l(hh, attention_mask=ext)
    ref = base(input_ids=torch.from_numpy(ids[b, :int(ln[b].max())]).cuda(), attention_mask=att.long()).last_hidden_state; w = att[:, :, None]
    err = float(((hh - ref).abs() * w).max() / ref.abs().max()); print('split-forward check, relative error', f'{err:.4f}', flush=True); assert err < 0.05, err; del t
P = np.zeros((REP, n), np.float32); t0 = time.time(); BS = 24
for rep in range(REP):
    for k in np.unique(F[rep]):
        trs = F[rep] != k; ctr = np.flatnonzero(trs[sid]); cte = np.flatnonzero(~trs[sid]); torch.manual_seed(1000 * rep + int(k)); rng = np.random.default_rng(1000 * rep + int(k)); top = Top().cuda()
        opt = torch.optim.AdamW(top.parameters(), 5e-5, weight_decay=1e-3); steps = int(np.ceil(len(ctr) / BS)); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(0.1 * steps, 1), max(0.0, (steps - s) / (0.9 * steps))))
        w = (1.0 / ncell[sid]) * np.where(y[sid] == 1, 0.5 / max(y[trs].sum(), 1), 0.5 / max((1 - y[trs]).sum(), 1)); w = w / w[ctr].mean(); o = rng.permutation(ctr); top.train()
        for a in range(0, len(o), BS):
            b = np.sort(o[a:a + BS]); h, ext, att = lower(b)
            with torch.autocast('cuda', dtype=torch.bfloat16): lg = top(h, ext, att)
            l = (nn.functional.binary_cross_entropy_with_logits(lg.float(), torch.from_numpy(y[sid[b]].astype(np.float32)).cuda(), reduction='none') * torch.from_numpy(w[b].astype(np.float32)).cuda()).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        top.eval(); s = np.zeros(len(idx), np.float32); o = cte[np.argsort(-ln[cte])]
        with torch.no_grad():
            for a in range(0, len(o), 64):
                b = o[a:a + 64]; h, ext, att = lower(b)
                with torch.autocast('cuda', dtype=torch.bfloat16): s[b] = top(h, ext, att).float().cpu().numpy()
        te = np.flatnonzero(~trs); P[rep, te] = (np.bincount(sid[cte], weights=s[cte], minlength=n) / np.maximum(ncell, 1))[te]; del top, opt; torch.cuda.empty_cache()
        print(f'repeat {rep} fold {k} train cells {len(ctr)} {time.time() - t0:.0f}s', flush=True)
PR.record(name, 'geneformer_v2~finetune', P, y, t0)
