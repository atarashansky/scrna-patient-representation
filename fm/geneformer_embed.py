"""Geneformer cell embeddings for one cohort (zero-shot, no fine-tuning).  python fm/geneformer_embed.py <cohort> <v1|v2|v2big|v2cancer> [cells per sample] [--cls] [--out-dir DIR]
Follows the published tokenisation: counts scaled to 10,000 per cell, divided by the model's per-gene median, genes ranked by that
value (highest first), truncated to the model's input size (v1: 2,048; v2: 4,096 with <cls> and <eos>). The cell embedding is the mean of
the gene-token states of the second-to-last layer. Gene symbols are mapped to Ensembl ids with the model's own dictionary.
At most CAP cells per sample (seeded draw) to bound the cost. Writes runs/emb/<cohort>_geneformer_<v>.npz (idx = cell rows, E = embeddings).
A cohort whose matrix is not raw counts is put back on the linear scale first, with the transform declared in its meta.json
("matrix", see spr/data.py); the per-cell total then cancels in the ranking.
--cls (V2 checkpoints only) also writes runs/emb/<cohort>_geneformer_<v>cls.npz: the <cls> token state of the same layer and the
same forward pass, which is the package default for V2 (see the comment at the forward pass). With --cls an existing mean-pooled
file is NOT rewritten: its cells must be the same (idx is asserted equal) and the agreement of the recomputed mean with it is printed.
--out-dir DIR writes there instead of runs/emb."""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import load, linear_values
from transformers import BertModel
argv = list(sys.argv); WANT_CLS = '--cls' in argv; argv = [a for a in argv if a != '--cls']; OUT = 'runs/emb'
if '--out-dir' in argv: q = argv.index('--out-dir'); OUT = argv[q + 1]; del argv[q:q + 2]
name, ver = argv[1], argv[2]; CAP = int(argv[3]) if len(argv) > 3 else 500; G = 'raw/geneformer/geneformer/'; assert not (WANT_CLS and ver == 'v1'), 'V1 has no <cls> token'
sfx, mdir, L = ('gc30M', 'Geneformer-V1-10M', 2048) if ver == 'v1' else ('gc104M', {'v2': 'Geneformer-V2-104M', 'v2big': 'Geneformer-V2-316M', 'v2cancer': 'Geneformer-V2-104M_CLcancer'}[ver], 4096)
tok = json.load(open(f'{G}token_dictionary_{sfx}.json')); med = json.load(open(f'{G}gene_median_dictionary_{sfx}.json')); n2id = json.load(open(f'{G}gene_name_id_dict_{sfx}.json'))
c = load(name); X = linear_values(c.X.tocsr().astype(np.float32), c.meta)        # counts as stored; log-scaled matrices inverted with their declared base
from spr.genes import map_genes; mg = map_genes(c.genes, lambda s: s.startswith('ENSG') or (n2id.get(s) in tok and n2id.get(s) in med)); ens = [None if g is None else g if g.startswith('ENSG') else n2id[g] for g in mg]; col_tok = np.array([tok.get(e, -1) if e in med else -1 for e in ens]); col_med = np.array([med.get(e, 1.0) if e else 1.0 for e in ens], np.float32)
print(name, ver, 'genes mapped', int((col_tok >= 0).sum()), 'of', len(ens), flush=True)
r = np.random.default_rng(0); idx = np.sort(np.concatenate([ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False) for ix in (np.flatnonzero(c.sidx == s) for s in range(len(c.samples)))]))
lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1; seqs = []
for i in idx:
    a, b = X.indptr[i], X.indptr[i + 1]; j = X.indices[a:b]; v = X.data[a:b] / lib[i] * 1e4 / col_med[j]; ok = (col_tok[j] >= 0) & (v > 0); j, v = j[ok], v[ok]
    t = col_tok[j[np.argsort(-v, kind='stable')]]
    seqs.append(np.concatenate([[tok['<cls>']], t[:L - 2], [tok['<eos>']]]) if ver != 'v1' else t[:L])
ln = np.array([len(s) for s in seqs]); order = np.argsort(-ln); print('cells', len(idx), 'median tokens', int(np.median(ln)), flush=True)
f_mean, f_cls = f'{OUT}/{name}_geneformer_{ver}.npz', f'{OUT}/{name}_geneformer_{ver}cls.npz'; old = None
if WANT_CLS and os.path.exists(f_mean): old = np.load(f_mean); assert len(old['idx']) == len(idx) and (old['idx'] == idx).all(), f'{f_mean} holds different cells: the <cls> file would not match it'
m = BertModel.from_pretrained('raw/geneformer/' + mdir, add_pooling_layer=False).cuda().half().eval(); E = np.zeros((len(idx), m.config.hidden_size), np.float32); EC = np.zeros_like(E) if WANT_CLS else None; t0 = time.time(); p = 0
budget = 48 * 2048 if ver == 'v1' else 5 * 4096 if ver == 'v2big' else 12 * 4096                                    # tokens per batch
with torch.inference_mode():
    while p < len(order):
        n = max(1, min(256, budget // max(int(ln[order[p]]), 1))); b = order[p:p + n]; mx = int(ln[b[0]])
        if mx == 0: p += n; continue
        ids = np.zeros((len(b), mx), np.int64); att = np.zeros((len(b), mx), np.int64)
        for q, s in enumerate(b): ids[q, :ln[s]] = seqs[s]; att[q, :ln[s]] = 1
        h = m(input_ids=torch.from_numpy(ids).cuda(), attention_mask=torch.from_numpy(att).cuda(), output_hidden_states=True).hidden_states[-2].float()
        # <cls> variant. Authors' code (ctheodoris/Geneformer, geneformer/emb_extractor.py, read 2026-12-27; the excerpts came without
        # line numbers, so functions are named instead): EmbExtractor.__init__ defaults `emb_mode="cls"`, `emb_layer=-1` ("-1: 2nd to
        # last layer"); extract_embs: `layer_to_quant = pu.quant_layers(model) + self.emb_layer`; get_embs: `embs_i =
        # outputs.hidden_states[layer_to_quant]` is taken BEFORE the mode branches, and the "cls" branch is `cls_embs = embs_i[:, 0, :]`.
        # So cls and cell mode read the same layer: hidden_states[n_layers - 1], which is hidden_states[-2] here (n_layers + 1 entries).
        if WANT_CLS: EC[b] = h[:, 0].cpu().numpy()
        w = torch.from_numpy(att).cuda().float()
        if ver != 'v1':
            w[:, 0] = 0; w[torch.arange(len(b)), torch.from_numpy(ln[b] - 1).cuda()] = 0          # leave out <cls> and <eos>
        E[b] = ((h * w[:, :, None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1)).cpu().numpy(); p += n
        if (p // n) % 200 == 0: print(f'{p}/{len(order)} {time.time() - t0:.0f}s', flush=True)
assert np.isfinite(E).all(); os.makedirs(OUT, exist_ok=True)
if old is None: np.savez(f_mean, idx=idx, E=E.astype(np.float16)); print('saved', E.shape, f'{time.time() - t0:.0f}s')
else:                                                     # --cls beside an existing mean-pooled file: keep that file, report how well this pass reproduces it
    O = old['E'].astype(np.float32); cs = (O * E).sum(1) / (np.linalg.norm(O, axis=1) * np.linalg.norm(E, axis=1) + 1e-12); print(f'mean-pooled file kept; cosine of this pass to it: median {np.median(cs):.5f} min {cs.min():.5f}', flush=True)
if WANT_CLS: assert np.isfinite(EC).all() and (np.abs(EC).sum(1) > 0).all(); np.savez(f_cls, idx=idx, E=EC.astype(np.float16)); print('saved cls', EC.shape, f'{time.time() - t0:.0f}s')
