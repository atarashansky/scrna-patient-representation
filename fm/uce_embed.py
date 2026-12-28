"""Universal Cell Embeddings (UCE, 4-layer or 33-layer model, MIT licence) zero-shot.  python fm/uce_embed.py <cohort> [cells per sample] [4|33] [--upper-pe-keys] [--seed N] [--out-dir DIR]
Rebuilt in plain PyTorch after the official code (snap-stanford/UCE: model.py, eval_data.py, evaluate.py, default arguments):
genes with a human ESM2 protein embedding and a chromosome position; per cell 1,024 genes drawn with replacement with probability
proportional to log1p(count); sentence = <cls>, then per chromosome (random order): chromosome token, its genes by genomic start,
closing token; tokens -> the checkpoint's 5,120-d table, L2-normalised -> Linear, GELU, LayerNorm, x sqrt(1280), sinusoidal positions ->
4 post-norm transformer layers (20 heads, 5,120 hidden) -> decoder MLP on <cls> -> L2-normalised 1,280-d embedding.
Batches of 25 with the official additive float padding mask. Not applied: the official filters (genes in >= 10 cells, cells with
>= 25 genes). At most CAP cells per sample (the same draw as the other model scripts). Writes runs/emb/<cohort>_uce4.npz, or _uce33.npz for
the 33-layer model (raw/uce33/33l_8ep_1024t_1280.torch, same architecture with 33 layers; batches of 8 to fit a 16 GB GPU).
A cohort whose matrix is not raw counts is put back on the linear scale first (transform declared in meta.json "matrix", see
spr/data.py), so the sampling weight is log1p(TPM) and not the log of a log.
KNOWN LIMITATION (docs/fm_preprocessing_audit.md, section 4 and "UCE letter case: measured"): by default the protein-embedding keys
are matched case-sensitively against the upper-cased cohort names, which drops the 274 mixed-case keys (C10orf105, ...) that the
official code keeps. --upper-pe-keys applies the official behaviour. It is OFF by default so that all stored embeddings are
computed the same way; do not mix files made with and without it. --seed N changes the gene-sampling seed (default 1);
--out-dir DIR writes there instead of runs/emb."""
import sys, os, json, math, time, numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import load, linear_values
argv = list(sys.argv); UPPER_PE = '--upper-pe-keys' in argv; argv = [a for a in argv if a != '--upper-pe-keys']; OUT, SEED = 'runs/emb', 1
if '--out-dir' in argv: q = argv.index('--out-dir'); OUT = argv[q + 1]; del argv[q:q + 2]
if '--seed' in argv: q = argv.index('--seed'); SEED = int(argv[q + 1]); del argv[q:q + 2]
name = argv[1]; CAP = int(argv[2]) if len(argv) > 2 else 500; NL = int(argv[3]) if len(argv) > 3 else 4; assert NL in (4, 33); BS = 25 if NL == 4 else 8; R = 'raw/uce/'; PADL, NS, PAD, RIGHT, CLS, COFF, HOFF, D = 1536, 1024, 0, 2, 3, 143574, 13466, 1280
def block(i, o): return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.GELU(), nn.Dropout(0.05))
class M(nn.Module):
    def __init__(s):
        super().__init__(); s.pe_embedding = nn.Embedding(145469, 5120); s.encoder = nn.Sequential(nn.Linear(5120, D), nn.GELU(), nn.LayerNorm(D))
        s.transformer_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 20, 5120, 0.05), NL, enable_nested_tensor=False)
        s.decoder = nn.Sequential(block(D, 1024), block(1024, D), block(D, D), nn.Linear(D, D)); s.binary_decoder = nn.Sequential(block(D + 1280, 2048), block(2048, 512), block(512, 128), nn.Linear(128, 1))
        s.gene_embedding_layer = nn.Sequential(nn.Linear(5120, D), nn.GELU(), nn.LayerNorm(D))
        pos = torch.arange(PADL).unsqueeze(1); div = torch.exp(torch.arange(0, D, 2) * (-math.log(10000.0) / D)); pe = torch.zeros(PADL, 1, D); pe[:, 0, 0::2] = torch.sin(pos * div); pe[:, 0, 1::2] = torch.cos(pos * div); s.register_buffer('pos', pe, persistent=False)
    def forward(s, tok, mask):                       # tok: (seq, batch) ; mask: (batch, seq), 1 = real token
        x = s.encoder(nn.functional.normalize(s.pe_embedding(tok), dim=2)) * math.sqrt(D); x = x + s.pos[:x.size(0)]
        return nn.functional.normalize(s.decoder(s.transformer_encoder(x, src_key_padding_mask=(1 - mask))[0]), dim=1)
sd = torch.load(R + '4layer_model.torch' if NL == 4 else 'raw/uce33/33l_8ep_1024t_1280.torch', map_location='cpu', weights_only=True, mmap=True); sd = {k: v for k, v in sd.items() if k != 'pos_encoder.pe'}; m = M(); m.load_state_dict(sd, strict=True); del sd; m = m.cuda().eval()
# Default: keys as they are in the file (case-sensitive; current behaviour of every stored embedding). --upper-pe-keys: upper-cased as in the
# official code; indices are unchanged because no two keys collide after upper-casing (asserted).
pe = {(g.upper() if UPPER_PE else g): i for i, g in enumerate(json.load(open(R + 'human_pe_genes.json')))}; assert len(pe) == 19790
g = pd.read_csv(R + 'species_chrom.csv', dtype=str); g['code'] = pd.Categorical(g.species + '_' + g.chromosome).codes; h = g[g.species == 'human'].set_index('gene_symbol')
c = load(name); X = linear_values(c.X.tocsr(), c.meta); from spr.genes import map_genes; hs = set(h.index); mg = map_genes([str(x) for x in c.genes], lambda u: (u in pe) and (u in hs), upper=True); up = [m if m is not None else str(x).upper() for m, x in zip(mg, c.genes)]; ok = np.array([m is not None for m in mg]); first = ~pd.Series(up).duplicated().to_numpy(); ok &= first
tokid = np.full(len(up), -1); chrom = np.full(len(up), -1); start = np.zeros(len(up)); j = np.flatnonzero(ok); tokid[j] = [pe[up[i]] + HOFF for i in j]; chrom[j] = h.loc[[up[i] for i in j], 'code'].to_numpy(); start[j] = h.loc[[up[i] for i in j], 'start'].astype(float).to_numpy()
print(name, 'genes usable', int(ok.sum()), 'of', len(up), flush=True)
r = np.random.default_rng(0); idx = np.sort(np.concatenate([ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False) for ix in (np.flatnonzero(c.sidx == s) for s in range(len(c.samples)))]))
r2 = np.random.default_rng(SEED); E = np.zeros((len(idx), D), np.float32); t0 = time.time()
def sentence(i):
    a, b = X.indptr[i], X.indptr[i + 1]; jj = X.indices[a:b]; v = X.data[a:b]; k = ok[jj] & (v > 0); jj, v = jj[k], v[k]; out = [CLS]
    if len(v) == 0: return np.array(out + [RIGHT])
    w = np.log1p(v.astype(np.float64)); ch = jj[r2.choice(len(jj), NS, p=w / w.sum(), replace=True)]; cc = chrom[ch]; uq = np.unique(cc); r2.shuffle(uq)
    for q in uq: l = ch[cc == q]; out.append(q + COFF); out.extend(tokid[l[np.argsort(start[l], kind='stable')]]); out.append(RIGHT)
    return np.array(out)
with torch.inference_mode():
    for p in range(0, len(idx), BS):
        S = [sentence(i) for i in idx[p:p + BS]]; mx = max(len(s) for s in S); tok = np.full((len(S), mx), PAD, np.int64); mask = np.zeros((len(S), mx), np.float32)
        for q, s in enumerate(S): tok[q, :len(s)] = s; mask[q, :len(s)] = 1
        E[p:p + BS] = m(torch.from_numpy(tok).cuda().t(), torch.from_numpy(mask).cuda()).float().cpu().numpy()
        if p % (200 * BS) == 0: print(p, f'{time.time() - t0:.0f}s', flush=True)
assert np.isfinite(E).all(); os.makedirs(OUT, exist_ok=True); np.savez(f'{OUT}/{name}_uce{NL}.npz', idx=idx, E=E.astype(np.float16)); print('saved', E.shape, f'{time.time() - t0:.0f}s')
