"""scGPT (whole-human checkpoint, official release) cell embeddings, zero-shot.  python fm/scgpt_embed.py <cohort> [cells per sample]
The model is rebuilt in plain PyTorch from the checkpoint (gene embedding + continuous value encoder + 12 post-norm transformer layers),
following scgpt/tasks/cell_emb.py: non-zero genes that are in the vocabulary, values binned into 51 per-cell quantile bins (ties broken
at random, seeded), <cls> first with value -2, at most 1,200 tokens (random subset of the genes otherwise, seeded), embedding = last-layer
<cls> state, L2-normalised. All vocabulary genes are used (no per-cohort gene selection).
At most CAP cells per sample (seeded, the same draw as the Geneformer script). Writes runs/emb/<cohort>_scgpt.npz."""
import sys, os, json, time, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import load
name = sys.argv[1]; CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 500; D = 'raw/scgpt/human/'; L = 1200
vocab = json.load(open(D + 'vocab.json')); sd = torch.load(D + 'best_model.pt', map_location='cpu', weights_only=True); PAD, CLS = vocab['<pad>'], vocab['<cls>']
class M(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(len(vocab), 512, padding_idx=PAD); s.enc_norm = nn.LayerNorm(512)
        s.l1 = nn.Linear(1, 512); s.l2 = nn.Linear(512, 512); s.vnorm = nn.LayerNorm(512)
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(512, 8, 512, dropout=0.0, batch_first=True), 12, enable_nested_tensor=False)
    def forward(s, g, v, mask):
        x = s.enc_norm(s.emb(g)) + s.vnorm(s.l2(torch.relu(s.l1(v.clamp(max=512).unsqueeze(-1))))); return s.tr(x, src_key_padding_mask=mask)[:, 0]
m = M(); new = {}
for k, v in sd.items():
    if k.startswith('encoder.embedding.'): new['emb.' + k.split('.')[-1]] = v
    elif k.startswith('encoder.enc_norm.'): new['enc_norm.' + k.split('.')[-1]] = v
    elif k.startswith('value_encoder.linear1.'): new['l1.' + k.split('.')[-1]] = v
    elif k.startswith('value_encoder.linear2.'): new['l2.' + k.split('.')[-1]] = v
    elif k.startswith('value_encoder.norm.'): new['vnorm.' + k.split('.')[-1]] = v
    elif k.startswith('transformer_encoder.'): new[k.replace('transformer_encoder.', 'tr.').replace('self_attn.Wqkv.', 'self_attn.in_proj_')] = v
miss = m.load_state_dict(new, strict=True); m = m.cuda().eval()
c = load(name); X = c.X.tocsr(); from spr.genes import map_genes; col = np.array([-1 if g is None else vocab[g] for g in map_genes(c.genes, lambda s: s in vocab)]); print(name, 'genes in vocabulary', int((col >= 0).sum()), 'of', len(col), flush=True)
r = np.random.default_rng(0); idx = np.sort(np.concatenate([ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False) for ix in (np.flatnonzero(c.sidx == s) for s in range(len(c.samples)))]))
r2 = np.random.default_rng(1); G, V = [], []
for i in idx:
    a, b = X.indptr[i], X.indptr[i + 1]; j = X.indices[a:b]; v = X.data[a:b]; ok = (col[j] >= 0) & (v > 0); j, v = j[ok], v[ok]
    if len(v):
        bins = np.quantile(v, np.linspace(0, 1, 50)); lo = np.digitize(v, bins); hi = np.digitize(v, bins, right=True); v = np.ceil(r2.random(len(v)) * (hi - lo) + lo)
        if len(v) > L - 1: s = r2.choice(len(v), L - 1, replace=False); j, v = j[s], v[s]
    G.append(np.r_[CLS, col[j]]); V.append(np.r_[-2.0, v])
ln = np.array([len(g) for g in G]); order = np.argsort(-ln); E = np.zeros((len(idx), 512), np.float32); t0 = time.time(); p = 0; print('cells', len(idx), 'median tokens', int(np.median(ln)), flush=True)
with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
    while p < len(order):
        b = order[p:p + 96]; mx = int(ln[b[0]]); g = np.full((len(b), mx), PAD, np.int64); v = np.full((len(b), mx), -2.0, np.float32)
        for q, s in enumerate(b): g[q, :ln[s]] = G[s]; v[q, :ln[s]] = V[s]
        g = torch.from_numpy(g).cuda(); h = m(g, torch.from_numpy(v).cuda(), g == PAD).float(); E[b] = torch.nn.functional.normalize(h, dim=1).cpu().numpy(); p += 96
assert np.isfinite(E).all(); os.makedirs('runs/emb', exist_ok=True); np.savez(f'runs/emb/{name}_scgpt.npz', idx=idx, E=E.astype(np.float16)); print('saved', E.shape, f'{time.time() - t0:.0f}s')
