"""tools/fm_audit_geneformer_check.py <cohort> <v1|v2> [n cells=12]   Read-only audit helper, CPU only, float32.
Re-tokenises the first n embedded cells following the official geneformer/tokenizer.py arithmetic written out densely
(X / n_counts * 10,000 / gene median, non-zero genes, argsort descending, truncate, <cls>/<eos> for V2), runs the checkpoint in
float32 and compares with the stored half-precision embedding (cosine). Also reports the cosine between the mean-pooled embedding
(what is stored) and the <cls> embedding of the same layer (the official default emb_mode for V2), and, for a cohort flagged
`logged`, how much the rank sequence changes when the stored values are inverted with base 2 instead of base e.
Run:  taskset -c 29 python3 -I tools/fm_audit_geneformer_check.py icb_pozniak v2"""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, scipy.sparse as sp, torch
torch.set_num_threads(1)
from transformers import BertModel
from spr.genes import map_genes
name, ver = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 12; G = 'raw/geneformer/geneformer/'
sfx, mdir, L = ('gc30M', 'Geneformer-V1-10M', 2048) if ver == 'v1' else ('gc104M', 'Geneformer-V2-104M', 4096)
tok, med, n2id = [json.load(open(f'{G}{k}_{sfx}.json')) for k in ('token_dictionary', 'gene_median_dictionary', 'gene_name_id_dict')]
z = np.load(f'runs/emb/{name}_geneformer_{ver}.npz'); idx, E = z['idx'][:N], z['E'][:N].astype(np.float32)
X = sp.load_npz(f'data/{name}/counts.npz').tocsr(); genes = open(f'data/{name}/genes.txt').read().rstrip('\n').split('\n'); meta = json.load(open(f'data/{name}/meta.json'))
mg = map_genes(genes, lambda s: s.startswith('ENSG') or (n2id.get(s) in tok and n2id.get(s) in med)); ens = [None if g is None else g if g.startswith('ENSG') else n2id[g] for g in mg]
keep = np.array([e is not None and e in tok and e in med for e in ens]); T = np.array([tok[e] if k else -1 for e, k in zip(ens, keep)]); M = np.array([med[e] if k else 1.0 for e, k in zip(ens, keep)])
def seq(row, inverse):
    x = np.asarray(row.todense()).ravel().astype(np.float64)
    if inverse == 'e': x = np.expm1(x)
    if inverse == '2': x = np.exp2(x) - 1
    v = (x / x.sum() * 10_000)[keep] / M[keep]; nz = np.nonzero(v)[0]; t = T[keep][nz][np.argsort(-v[nz])]
    return np.concatenate([[tok['<cls>']], t[:L - 2], [tok['<eos>']]]) if ver != 'v1' else t[:L]
m = BertModel.from_pretrained('raw/geneformer/' + mdir, add_pooling_layer=False).eval()
def emb(s):
    with torch.inference_mode(): h = m(input_ids=torch.from_numpy(s)[None], output_hidden_states=True).hidden_states[-2][0].numpy()
    return (h[1:-1].mean(0), h[0]) if ver != 'v1' else (h.mean(0), None)
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)); out = []
for q, i in enumerate(idx):
    s = seq(X[i], 'e' if meta.get('logged') else None); mean, cls = emb(s); r = dict(cell=int(i), tokens=int(len(s)), cos_stored_vs_fp32=round(cos(mean, E[q]), 5))
    if cls is not None: r['cos_mean_vs_cls'] = round(cos(mean, cls), 4)
    if meta.get('logged'):
        s2 = seq(X[i], '2'); mean2, _ = emb(s2); n = min(len(s), len(s2)); r.update(same_gene_set=bool(set(s) == set(s2)), frac_positions_equal=round(float((s[:n] == s2[:n]).mean()), 4), top100_overlap=len(set(s[:100]) & set(s2[:100])), cos_base_e_vs_base_2=round(cos(mean, mean2), 5),
                                                   rowsum_base2=round(float((np.exp2(X[i].data.astype(np.float64)) - 1).sum())), rowsum_base_e=round(float(np.expm1(X[i].data.astype(np.float64)).sum())))
    out.append(r); print(json.dumps(r), flush=True)
print('SUMMARY', name, ver, {k: round(float(np.mean([r[k] for r in out])), 5) for k in out[0] if k != 'cell' and not isinstance(out[0][k], bool)}, 'min cos stored', min(r['cos_stored_vs_fp32'] for r in out))
