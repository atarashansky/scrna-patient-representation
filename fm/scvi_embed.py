"""CZ CELLxGENE Census scVI model (2024-02-12, CC-BY-4.0), zero-shot latent of every cell.  python fm/scvi_embed.py <cohort>
The encoder is re-implemented in numpy from the checkpoint: log1p(raw counts) of the model's 8,000 genes (missing genes = 0) ->
two blocks of Linear, BatchNorm (running statistics, eps 1e-3), ReLU -> Linear = posterior mean, 50-d. The model was trained without
covariates in the encoder. Gene symbols are mapped to Ensembl ids with Geneformer's V2 dictionary, then HGNC (spr/genes.py); the
CELLxGENE symbol table of fm/gene_map.py is not used. Writes runs/emb/<cohort>_scvi_census.npz.
Raw counts only: the model was trained on log1p of UMI counts and has no documented use on TPM or other normalised values, so a
cohort whose meta.json declares anything but counts ("matrix", see spr/data.py) is refused."""
import sys, os, json, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_pt; from spr.data import load, matrix_kind
kind = matrix_kind(json.load(open(f'data/{sys.argv[1]}/meta.json')) if os.path.exists(f'data/{sys.argv[1]}/meta.json') else {})
if kind != 'counts': sys.exit(f'fm/scvi_embed.py: {sys.argv[1]} stores "{kind}", not raw counts. The Census scVI model takes raw counts only; no embedding is written for this cohort.')
d = safe_pt.load('raw/scvi_census/model.pt'); W = d['model_state_dict']; var = [str(v) for v in d['var_names']]; ip = d['attr_dict'].get('init_params_', {})
print('init', {k: v for k, v in ip.get('non_kwargs', ip).items()} if isinstance(ip, dict) else ip, ip.get('kwargs') if isinstance(ip, dict) else '', flush=True)
name = sys.argv[1]; c = load(name); X = c.X.tocsr().astype(np.float32)
n2id = json.load(open('raw/geneformer/geneformer/gene_name_id_dict_gc104M.json')); pos = {e: i for i, e in enumerate(var)}
from spr.genes import map_genes, ensembl; e_of = lambda s: s if s.startswith('ENSG') else (n2id.get(s) or ensembl(s)); mg = map_genes(c.genes, lambda s: e_of(s) in pos); src, dst = zip(*[(j, pos[e_of(g)]) for j, g in enumerate(mg) if g is not None]); print(name, 'model genes found', len(set(dst)), 'of', len(var), flush=True)
A = sp.csr_matrix((np.ones(len(src), np.float32), (src, dst)), shape=(X.shape[1], len(var))); Xm = (X @ A).tocsr(); Xm.data = np.log1p(Xm.data)
p = 'z_encoder.encoder.fc_layers.Layer '; E = np.zeros((X.shape[0], 50), np.float32)
def bn(h, i): return (h - W[f'{p}{i}.1.running_mean']) / np.sqrt(W[f'{p}{i}.1.running_var'] + 1e-3) * W[f'{p}{i}.1.weight'] + W[f'{p}{i}.1.bias']
for a in range(0, X.shape[0], 20000):
    h = np.maximum(bn(Xm[a:a + 20000] @ W[p + '0.0.weight'].T + W[p + '0.0.bias'], 0), 0); h = np.maximum(bn(h @ W[p + '1.0.weight'].T + W[p + '1.0.bias'], 1), 0)
    E[a:a + 20000] = h @ W['z_encoder.mean_encoder.weight'].T + W['z_encoder.mean_encoder.bias']
assert np.isfinite(E).all(); os.makedirs('runs/emb', exist_ok=True); np.savez(f'runs/emb/{name}_scvi_census.npz', idx=np.arange(X.shape[0]), E=E.astype(np.float16)); print('saved', E.shape)
