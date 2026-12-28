"""tools/fm_audit_coverage.py [cohort ...]   Read-only audit helper (docs/fm_preprocessing_audit.md).
Per cohort: is the stored matrix raw integer counts, and for each foundation model the fraction of expressed genes and of total
counts that the model script maps into the model's vocabulary. The mapping calls are copied from fm/*_embed.py so the numbers
describe what the scripts did, not an idealised mapping. Prints one JSON line per cohort (nothing is written to disk).
Run:  taskset -c 29 python3 -I tools/fm_audit_coverage.py"""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd, scipy.sparse as sp
from spr.genes import map_genes, ensembl
sys.path.insert(0, ROOT + '/fm'); import safe_pt
G = 'raw/geneformer/geneformer/'
def gf(sfx): return [json.load(open(f'{G}{k}_{sfx}.json')) for k in ('token_dictionary', 'gene_median_dictionary', 'gene_name_id_dict')]
GF = {'gf_v1': gf('gc30M'), 'gf_v2': gf('gc104M')}
vocab = json.load(open('raw/scgpt/human/vocab.json'))
pe = {g: i for i, g in enumerate(json.load(open('raw/uce/human_pe_genes.json')))}
ch = pd.read_csv('raw/uce/species_chrom.csv', dtype=str); hs = set(ch[ch.species == 'human'].gene_symbol)
svar = [str(v) for v in safe_pt.load('raw/scvi_census/model.pt')['var_names']]; spos = {e: i for i, e in enumerate(svar)}
n2id104 = GF['gf_v2'][2]
cx = json.load(open('runs/gene_symbol_ensembl.json')) if os.path.exists('runs/gene_symbol_ensembl.json') else {}

def masks(genes):
    out = {}; dup = {}
    for k, (tok, med, n2id) in GF.items():                                    # fm/geneformer_embed.py:15
        mg = map_genes(genes, lambda s: s.startswith('ENSG') or (n2id.get(s) in tok and n2id.get(s) in med))
        ens = [None if g is None else g if g.startswith('ENSG') else n2id[g] for g in mg]
        t = np.array([tok.get(e, -1) if e in med else -1 for e in ens]); out[k] = t >= 0; dup[k] = int((t >= 0).sum() - len(set(t[t >= 0])))
    c = np.array([-1 if g is None else vocab[g] for g in map_genes(genes, lambda s: s in vocab)]); out['scgpt'] = c >= 0; dup['scgpt'] = int((c >= 0).sum() - len(set(c[c >= 0])))   # fm/scgpt_embed.py:28
    mg = map_genes([str(x) for x in genes], lambda u: (u in pe) and (u in hs), upper=True); up = [m if m is not None else str(x).upper() for m, x in zip(mg, genes)]   # fm/uce_embed.py:27
    ok = np.array([m is not None for m in mg]); dup['uce'] = int((ok & pd.Series(up).duplicated().to_numpy()).sum()); out['uce'] = ok & ~pd.Series(up).duplicated().to_numpy()
    e_of = lambda s: s if s.startswith('ENSG') else (n2id104.get(s) or ensembl(s)); mg = map_genes(genes, lambda s: e_of(s) in spos)                            # fm/scvi_embed.py:13
    d = [spos[e_of(g)] if g is not None else -1 for g in mg]; d = np.array(d); out['scvi'] = d >= 0; dup['scvi'] = int((d >= 0).sum() - len(set(d[d >= 0])))
    extra = {'scvi_model_genes_found': len(set(d[d >= 0]))}
    e2 = lambda s: s if s.startswith('ENSG') else (n2id104.get(s) or ensembl(s) or cx.get(s)); mg2 = map_genes(genes, lambda s: e2(s) in spos)                   # the same plus the CELLxGENE table of fm/gene_map.py
    extra['scvi_model_genes_found_with_cellxgene_table'] = len({spos[e2(g)] for g in mg2 if g is not None})
    return out, dup, extra

names = sys.argv[1:] or sorted(d for d in os.listdir('data') if os.path.exists(f'data/{d}/counts.npz'))
for name in names:
    d = f'data/{name}'; X = sp.load_npz(f'{d}/counts.npz').tocsr(); genes = open(f'{d}/genes.txt').read().rstrip('\n').split('\n'); meta = json.load(open(f'{d}/meta.json')) if os.path.exists(f'{d}/meta.json') else {}
    assert X.shape[1] == len(genes), (X.shape, len(genes)); v = X.data; n = min(len(v), 5_000_000); s = v[np.random.default_rng(0).choice(len(v), n, replace=False)] if len(v) > n else v
    rs = np.asarray(X[: min(2000, X.shape[0])].sum(1)).ravel()
    r = {'cohort': name, 'cells': int(X.shape[0]), 'genes': int(X.shape[1]), 'meta_normalized': bool(meta.get('normalized')), 'meta_logged': bool(meta.get('logged')),
         'frac_noninteger': float((s != np.round(s)).mean()), 'min_nonzero': float(s[s != 0].min()), 'max': float(v.max()), 'negatives': int((s < 0).sum()),
         'rowsum_median_first2000': float(np.median(rs)), 'rowsum_cv_first2000': float(rs.std() / max(rs.mean(), 1e-9)),
         'ensg_names': int(sum(g.startswith('ENSG') for g in genes)), 'ensg_versioned': int(sum(g.startswith('ENSG') and '.' in g for g in genes)), 'dup_names': int(len(genes) - len(set(genes)))}
    tot = np.asarray(X.sum(0)).ravel().astype(np.float64); ex = tot > 0; r['expressed_genes'] = int(ex.sum())
    if meta.get('logged'): Y = X.copy(); Y.data = np.expm1(Y.data); tot2 = np.asarray(Y.sum(0)).ravel().astype(np.float64); del Y
    m, dup, extra = masks(genes); r.update(extra)
    for k, ok in m.items():
        r[k + '_genes'] = int(ok.sum()); r[k + '_frac_expressed_genes'] = float((ok & ex).sum() / ex.sum()); r[k + '_frac_counts'] = float(tot[ok].sum() / tot.sum()); r[k + '_dup_columns'] = dup[k]
        if meta.get('logged'): r[k + '_frac_counts_after_expm1'] = float(tot2[ok].sum() / tot2.sum())
    print(json.dumps(r), flush=True); del X
