"""tools/fm_audit_unmapped.py <cohort> [...]   Read-only audit helper: the genes carrying the most counts that the Geneformer V2, scGPT and
UCE scripts do NOT map into the model vocabulary (same mapping calls as fm/*_embed.py), to tell vocabulary limits from mapping bugs.
Run:  taskset -c 29 python3 -I tools/fm_audit_unmapped.py mm_zada_2026"""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd, scipy.sparse as sp
from spr.genes import map_genes
G = 'raw/geneformer/geneformer/'; tok, med, n2id = [json.load(open(f'{G}{k}_gc104M.json')) for k in ('token_dictionary', 'gene_median_dictionary', 'gene_name_id_dict')]
vocab = json.load(open('raw/scgpt/human/vocab.json')); pe = {g: i for i, g in enumerate(json.load(open('raw/uce/human_pe_genes.json')))}
ch = pd.read_csv('raw/uce/species_chrom.csv', dtype=str); hs = set(ch[ch.species == 'human'].gene_symbol)
for name in sys.argv[1:]:
    X = sp.load_npz(f'data/{name}/counts.npz'); genes = open(f'data/{name}/genes.txt').read().rstrip('\n').split('\n'); tot = np.asarray(X.sum(0)).ravel().astype(np.float64); T = tot.sum()
    mg = map_genes(genes, lambda s: s.startswith('ENSG') or (n2id.get(s) in tok and n2id.get(s) in med)); ens = [None if g is None else g if g.startswith('ENSG') else n2id[g] for g in mg]
    m = {'geneformer_v2': np.array([e in tok and e in med for e in ens]), 'scgpt': np.array([g is not None for g in map_genes(genes, lambda s: s in vocab)]),
         'uce': np.array([g is not None for g in map_genes(genes, lambda u: (u in pe) and (u in hs), upper=True)])}
    for k, ok in m.items():
        o = np.argsort(-np.where(ok, 0, tot))[:14]; pre = pd.Series([g[:3] if not g.startswith('MT-') else 'MT-' for g, q in zip(genes, ok) if not q])
        fam = {p: round(float(tot[[i for i, g in enumerate(genes) if not ok[i] and g.startswith(p)]].sum() / T), 4) for p in ('MT-', 'IGH', 'IGK', 'IGL', 'TRA', 'TRB', 'ENSG', 'RPL', 'RPS', 'MALAT1', 'ERCC', 'LINC')}
        print(name, k, 'unmapped share of counts', round(1 - tot[ok].sum() / T, 4), '| top:', ' '.join(f'{genes[i]}={tot[i] / T:.3f}' for i in o), '| by prefix:', {p: v for p, v in fam.items() if v >= 0.002}, flush=True)
