"""tools/fm_audit_extra.py   Read-only audit helper. (1) UCE: share of counts in genes that have a human protein embedding and a chromosome
position but are dropped by fm/uce_embed.py because the protein-embedding keys are compared case-sensitively after the cohort
name is upper-cased (the official code upper-cases both sides). (2) Coverage recomputed on RNA features only for the cohorts whose
matrix also holds antibody (*_protein) or ERCC spike-in rows.   Run: taskset -c 29 python3 -I tools/fm_audit_extra.py"""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd, scipy.sparse as sp
from spr.genes import map_genes
pe = json.load(open('raw/uce/human_pe_genes.json')); peS = set(pe); peU = {g.upper() for g in pe}; ch = pd.read_csv('raw/uce/species_chrom.csv', dtype=str); hs = set(ch[ch.species == 'human'].gene_symbol)
G = 'raw/geneformer/geneformer/'; tok, med, n2id = [json.load(open(f'{G}{k}_gc104M.json')) for k in ('token_dictionary', 'gene_median_dictionary', 'gene_name_id_dict')]; vocab = json.load(open('raw/scgpt/human/vocab.json'))
names = sys.argv[1:] or sorted(d for d in os.listdir('data') if os.path.exists(f'data/{d}/counts.npz'))
for name in names:
    X = sp.load_npz(f'data/{name}/counts.npz'); genes = open(f'data/{name}/genes.txt').read().rstrip('\n').split('\n'); tot = np.asarray(X.sum(0)).ravel().astype(np.float64); del X
    cur = np.array([g is not None for g in map_genes(genes, lambda u: (u in peS) and (u in hs), upper=True)]); fix = np.array([g is not None for g in map_genes(genes, lambda u: (u in peU) and (u in hs), upper=True)])
    r = dict(cohort=name, uce_genes_now=int(cur.sum()), uce_genes_case_insensitive=int(fix.sum()), uce_counts_now=round(float(tot[cur].sum() / tot.sum()), 4), uce_counts_case_insensitive=round(float(tot[fix].sum() / tot.sum()), 4))
    nonrna = np.array([g.endswith('_protein') or g.startswith('ERCC-') for g in genes])
    if nonrna.any():
        t = np.where(nonrna, 0, tot); mg = map_genes(genes, lambda s: s.startswith('ENSG') or (n2id.get(s) in tok and n2id.get(s) in med)); gf = np.array([g is not None and (g if g.startswith('ENSG') else n2id[g]) in tok for g in mg]); sg = np.array([g is not None for g in map_genes(genes, lambda s: s in vocab)])
        r.update(non_rna_features=int(nonrna.sum()), non_rna_share_of_counts=round(float(tot[nonrna].sum() / tot.sum()), 4), rna_only_counts_gf_v2=round(float(t[gf].sum() / t.sum()), 4), rna_only_counts_scgpt=round(float(t[sg].sum() / t.sum()), 4), rna_only_counts_uce=round(float(t[cur].sum() / t.sum()), 4))
    print(json.dumps(r), flush=True)
