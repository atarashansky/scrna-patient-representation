"""audit_prep.py [cohort ...]   Preprocessing audit for every cohort: count type, depth, gene naming, and how many genes each
consumer (Hallmark pathways, scGPT, UCE, Geneformer, Census scVI) can actually use. Writes results/audit_prep.csv."""
import sys, os, json, numpy as np, pandas as pd
from spr.data import load
H = set(g for l in open('raw/genesets/h.all.symbols.gmt') for g in l.rstrip('\n').split('\t')[2:])
sg = json.load(open('raw/scgpt/human/vocab.json')); G = 'raw/geneformer/geneformer/'
tok = json.load(open(G + 'token_dictionary_gc104M.json')); med = json.load(open(G + 'gene_median_dictionary_gc104M.json')); n2id = json.load(open(G + 'gene_name_id_dict_gc104M.json'))
R = [r for r in ('raw/uce/', 'raw/UCE/', 'raw/uce/model_files/') if os.path.exists(r + 'human_pe_genes.json')]
pe = set(json.load(open(R[0] + 'human_pe_genes.json'))) if R else None
names = sys.argv[1:] or sorted(d for d in os.listdir('data') if os.path.exists(f'data/{d}/counts.npz')); rows = []
for n in names:
    c = load(n); X = c.X; g = [str(x) for x in c.genes]; d = X.data[:3_000_000]; tot = np.asarray(X.sum(1)).ravel(); det = np.diff(X.indptr)
    expd = np.asarray((X > 0).sum(0)).ravel() >= 10; ge = [x for x, e in zip(g, expd) if e]          # genes seen in at least 10 cells
    ens = [x if x.startswith('ENSG') else n2id.get(x) for x in ge]; mt = np.array([x.upper().startswith('MT-') for x in g])
    per = np.bincount(c.sidx, minlength=len(c.samples)); y = c.y
    rows.append(dict(cohort=n, cells=X.shape[0], genes=X.shape[1], expressed=len(ge), integer=bool(np.abs(d - np.round(d)).max() == 0), flag=''.join(k[0] for k in ('normalized', 'logged') if c.meta.get(k)),
        max=float(d.max()), umi_med=int(np.median(tot)), genes_med=int(np.median(det)), mito_genes=int(mt.sum()), mito_pct=round(100 * float(X[:, mt].sum() / max(tot.sum(), 1)), 1),
        ensg_names=round(np.mean([x.startswith('ENSG') for x in g]), 2), dup=len(g) - len(set(g)), hallmark=len(H & set(ge)), scgpt=sum(x in sg for x in ge),
        uce=sum(x.upper() in pe for x in ge) if pe else -1, geneformer=sum((e in tok and e in med) for e in ens if e), samples=len(c.samples), patients=c.samples.patient.nunique(),
        pos=int(y.sum()), neg=int((1 - y).sum()), cells_min=int(per.min()), celltypes=c.cells.celltype.nunique() if 'celltype' in c.cells else 0, empty_cells=int((det == 0).sum())))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('results/audit_prep.csv', index=False)
