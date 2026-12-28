"""Nathan et al. 2021 (Nat Immunol; GEO GSE158769): memory T cells (CITE-seq RNA) of 259 Peruvian donors, former tuberculosis
progressors (CASE) against non-progressors (CONTROL) after infection. One sample per donor. Label = TB_status CASE = 1.
The matrix is a dense genes x cells text table; cells are capped at CAP per donor (seeded). Cell types = cluster_name.
Usage: zcat raw/GSE158769/GSE158769_exprs_raw.tsv.gz | python3 -P prep/tb_nathan_2021.py"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 1500; M = pd.read_csv('raw/GSE158769/GSE158769_meta_data.txt.gz', sep='\t'); hdr = sys.stdin.readline().rstrip('\n').split('\t')[1:]
assert hdr == M.cell_id.tolist(); r = np.random.default_rng(0); keep = np.zeros(len(M), bool)
for d, ix in M.groupby('donor').indices.items(): keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
kidx = np.flatnonzero(keep); genes, cols, rows, vals = [], [], [], []
for g, line in enumerate(sys.stdin):
    a, b = line.split('\t', 1); v = np.fromstring(b, dtype=np.float32, sep='\t')[kidx]; nz = np.flatnonzero(v); genes.append(a); cols.append(np.full(len(nz), g, np.int32)); rows.append(nz.astype(np.int32)); vals.append(v[nz])
    if g % 3000 == 0: print(g, flush=True)
X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(kidx), len(genes))); assert abs(X.data - np.round(X.data)).max() == 0
K = M[keep]; print('max |row sum - nUMI|', np.abs(np.asarray(X.sum(1)).ravel() - K.nUMI.to_numpy()).max())
S = M.groupby('donor').agg(detail=('TB_status', 'first'), n=('TB_status', 'nunique'), cells_total=('cell_id', 'size'), age=('age', 'first'), sex=('sex', 'first')).reset_index().rename(columns={'donor': 'sample'}); assert (S.n == 1).all()
S['patient'] = S['sample']; S['label'] = (S.detail == 'CASE').astype(int)
c = Cohort('tb_nathan_2021', X, genes, K[['donor', 'cluster_name']].rename(columns={'donor': 'sample', 'cluster_name': 'celltype'}), S[['sample', 'patient', 'label', 'detail', 'age', 'sex', 'cells_total']],
           dict(citation='Nathan et al., Nat Immunol (2021), GEO GSE158769', source='GEO GSE158769', label='TB_status: CASE (former progressor) = 1, CONTROL = 0', note=f'memory T cells, sampled years after disease; cells capped at {CAP} per donor, seed 0'))
save(c); print('saved', c.X.shape, 'patients', len(c.samples), c.samples.label.value_counts().to_dict())
