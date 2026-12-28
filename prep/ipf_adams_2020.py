"""Adams et al. 2020 (Sci Adv; GEO GSE136831): lung tissue, 10x. Kept: IPF against control (COPD dropped). One sample per subject.
Cells capped at CAP per subject (seeded). Cell types = Manuscript_Identity; CellType_Category kept as the major type.
Usage: zcat raw/GSE136831/GSE136831_RawCounts_Sparse.mtx.gz | python3 -P prep/ipf_adams_2020.py"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; R = 'raw/GSE136831/GSE136831_'; M = pd.read_csv(R + 'AllCells.Samples.CellType.MetadataTable.txt.gz', sep='\t'); G = pd.read_csv(R + 'AllCells.GeneIDs.txt.gz', sep='\t'); B = pd.read_csv(R + 'AllCells.cellBarcodes.txt.gz', sep='\t', header=None)[0].to_numpy()
print(G.head(2).to_string(), len(G), len(B), len(M), flush=True); assert len(B) == len(M) and (B == M.CellBarcode_Identity.to_numpy()).all()
genes = G[[c for c in G.columns if 'symbol' in c.lower() or 'hgnc' in c.lower()][0]].astype(str).to_numpy() if any('symbol' in c.lower() or 'hgnc' in c.lower() for c in G.columns) else G.iloc[:, -1].astype(str).to_numpy()
ok = M.Disease_Identity.isin(['IPF', 'Control']).to_numpy(); r = np.random.default_rng(0); keep = np.zeros(len(M), bool)
for d, ix in M.groupby('Subject_Identity').indices.items():
    ix = ix[ok[ix]]
    if len(ix): keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
new = np.cumsum(keep) - 1; l1 = sys.stdin.readline()
while True:
    h = sys.stdin.readline()
    if not h.startswith('%'): break
nr, nc, nnz = map(int, h.split()); cells_are_cols = (nc == len(M)); assert cells_are_cols or nr == len(M), (nr, nc); print('shape', nr, nc, nnz, 'cells are columns' if cells_are_cols else 'cells are rows', flush=True)
rows, cols, vals, n = [], [], [], 0
for ch in pd.read_csv(sys.stdin, sep=r'\s+', header=None, names=['i', 'j', 'v'], dtype={'i': np.int32, 'j': np.int32, 'v': np.float32}, chunksize=40_000_000):
    ci = (ch.j if cells_are_cols else ch.i).to_numpy() - 1; gi = (ch.i if cells_are_cols else ch.j).to_numpy() - 1; m = keep[ci]; rows.append(new[ci[m]].astype(np.int32)); cols.append(gi[m]); vals.append(ch.v.to_numpy()[m]); n += len(ch); print(f'{n/1e6:.0f}M', flush=True)
assert n == nnz; X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(int(keep.sum()), len(genes))); assert abs(X.data - np.round(X.data)).max() == 0
K = M[keep]; print('max |row sum - nUMI|', np.abs(np.asarray(X.sum(1)).ravel() - K.nUMI.to_numpy()).max())
S = M[ok].groupby('Subject_Identity').agg(detail=('Disease_Identity', 'first'), n=('Disease_Identity', 'nunique'), cells_total=('nUMI', 'size')).reset_index().rename(columns={'Subject_Identity': 'sample'}); assert (S.n == 1).all()
S['patient'] = S['sample']; S['label'] = (S.detail == 'IPF').astype(int)
c = Cohort('ipf_adams_2020', X, genes, K[['Subject_Identity', 'Manuscript_Identity', 'CellType_Category']].rename(columns={'Subject_Identity': 'sample', 'Manuscript_Identity': 'celltype', 'CellType_Category': 'celltype_major'}), S[['sample', 'patient', 'label', 'detail', 'cells_total']],
           dict(citation='Adams et al., Sci Adv (2020), GEO GSE136831', source='GEO GSE136831', label='Disease_Identity: IPF = 1, Control = 0 (COPD dropped)', note=f'lung tissue; disease against control, not an outcome; cells capped at {CAP} per subject, seed 0'))
save(c); print('saved', c.X.shape, 'patients', len(c.samples), c.samples.label.value_counts().to_dict())
