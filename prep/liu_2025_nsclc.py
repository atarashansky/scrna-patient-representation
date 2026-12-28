"""Liu et al. 2025 NSCLC neoadjuvant chemo-immunotherapy cohort (GEO GSE243013): immune cells from resected tumours of 243 patients,
10x, raw counts. One sample per patient. Label = pathological_response: MPR or pCR = 1, non-MPR = 0; unknown dropped.
The tissue is the surgical specimen, taken AFTER treatment, so this is association with response, not pre-treatment prediction.
Cells are capped at CAP per patient (seeded draw) to fit in memory. Cell types = sub_cell_type (51); major type kept as a column.
Usage: zcat raw/GSE243013/GSE243013_NSCLC_immune_scRNA_counts.mtx.gz | python3 -P prep/liu_2025_nsclc.py"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; R = 'raw/GSE243013/'
D = pd.read_csv(R + 'GSE243013_NSCLC_immune_scRNA_metadata.csv.gz', low_memory=False)
bc = pd.read_csv(R + 'GSE243013_barcodes.csv.gz')['barcode'].to_numpy(); assert (bc == D.cellID.to_numpy()).all()
genes = pd.read_csv(R + 'GSE243013_genes.csv.gz')['geneSymbol'].astype(str).to_numpy()
S = D.groupby('sampleID').agg(detail=('pathological_response', 'first'), rate=('pathological_response_rate', 'first'), histology=('cancer_type', 'first'),
                              radiological=('radiological_response', 'first'), cells_total=('cellID', 'size')).reset_index().rename(columns={'sampleID': 'sample'})
S = S[S.detail.isin(['MPR', 'pCR', 'non-MPR'])]; S['label'] = (S.detail != 'non-MPR').astype(int); S['patient'] = S['sample']
r = np.random.default_rng(0); keep = np.zeros(len(D), bool)
for s, ix in D.groupby('sampleID').indices.items():
    if s in set(S['sample']): keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
new = np.cumsum(keep) - 1; print('cells kept', keep.sum(), 'of', len(D), flush=True)
rows, cols, vals, n = [], [], [], 0
for ch in pd.read_csv(sys.stdin, sep=' ', skiprows=3, header=None, names=['i', 'j', 'v'], dtype={'i': np.int32, 'j': np.int32, 'v': np.float32}, chunksize=40_000_000):
    i = ch.i.to_numpy() - 1; m = keep[i]; rows.append(new[i[m]].astype(np.int32)); cols.append(ch.j.to_numpy()[m] - 1); vals.append(ch.v.to_numpy()[m]); n += len(ch)
    print(f'{n/1e6:.0f}M entries read', flush=True)
X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(int(keep.sum()), len(genes)))
assert n == 2010550708 and abs(X.data - np.round(X.data)).max() == 0
C = D.loc[keep, ['sampleID', 'sub_cell_type', 'major_cell_type']].rename(columns={'sampleID': 'sample', 'sub_cell_type': 'celltype', 'major_cell_type': 'celltype_major'})
tc = D.total_counts.to_numpy()[keep]; print('max |row sum - total_counts|', np.abs(np.asarray(X.sum(1)).ravel() - tc).max())
S['cells'] = S['sample'].map(C['sample'].value_counts())
c = Cohort('nsclc_liu_2025', X, genes, C, S[['sample', 'patient', 'label', 'detail', 'rate', 'histology', 'radiological', 'cells', 'cells_total']],
           dict(citation='GEO GSE243013 (NSCLC neoadjuvant chemo-immunotherapy, immune scRNA-seq)', source='GEO GSE243013',
                label='pathological_response: MPR or pCR = 1, non-MPR = 0', note=f'post-treatment surgical specimens; cells capped at {CAP} per patient, seed 0'))
save(c); print('saved', c.X.shape, 'nnz', c.X.nnz, 'patients', len(c.samples), c.samples.label.value_counts().to_dict())
