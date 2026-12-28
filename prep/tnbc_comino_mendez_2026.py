"""Zenodo 10.5281/zenodo.23947326 (Comino-Mendez and Pascual, 2026; data for "Circulating immune dynamics during neoadjuvant
chemoimmunotherapy in early triple-negative breast cancer"; no journal article located): baseline PBMC of 22 patients before
pembrolizumab-based neoadjuvant chemo-immunotherapy. Label = `response` in metadata/sample_metadata.csv (pCR = 1, non-pCR = 0),
checked against obs `pathological_response` of the post-QC h5ad, whose integer counts are used. No cell-type annotation is
released. The h5ad is extracted from the zip into raw/zenodo_23947326/extracted/ (only that member, name checked).
Usage: python3 -P prep/tnbc_comino_mendez_2026.py"""
import sys, os, io, zipfile, shutil, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; R = 'raw/zenodo_23947326/'; z = zipfile.ZipFile(R + 'ScRNAseq_DATA.zip'); H = 'ScRNAseq_DATA/Immune4ALL_scRNAseq_postQC_counts.h5ad'; out = R + 'extracted/Immune4ALL_scRNAseq_postQC_counts.h5ad'
assert all(not n.startswith('/') and '..' not in n.split('/') for n in z.namelist()) and H in z.namelist()
if not os.path.exists(out):
    os.makedirs(R + 'extracted', exist_ok=False)
    with z.open(H) as a, open(out, 'wb') as b: shutil.copyfileobj(a, b)
T = pd.read_csv(io.BytesIO(z.read('ScRNAseq_DATA/metadata/sample_metadata.csv'))); assert len(T) == 22 and set(T.response) == {'pCR', 'non-pCR'} and (T.timepoint == 'T1').all()
f = h5py.File(out, 'r'); o = f['obs']
def cat(g):
    if isinstance(g, h5py.Group): c = g['categories'][:]; return np.array([x.decode() if isinstance(x, bytes) else x for x in c], dtype=object)[g['codes'][:]]
    v = g[:]; return np.array([x.decode() if isinstance(x, bytes) else x for x in v], dtype=object) if v.dtype.kind in 'SO' else v
D = pd.DataFrame({'sample': cat(o['sample_id']), 'resp': cat(o['pathological_response']), 'total_counts': cat(o['total_counts'])}); q = D.groupby('sample').agg(resp=('resp', 'first'), n=('resp', 'nunique'), cells_total=('resp', 'size'))
assert (q.n == 1).all() and (q.resp.reindex(T.public_sample_id).to_numpy() == T.response.to_numpy()).all() and (q.cells_total.reindex(T.public_sample_id).to_numpy() == T.n_cells_post_QC.to_numpy()).all()
r = np.random.default_rng(0); keep = np.zeros(len(D), bool)
for s, ix in sorted(D.groupby('sample').indices.items()): keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
genes = list(cat(f['var']['gene_symbols'])); g = f['X']; assert isinstance(g, h5py.Group) and g.attrs['encoding-type'] == 'csr_matrix', 'X is not CSR'
X = sp.csr_matrix((g['data'][:], g['indices'][:], g['indptr'][:]), shape=tuple(g.attrs['shape']))[np.flatnonzero(keep)].astype(np.float32); assert X.shape[1] == len(genes) and abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0
print('max |row sum - total_counts|', np.abs(np.asarray(X.sum(1)).ravel() - D.total_counts[keep].to_numpy()).max())
u, inv = np.unique(genes, return_inverse=True)                                  # sum duplicated gene symbols
if len(u) < len(genes): print('duplicate symbols summed:', len(genes) - len(u)); X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr(); genes = list(u)
S = T.rename(columns={'public_sample_id': 'sample', 'response': 'detail', 'n_cells_post_QC': 'cells_total'}); S['patient'] = S['sample']; S['label'] = (S.detail == 'pCR').astype(int); S['cells'] = S['sample'].map(D.loc[keep, 'sample'].value_counts()).to_numpy()
c = Cohort('tnbc_comino_mendez_2026', X, genes, D.loc[keep, ['sample']], S[['sample', 'patient', 'label', 'detail', 'timepoint', 'cells', 'cells_total', 'n_cells_CellRanger']],
           dict(citation='Comino-Mendez I, Pascual J. Data supporting: Circulating immune dynamics during neoadjuvant chemoimmunotherapy in early triple-negative breast cancer. Zenodo (2026), doi:10.5281/zenodo.23947326. No journal article located',
                source='Zenodo record 23947326, ScRNAseq_DATA.zip (Immune4ALL_scRNAseq_postQC_counts.h5ad, metadata/sample_metadata.csv)', label='column `response` in metadata/sample_metadata.csv (pathological response; equals obs `pathological_response` in the h5ad): pCR = 1, non-pCR = 0',
                timing='pre-treatment: baseline blood (timepoint T1), one sample per patient', treatment='pembrolizumab-based neoadjuvant chemo-immunotherapy',
                note=f'PBMC, 10x; counts and cells are the authors\' post-QC h5ad; no cell-type annotation is released (cells.csv has no celltype column); cells capped at {CAP} per sample, seed 0'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), 'max count', X.data.max()); print(c.samples.to_string())
