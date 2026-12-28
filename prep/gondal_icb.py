"""Gondal et al. 2025 curated immune-checkpoint collection (CELLxGENE h5ad, raw counts in raw/X). One cohort per study.
Sample = donor x time point (Pre / Post). Label = the collection's Combined_outcome: Favourable = 1, Unfavourable = 0;
samples that are untreated or have no outcome are dropped. Cell types = the collection's harmonised author_cell_type_update."""
import sys, os, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
f = h5py.File('raw/cellxgene/gondal_icb.h5ad', 'r'); o = f['obs']
def cat(k): c = [x.decode() for x in o[k]['categories'][:]]; return np.array(c, dtype=object)[o[k]['codes'][:]]
D = pd.DataFrame({k: cat(k) for k in ['Study_name', 'donor_id', 'pre_post', 'Combined_outcome', 'outcome', 'author_cell_type_update', 'assay', 'Cancer_type_update']})
D['sample'] = D.Study_name + '|' + D.donor_id + '|' + D.pre_post
print(D.groupby(['Study_name', 'Combined_outcome']).agg(samples=('sample', 'nunique'), donors=('donor_id', 'nunique'), cells=('sample', 'size')).to_string())
v = f['raw/var']; names = v['feature_name'] if 'feature_name' in v else f['var/feature_name']
genes = [x.decode() for x in (names['categories'][:][names['codes'][:]] if isinstance(names, h5py.Group) else names[:])]
g = f['raw/X']; n, ng = len(D), len(genes); ptr = g['indptr'][:]; print('reading', n, ng, flush=True)
X = sp.csr_matrix((g['data'][:].astype(np.float32), g['indices'][:], ptr), shape=(n, ng))
for study, d in D.groupby('Study_name'):
    d = d[d.Combined_outcome.isin(['Favourable', 'Unfavourable'])]
    S = d.groupby('sample').agg(patient=('donor_id', 'first'), out=('Combined_outcome', 'first'), nout=('Combined_outcome', 'nunique'), timepoint=('pre_post', 'first'), cells=('sample', 'size'), detail=('outcome', 'first'), cancer=('Cancer_type_update', 'first')).reset_index()
    S = S[(S.cells >= 50) & (S.nout == 1)]; S['label'] = (S.out == 'Favourable').astype(int); pp = S.groupby('patient').label.first()
    if len(S) < 10 or min(pp.sum(), len(pp) - pp.sum()) < 4: print('skip', study, 'samples', len(S), 'patients by label', pp.value_counts().to_dict()); continue
    idx = d.index[d['sample'].isin(S['sample'])].to_numpy()
    c = Cohort('icb_' + study.lower(), X[idx], genes, pd.DataFrame({'sample': d.loc[idx, 'sample'].to_numpy(), 'celltype': d.loc[idx, 'author_cell_type_update'].to_numpy()}),
               S[['sample', 'patient', 'label', 'timepoint', 'cells', 'detail', 'cancer']], dict(citation='Gondal et al., Sci Data (2025), doi:10.1038/s41597-025-04381-6', study=study, source='CELLxGENE c1d02236-6709-4feb-b7d6-30e2a203e8d1', label='Combined_outcome: Favourable = 1'))
    save(c); print('saved', c.name, c.X.shape, 'samples', len(c.samples), 'patients', c.samples.patient.nunique(), 'label', c.samples.label.value_counts().to_dict(), 'assay', d.assay.unique().tolist(), flush=True)
