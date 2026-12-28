"""Chin et al. 2025 (Cell Rep Med, doi:10.1016/j.xcrm.2024.101882; GEO GSE253173): PBMC of mesothelioma patients in the DREAM trial
(durvalumab + platinum/pemetrexed), 100 libraries at Baseline / C2D1 / C3D1. Baseline only, one library per patient.
The h5ad has integer-coded obs PFS_6M and Timepoint and no patient id. Codes were identified by matching library counts to the GEO
sample fields `treatment` (Baseline 35, C2D1 33, C3D1 32) and `response(pfs6m)` (Achieved 59 libraries, 20 at Baseline):
Timepoint 0 = Baseline (35 libraries), PFS_6M 1 = Achieved PFS6M. Patient = LibraryName (one baseline library per patient).
Usage: python3 -P prep/gunzip_to.py raw/GSE253173/GSE253173_single_cell_DREAM.h5ad.gz raw/GSE253173/extracted/single_cell_DREAM.h5ad
       python3 -P prep/meso_chin_2025.py"""
import sys, os, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; f = h5py.File('raw/GSE253173/extracted/single_cell_DREAM.h5ad', 'r'); o = f['obs']
cat = lambda k: o[k]['categories'][:].astype(str)[o[k]['codes'][:]]
D = pd.DataFrame({'sample': cat('LibraryName'), 'celltype': cat('predicted.celltype.l2'), 'pfs': o['PFS_6M'][:], 'tp': o['Timepoint'][:]})
L = D.groupby('sample').agg(pfs=('pfs', 'first'), tp=('tp', 'first'), n1=('pfs', 'nunique'), n2=('tp', 'nunique'), cells_total=('pfs', 'size')).reset_index()
assert (L.n1 == 1).all() and (L.n2 == 1).all() and L.tp.value_counts().to_dict() == {0: 35, 1: 33, 2: 32} and L.pfs.sum() == 59 and L.pfs[L.tp == 0].sum() == 20
S = L[L.tp == 0].copy(); S['patient'] = S['sample']; S['label'] = S.pfs.astype(int); S['detail'] = np.where(S.label == 1, 'Achieved PFS6M', 'Did not achieve PFS6M'); S['timepoint'] = 'Baseline'
r = np.random.default_rng(0); keep = np.zeros(len(D), bool); want = set(S['sample'])
for s, ix in D.groupby('sample').indices.items():
    if s in want: keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
genes = f['var/gene'][:].astype(str); assert len(set(genes)) == len(genes); g = f['X']; ip = g['indptr'][:].astype(np.int64); rows = np.flatnonzero(keep); dat, ind, ptr = [], [], [0]
for a in range(0, len(rows), 20000):
    rr = rows[a:a + 20000]; lo, hi = ip[rr[0]], ip[rr[-1] + 1]; d = g['data'][lo:hi]; i = g['indices'][lo:hi]
    for x in rr: dat.append(d[ip[x] - lo:ip[x + 1] - lo]); ind.append(i[ip[x] - lo:ip[x + 1] - lo]); ptr.append(ptr[-1] + ip[x + 1] - ip[x])
X = sp.csr_matrix((np.concatenate(dat).astype(np.float32), np.concatenate(ind), np.array(ptr)), shape=(len(rows), len(genes))); assert abs(X.data - np.round(X.data)).max() == 0
print('max |row sum - nCount_RNA|', np.abs(np.asarray(X.sum(1)).ravel() - o['nCount_RNA'][:][keep]).max())
S['cells'] = S['sample'].map(D.loc[keep, 'sample'].value_counts())
c = Cohort('meso_chin_2025', X, genes, D.loc[keep, ['sample', 'celltype']], S[['sample', 'patient', 'label', 'detail', 'timepoint', 'cells', 'cells_total']],
           dict(citation='Chin et al., Cell Rep Med (2025), doi:10.1016/j.xcrm.2024.101882, PMID 39731918', source='GEO GSE253173',
                label='h5ad obs PFS_6M (GEO sample field response(pfs6m)): 1 = Achieved PFS6M = 1, 0 = Did not achieve PFS6M = 0; integer codes identified by library counts against the GEO fields',
                timing='pre-treatment (Baseline, before cycle 1); C2D1 and C3D1 libraries dropped',
                note=f'PBMC, pleural mesothelioma, durvalumab + chemotherapy (DREAM). The h5ad has no patient id: patient = LibraryName, valid because each patient has one Baseline library. celltype = Azimuth predicted.celltype.l2 (label transfer by the authors). Cells capped at {CAP} per sample, seed 0'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict()); print(c.samples.cells.describe())
