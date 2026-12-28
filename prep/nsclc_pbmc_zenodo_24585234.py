"""Zenodo record 24585234 (doi:10.5281/zenodo.24585234, "Progenitor-exhausted T cell dynamics and tumor immune architecture
distinguish immunotherapy outcomes in NSCLC"; no paper located): PBMC of 73 NSCLC patients treated with anti-PD-(L)1
(pembrolizumab, atezolizumab or nivolumab), two samples per patient (obs `time` = pre / post; pooled libraries `file` = *_base / *_1st).
Kept: the `pre` sample of every patient. Label = column `response` of NSCLC_PBMC_patient_metadata.xlsx (asserted equal to the
h5ad obs `response`): CB = 1 (clinical benefit), NCB = 0.
COUNTS ARE RECOVERED, not read: the h5ad holds no raw counts, only log1p(count / cell total * K) with one constant K
(layer logcounts_total). Each cell's smallest non-zero value is a count of 1, so count = expm1(x) / expm1(min x of the cell).
Every kept cell is checked: recovered values are integers (within 0.01) and (sum of counts) * expm1(min) equals the same K.
Usage: python3 -P prep/gunzip_to.py raw/zenodo_24585234/NSCLC_PBMC_GEX.h5ad.gz raw/zenodo_24585234/extracted/NSCLC_PBMC_GEX.h5ad
       python3 -P prep/nsclc_pbmc_zenodo_24585234.py"""
import sys, os, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
from prep.xlsx_rows import rows
CAP = 2000; MIN = 50; R = 'raw/zenodo_24585234/'; f = h5py.File(R + 'extracted/NSCLC_PBMC_GEX.h5ad', 'r'); o = f['obs']
T = rows(R + 'NSCLC_PBMC_patient_metadata.xlsx'); M = pd.DataFrame(T[1:], columns=T[0]).set_index('patient'); assert M.index.is_unique and len(M) == 73 and M.response.value_counts().to_dict() == {'NCB': 40, 'CB': 33}
def cat(k): g = o[k]; c = np.array([x.decode() for x in g['categories'][:]] + [None], dtype=object); return c[g['codes'][:]]
D = pd.DataFrame({k: cat(k) for k in ('patient', 'response', 'sample', 'time', 'file', 'coarse_ann', 'annotation')}); assert set(D.time) == {'pre', 'post'}
L = D.groupby('sample').agg(patient=('patient', 'first'), detail=('response', 'first'), time=('time', 'first'), pool=('file', 'first'), n=('patient', 'nunique'), n2=('response', 'nunique'), n3=('file', 'nunique'), cells_total=('time', 'size')).reset_index()
assert (L.n == 1).all() and (L.n2 == 1).all() and (L.n3 == 1).all() and (L['sample'] == L.patient + '_' + L.time).all() and (L.pool.str.endswith('_base') == (L.time == 'pre')).all()
S = L[(L.time == 'pre') & (L.cells_total >= MIN)].copy(); assert S.patient.is_unique and set(S.patient) <= set(M.index) and (M.response[S.patient].to_numpy() == S.detail).all()   # the sheet and the h5ad agree for every patient
S['label'] = (S.detail == 'CB').astype(int); S = S.join(M[['therapy', 'sex', 'age', 'histology']], on='patient'); S['timepoint'] = 'pre'
r = np.random.default_rng(0); keep = np.zeros(len(D), bool); want = set(S['sample'])
for s, ix in D.groupby('sample').indices.items():
    if s in want: keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
genes = f['var/_index'][:].astype(str); assert len(set(genes)) == len(genes); g = f['layers/logcounts_total']; assert g.attrs['encoding-type'] == 'csr_matrix'
ip = g['indptr'][:].astype(np.int64); rows_ = np.flatnonzero(keep); dat, ind, ptr, Ks = [], [], [0], []; a = 0
while a < len(rows_):                                             # kept rows are read in runs spanning at most 40,000 file rows
    e = a + int(np.searchsorted(rows_[a:a + 20000], rows_[a] + 40000)); rr = rows_[a:e]; a = e; lo, hi = ip[rr[0]], ip[rr[-1] + 1]; d = g['data'][lo:hi]; i = g['indices'][lo:hi]
    for x in rr:
        v = np.expm1(d[ip[x] - lo:ip[x + 1] - lo].astype(np.float64)); cnt = v / v.min(); k = np.round(cnt); assert np.abs(cnt - k).max() < 0.01, ('non-integer after inversion', x); Ks.append(k.sum() * v.min())
        dat.append(k.astype(np.float32)); ind.append(i[ip[x] - lo:ip[x + 1] - lo]); ptr.append(ptr[-1] + len(k))
    print(a, len(rows_), flush=True)
Ks = np.array(Ks); K = np.median(Ks); print('normalisation constant K', K, 'range over kept cells', Ks.min(), Ks.max()); assert np.abs(Ks / K - 1).max() < 1e-3, 'a cell does not follow log1p(count / total * K)'
X = sp.csr_matrix((np.concatenate(dat), np.concatenate(ind), np.array(ptr)), shape=(len(rows_), len(genes))); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() >= 1
C = D[keep]; S['cells'] = S['sample'].map(C['sample'].value_counts()); um = np.asarray(X.sum(1)).ravel(); print('recovered UMI per cell: min', um.min(), 'median', np.median(um), 'max count', X.data.max())
c = Cohort('nsclc_pbmc_zenodo_24585234', X, genes, pd.DataFrame({'sample': C['sample'].to_numpy(), 'celltype': C.annotation.fillna(C.coarse_ann).to_numpy(), 'celltype_major': C.coarse_ann.to_numpy()}),
           S[['sample', 'patient', 'label', 'detail', 'timepoint', 'therapy', 'pool', 'sex', 'age', 'histology', 'cells', 'cells_total']],
           dict(citation='Zenodo record doi:10.5281/zenodo.24585234, "Progenitor-exhausted T cell dynamics and tumor immune architecture distinguish immunotherapy outcomes in NSCLC" (no paper located; cite the repository record)', source='Zenodo 24585234 (NSCLC_PBMC_GEX.h5ad.gz, NSCLC_PBMC_patient_metadata.xlsx)',
                label='column `response` of NSCLC_PBMC_patient_metadata.xlsx, identical to h5ad obs `response` for all 73 patients: CB = 1 (clinical benefit), NCB = 0. The criteria for clinical benefit are not given in the files',
                timing='pre-treatment by the file\'s own labels: obs `time` = pre (pooled libraries named *_base); the `post` samples (libraries *_1st) are dropped. What "pre" means in days, and when "post" was drawn, is not stated in the files and was not checked against a paper',
                treatment='anti-PD-(L)1: pembrolizumab, atezolizumab or nivolumab (samples.csv column therapy)',
                note=f'COUNTS RECOVERED BY INVERSION: the h5ad has no raw counts, only log1p(count / cell total * K) with K = {K:.2f} for every cell (layer logcounts_total). Counts were recovered as expm1(x) / expm1(smallest non-zero x of the cell), and for every kept cell we checked that the result is integer within 0.01 and that (sum of counts) * expm1(min) = K within 0.1%; this is exact provided each cell has at least one gene with count 1, which the two checks confirm. The gene list (28,552 unique symbols) is the authors\' filtered set. Samples were multiplexed into pooled libraries (column pool); several pools hold only CB or only NCB patients, so pool is partly confounded with the label. celltype = authors\' `annotation` (T and NK cells only), else `coarse_ann`; celltype_major = `coarse_ann`. {int((S.sex == "M").sum())} of {len(S)} patients are male. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), c.samples.therapy.value_counts().to_dict(), c.samples.sex.value_counts().to_dict()); print(c.samples.cells_total.describe())
