"""GEO GSE309086 (superseries GSE309089; contributors Slowikowski, Sen, Villani; public 2026-11-24, no publication linked in GEO):
"A multimodal atlas of COVID-19 severity identifies hallmarks of dysregulated immunity [acute cohort]". CD45+ PBMC, 10x 5' CITE-seq,
patients presenting to the MGH emergency department with acute respiratory illness; 751 processed samples from 351 patients.
Kept: SARS-CoV-2 positive patients (obs covid == 1), enrollment sample only (time_point D0), one sample per patient.
Label from obs acuity_max_cat (GEO sample field `acuity max_cat`, maximum acuity within 28 days): 1 Death or 2 Int/Vent = 1 (severe),
3 SupO2, 4 Hosp or 5 Disch = 0. The label of every kept sample is checked against raw/GSE309086/gsm_fields.txt (GEO sample text).
Counts = raw/X (integer UMI); celltype = obs cluster (authors' five lineages).   Usage: python3 -P prep/covid_slowikowski_2026.py"""
import sys, os, re, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; f = h5py.File('raw/GSE309086/GSE309086_acute_all_rna.h5ad', 'r'); o = f['obs']
cat = lambda k: o[k]['categories'][:].astype(str)[o[k]['codes'][:]]
D = pd.DataFrame({'sample': cat('sample_id'), 'patient': cat('donor'), 'celltype': cat('cluster'), 'tp': cat('time_point'), 'acuity': cat('acuity_max_cat'), 'covid': o['covid'][:], 'age_cat': cat('age_cat'), 'batch': cat('batch')})
A = D.groupby('sample').agg(patient=('patient', 'first'), tp=('tp', 'first'), detail=('acuity', 'first'), covid=('covid', 'first'), age_cat=('age_cat', 'first'), n=('acuity', 'nunique'), n2=('covid', 'nunique'), n3=('patient', 'nunique'), batches=('batch', 'nunique'), cells_total=('tp', 'size')).reset_index()
assert (A.n == 1).all() and (A.n2 == 1).all() and (A.n3 == 1).all(); P = A.drop_duplicates('patient'); print('samples', len(A), 'patients', len(P), 'covid', P.covid.value_counts().to_dict(), 'acuity_max_cat per patient', P.detail.value_counts().sort_index().to_dict())
G = {}
for blk in open('raw/GSE309086/gsm_fields.txt').read().split('^SAMPLE = ')[1:]:
    d = dict(re.findall(r'!Sample_characteristics_ch1 = ([^:\n]+): (.*)', blk)); G[d['public id'] + '_' + d['time point']] = (d['acuity max_cat'], d['covid'])
S = A[(A.covid == 1) & (A.tp == 'D0')].copy(); assert S.patient.is_unique and all(G[s] == (a, '1') for s, a in zip(S['sample'], S.detail)), 'h5ad obs and GEO sample fields disagree'
S['label'] = S.detail.isin(['1 Death', '2 Int/Vent']).astype(int); S['death'] = (S.detail == '1 Death').astype(int); S['timepoint'] = 'D0'
r = np.random.default_rng(0); keep = np.zeros(len(D), bool); want = set(S['sample'])
for s, ix in D.groupby('sample').indices.items():
    if s in want: keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
v = f['raw/var']; genes = v['gene_symbol'][:].astype(str); ids = v['gene_id'][:].astype(str); print('genes', len(genes), 'non-ENSG', list(genes[~np.char.startswith(ids, 'ENSG')]))
g = f['raw/X']; ip = g['indptr'][:]; rows = np.flatnonzero(keep); ln = ip[rows + 1] - ip[rows]; ptr = np.concatenate([[0], np.cumsum(ln)]); dat = np.empty(ptr[-1], np.float32); ind = np.empty(ptr[-1], np.int32)
for a in range(0, len(rows), 5000):
    rr = rows[a:a + 5000]; lo, hi = ip[rr[0]], ip[rr[-1] + 1]; l = ln[a:a + 5000]; q = np.repeat(ip[rr] - lo - (ptr[a:a + len(rr)] - ptr[a]), l) + np.arange(l.sum())
    dat[ptr[a]:ptr[a + len(rr)]] = g['data'][lo:hi][q]; ind[ptr[a]:ptr[a + len(rr)]] = g['indices'][lo:hi][q]
    if a % 50000 == 0: print(a, len(rows), flush=True)
assert abs(dat - np.round(dat)).max() == 0; X = sp.csr_matrix((dat, ind, ptr), shape=(len(rows), len(genes))); print('max |row sum - rna_umis|', np.abs(np.asarray(X.sum(1)).ravel() - o['rna_umis'][:][keep]).max())
u, inv = np.unique(genes, return_inverse=True); print('duplicate symbols summed:', len(genes) - len(u))
if len(u) < len(genes): X = sp.csr_matrix((dat, inv.astype(np.int32)[ind], ptr), shape=(len(rows), len(u))); X.sum_duplicates(); genes = u
S['cells'] = S['sample'].map(D.loc[keep, 'sample'].value_counts())
c = Cohort('covid_slowikowski_2026', X, genes, D.loc[keep, ['sample', 'celltype']], S[['sample', 'patient', 'label', 'detail', 'death', 'timepoint', 'age_cat', 'cells', 'cells_total']],
           dict(citation='GEO GSE309086 (superseries GSE309089), "A multimodal atlas of COVID-19 severity identifies hallmarks of dysregulated immunity [acute cohort]", contributors Slowikowski K, Sen P, Villani AC; public 2026-11-24; no publication or DOI linked in GEO',
                source='GEO GSE309086',
                label='h5ad obs acuity_max_cat (= GEO sample field "acuity max_cat", maximum acuity within 28 days): "1 Death" or "2 Int/Vent" = 1 (severe), "3 SupO2", "4 Hosp" or "5 Disch" = 0. The 1-2 vs 3-5 cut was chosen here (no paper to follow); samples.csv keeps the five classes in `detail` and a `death` column',
                timing='not a treatment cohort: blood drawn in the emergency department at enrollment (D0), before the 28-day outcome; later draws (D3, D7, DE) dropped',
                note=f'SARS-CoV-2 positive patients only (obs covid == 1). CD45+ PBMC. Label polarity follows the other COVID severity cohorts here (severe = 1). celltype = obs cluster (five lineages). Counts from raw/X; the reference includes SARS-CoV-2 genes. Cells capped at {CAP} per sample, seed 0'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), c.samples.detail.value_counts().sort_index().to_dict()); print(c.samples.cells.describe()); print(c.samples.cells_total.describe())
