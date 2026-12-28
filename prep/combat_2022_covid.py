"""COMBAT consortium 2022 (Cell, doi:10.1016/j.cell.2022.01.012; CELLxGENE h5ad): whole-blood leukocytes/PBMC, 10x 5' (CITE-seq RNA).
Kept: COVID-19 patients, one sample per patient (the one with most cells). Label = the study's severity group (Source):
COVID_SEV or COVID_CRIT = 1; COVID_MILD or COVID_HCW_MILD = 0. Healthy, influenza, sepsis and COVID_LDN are dropped.
The mild healthcare-worker group was sampled in the community, so severity is partly confounded with recruitment.
Cells capped at CAP per sample (seeded). Cell types = minor_subset; major_subset kept as a column."""
import sys, os, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; f = h5py.File('raw/cellxgene/combat_covid.h5ad', 'r'); o = f['obs']
def cat(k):
    g = o[k]; return np.array([x.decode() for x in g['categories'][:]], dtype=object)[g['codes'][:]] if isinstance(g, h5py.Group) else g[:]
D = pd.DataFrame({'patient': cat('donor_id'), 'sample': cat('scRNASeq_sample_ID'), 'src': cat('Source'), 'site': cat('Institute'),
                  'celltype': cat('minor_subset'), 'celltype_major': cat('major_subset')})
ok = D.src.isin(['COVID_SEV', 'COVID_CRIT', 'COVID_MILD', 'COVID_HCW_MILD'])
S = D[ok].groupby('sample').agg(patient=('patient', 'first'), detail=('src', 'first'), n=('src', 'nunique'), site=('site', 'first'), cells_total=('src', 'size')).reset_index(); assert (S.n == 1).all()
S = S.sort_values('cells_total', ascending=False).drop_duplicates('patient'); S['label'] = S.detail.isin(['COVID_SEV', 'COVID_CRIT']).astype(int)
r = np.random.default_rng(0); keep = np.zeros(len(D), bool); want = set(S['sample'])
for s, ix in D.groupby('sample').indices.items():
    if s in want: keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
v = f['raw/var'] if 'feature_name' in f['raw/var'] else f['var']; nm = v['feature_name']
genes = [x.decode() for x in (nm['categories'][:][nm['codes'][:]] if isinstance(nm, h5py.Group) else nm[:])]
g = f['raw/X']; ip = g['indptr'][:]; rows = np.flatnonzero(keep); dat, ind, ptr = [], [], [0]
for a in range(0, len(rows), 20000):
    rr = rows[a:a + 20000]; lo, hi = ip[rr[0]], ip[rr[-1] + 1]; d = g['data'][lo:hi]; i = g['indices'][lo:hi]
    for x in rr: dat.append(d[ip[x] - lo:ip[x + 1] - lo]); ind.append(i[ip[x] - lo:ip[x + 1] - lo]); ptr.append(ptr[-1] + ip[x + 1] - ip[x])
X = sp.csr_matrix((np.concatenate(dat).astype(np.float32), np.concatenate(ind), np.array(ptr)), shape=(len(rows), g.attrs['shape'][1]))
assert abs(X.data - np.round(X.data)).max() == 0 and X.shape[1] == len(genes)
S['cells'] = S['sample'].map(D.loc[keep, 'sample'].value_counts())
c = Cohort('covid_combat_2022', X, genes, D.loc[keep, ['sample', 'celltype', 'celltype_major']], S[['sample', 'patient', 'label', 'detail', 'site', 'cells', 'cells_total']],
           dict(citation='COMBAT Consortium, Cell (2022), doi:10.1016/j.cell.2022.01.012', source='CELLxGENE 0225d93a-1406-4bef-981a-4a72c699d294',
                label='Source: COVID_SEV or COVID_CRIT = 1; COVID_MILD or COVID_HCW_MILD = 0', note=f'one sample per patient; cells capped at {CAP} per sample, seed 0'))
save(c); print('saved', c.X.shape, 'patients', len(c.samples), c.samples.detail.value_counts().to_dict())
