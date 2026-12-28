"""Stephenson et al. 2021 (Nat Med, doi:10.1038/s41591-021-01329-2; CELLxGENE h5ad): PBMC of COVID-19 patients and controls, 10x 5'.
Kept: COVID-19 patients, first collection (D0), one sample per patient. Label = severity on the day of collection:
Severe or Critical = 1; Asymptomatic, Mild or Moderate = 0. Controls, LPS and non-COVID patients are dropped.
Severity is partly confounded with collection site (kept as a column). Cells capped at CAP per sample (seeded). Cell types = author_cell_type."""
import sys, os, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; f = h5py.File('raw/cellxgene/stephenson_covid.h5ad', 'r'); o = f['obs']
def cat(k):
    g = o[k]; return np.array([x.decode() for x in g['categories'][:]], dtype=object)[g['codes'][:]] if isinstance(g, h5py.Group) else g[:]
D = pd.DataFrame({'patient': cat('donor_id'), 'sample': cat('sample_id'), 'sev': cat('Status_on_day_collection_summary'), 'status': cat('Status'),
                  'day': cat('Collection_Day'), 'site': cat('Site'), 'celltype': cat('author_cell_type'), 'celltype_major': cat('initial_clustering')})
ok = (D.status == 'Covid') & (D.day == 'D0') & D.sev.isin(['Asymptomatic', 'Mild', 'Moderate', 'Severe', 'Critical'])
S = D[ok].groupby('sample').agg(patient=('patient', 'first'), detail=('sev', 'first'), n=('sev', 'nunique'), site=('site', 'first'), cells_total=('sev', 'size')).reset_index(); assert (S.n == 1).all()
S = S.sort_values('cells_total', ascending=False).drop_duplicates('patient'); S['label'] = S.detail.isin(['Severe', 'Critical']).astype(int)
r = np.random.default_rng(0); keep = np.zeros(len(D), bool); want = set(S['sample'])
for s, ix in D.groupby('sample').indices.items():
    if s in want: keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
v = f['raw/var'] if 'feature_name' in f['raw/var'] else f['var']; nm = v['feature_name']
genes = [x.decode() for x in (nm['categories'][:][nm['codes'][:]] if isinstance(nm, h5py.Group) else nm[:])]
g = f['raw/X']; ip = g['indptr'][:]; rows = np.flatnonzero(keep); dat, ind, ptr = [], [], [0]
for a in range(0, len(rows), 20000):                       # read contiguous spans of the file, keep the chosen rows
    rr = rows[a:a + 20000]; lo, hi = ip[rr[0]], ip[rr[-1] + 1]; d = g['data'][lo:hi]; i = g['indices'][lo:hi]
    for x in rr: dat.append(d[ip[x] - lo:ip[x + 1] - lo]); ind.append(i[ip[x] - lo:ip[x + 1] - lo]); ptr.append(ptr[-1] + ip[x + 1] - ip[x])
X = sp.csr_matrix((np.concatenate(dat).astype(np.float32), np.concatenate(ind), np.array(ptr)), shape=(len(rows), len(genes)))
assert abs(X.data - np.round(X.data)).max() == 0
S['cells'] = S['sample'].map(D.loc[keep, 'sample'].value_counts())
c = Cohort('covid_stephenson_2021', X, genes, D.loc[keep, ['sample', 'celltype', 'celltype_major']], S[['sample', 'patient', 'label', 'detail', 'site', 'cells', 'cells_total']],
           dict(citation='Stephenson et al., Nat Med (2021), doi:10.1038/s41591-021-01329-2', source='CELLxGENE fe2e847c-1602-4f1b-86a4-112e4dc7a8e3',
                label='severity at collection: Severe or Critical = 1; Asymptomatic, Mild or Moderate = 0', note=f'COVID-19 patients, D0 sample only; cells capped at {CAP} per sample, seed 0'))
save(c); print('saved', c.X.shape, 'patients', len(c.samples), c.samples.label.value_counts().to_dict(), pd.crosstab(c.samples.site, c.samples.label).to_dict())
