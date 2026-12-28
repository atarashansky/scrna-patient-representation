"""python3 -P prep/h5ad_cohort.py prep/configs/<name>.json   Converts a CELLxGENE-style h5ad to the cohort format, driven by a config:
  name, file, citation, source, note
  sample, patient: obs columns (sample defaults to patient);  celltype, celltype_major: obs columns (optional)
  filter: {obs column: [allowed values]}      label: {"col": ..., "pos": [...], "neg": [...]}  (other values are dropped)
  one_per_patient: true keeps the sample with most cells per patient;  cap: cells per sample (seeded draw, default 2000)
Counts come from raw/X when present, else X; they must be integers."""
import sys, os, json, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
C = json.load(open(sys.argv[1])); f = h5py.File(C['file'], 'r'); o = f['obs']; CAP = C.get('cap', 2000)
def cat(k):
    g = o[k]
    if isinstance(g, h5py.Group): c = g['categories'][:]; return np.array([x.decode() if isinstance(x, bytes) else x for x in c], dtype=object)[g['codes'][:]]
    v = g[:]; return np.array([x.decode() if isinstance(x, bytes) else x for x in v], dtype=object) if v.dtype.kind in 'SO' else v
L = C['label']; cols = {'patient': C['patient'], 'sample': C.get('sample', C['patient']), 'lab': L['col']}
for k in ('celltype', 'celltype_major'):
    if C.get(k): cols[k] = C[k]
D = pd.DataFrame({k: cat(v) for k, v in cols.items()}); ok = D.lab.astype(str).isin([str(x) for x in L['pos'] + L['neg']])
for k, vals in C.get('filter', {}).items(): ok &= pd.Series(cat(k)).astype(str).isin([str(x) for x in vals]).to_numpy()
D['lab'] = D.lab.astype(str); S = D[ok].groupby('sample', observed=True).agg(patient=('patient', 'first'), detail=('lab', 'first'), n=('lab', 'nunique'), cells_total=('lab', 'size')).reset_index()
assert (S.n == 1).all(), 'a sample has more than one label value'
if C.get('one_per_patient'): S = S.sort_values('cells_total', ascending=False).drop_duplicates('patient')
S = S[S.cells_total >= C.get('min_cells', 50)]; S['label'] = S.detail.isin([str(x) for x in L['pos']]).astype(int)
r = np.random.default_rng(0); keep = np.zeros(len(D), bool); want = set(S['sample']); okv = ok.to_numpy()
for s, ix in D.groupby('sample', observed=True).indices.items():
    if s in want: ix = ix[okv[ix]]; keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
raw = 'raw' in f and isinstance(f['raw/X'], h5py.Group); v = f['raw/var'] if raw else f['var']; nm = v['feature_name'] if 'feature_name' in v else v[v.attrs.get('_index', '_index')]
genes = [x.decode() if isinstance(x, bytes) else x for x in (nm['categories'][:][nm['codes'][:]] if isinstance(nm, h5py.Group) else nm[:])]
g = f['raw/X'] if raw else f['X']; assert g.attrs.get('encoding-type', 'csr_matrix') == 'csr_matrix', g.attrs.get('encoding-type')
ip = g['indptr'][:]; rows = np.flatnonzero(keep); dat, ind, ptr = [], [], [0]
a = 0
while a < len(rows):                                              # kept rows are read in runs spanning at most 40,000 file rows, so memory stays bounded when few rows of a large file are kept
    e = a + int(np.searchsorted(rows[a:a + 20000], rows[a] + 40000)); rr = rows[a:e]; a = e; lo, hi = ip[rr[0]], ip[rr[-1] + 1]; d = g['data'][lo:hi]; i = g['indices'][lo:hi]
    for x in rr: dat.append(d[ip[x] - lo:ip[x + 1] - lo]); ind.append(i[ip[x] - lo:ip[x + 1] - lo]); ptr.append(ptr[-1] + ip[x + 1] - ip[x])
X = sp.csr_matrix((np.concatenate(dat).astype(np.float32), np.concatenate(ind), np.array(ptr)), shape=(len(rows), len(genes)))
assert abs(X.data[:2_000_000] - np.round(X.data[:2_000_000])).max() == 0, 'not raw counts'
S['cells'] = S['sample'].map(D.loc[keep, 'sample'].value_counts())
c = Cohort(C['name'], X, genes, D.loc[keep, [k for k in ('sample', 'celltype', 'celltype_major') if k in D]], S[['sample', 'patient', 'label', 'detail', 'cells', 'cells_total']],
           dict(citation=C.get('citation'), source=C.get('source'), label=f"{L['col']}: {L['pos']} = 1, {L['neg']} = 0", note=C.get('note', '') + f' cells capped at {CAP} per sample, seed 0'))
save(c); print('saved', c.name, c.X.shape, 'samples', len(c.samples), 'patients', c.samples.patient.nunique(), c.samples.detail.value_counts().to_dict())
