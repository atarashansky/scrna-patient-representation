"""python3 -P prep/inspect_h5ad.py <file.h5ad> [donor column]   obs columns, and for each low-cardinality column the number of donors per value."""
import sys, h5py, numpy as np, pandas as pd
f = h5py.File(sys.argv[1], 'r'); o = f['obs']; don = sys.argv[2] if len(sys.argv) > 2 else 'donor_id'
def cat(k):
    g = o[k]
    if isinstance(g, h5py.Group): c = g['categories'][:]; return np.array([x.decode() if isinstance(x, bytes) else x for x in c], dtype=object)[g['codes'][:]]
    return g[:]
print('X', f['X'].attrs.get('shape'), 'raw' in f and f['raw/X'].attrs.get('shape'), 'layers', list(f['layers'].keys()) if 'layers' in f else None)
ks = [k for k in o.keys() if isinstance(o[k], h5py.Group) and 'categories' in o[k] and len(o[k]['categories']) < 600 and 'ontology' not in k]
D = pd.DataFrame({k: cat(k) for k in ks}); print(D.nunique().to_string())
for k in D.columns:
    if 2 <= D[k].nunique() <= 14 and k != don: print(D.groupby(k, observed=True)[don].nunique().to_string(), '\n')
X = f['raw/X'] if 'raw' in f else f['X']; print('first values', X['data'][:12] if isinstance(X, h5py.Group) else X[0, :12])
