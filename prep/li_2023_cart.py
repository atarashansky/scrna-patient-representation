"""Li et al. 2023 (Cancer Cell, doi:10.1016/j.ccell.2023.08.015; CELLxGENE h5ad): axi-cel CAR-T infusion products of 59 lymphoma
patients, 10x 5'. One sample per patient. Label = response3m: R = 1, NR = 0; unknown dropped. Cell types = cell_compartment.
Donors ac01..ac24 are the Deng 2020 cohort (GSE151511), so cart_deng_2020 must not be counted next to this cohort."""
import sys, os, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
f = h5py.File('raw/cellxgene/li2023_cart.h5ad', 'r'); o = f['obs']
cat = lambda k: np.array([x.decode() for x in o[k]['categories'][:]], dtype=object)[o[k]['codes'][:]]
D = pd.DataFrame({'sample': cat('donor_id'), 'resp': cat('response3m'), 'celltype': cat('cell_compartment')})
v = f['raw/var'] if 'feature_name' in f['raw/var'] else f['var']; nm = v['feature_name']
genes = [x.decode() for x in (nm['categories'][:][nm['codes'][:]] if isinstance(nm, h5py.Group) else nm[:])]
g = f['raw/X']; X = sp.csr_matrix((g['data'][:].astype(np.float32), g['indices'][:], g['indptr'][:]), shape=(len(D), len(genes)))
S = D.groupby('sample').agg(detail=('resp', 'first'), n=('resp', 'nunique'), cells=('resp', 'size')).reset_index(); assert (S.n == 1).all()
S = S[S.detail.isin(['R', 'NR'])]; S['label'] = (S.detail == 'R').astype(int); S['patient'] = S['sample']; keep = D['sample'].isin(S['sample']).to_numpy()
c = Cohort('cart_li_2023', X[keep], genes, D.loc[keep, ['sample', 'celltype']], S[['sample', 'patient', 'label', 'detail', 'cells']],
           dict(citation='Li et al., Cancer Cell (2023), doi:10.1016/j.ccell.2023.08.015', source='CELLxGENE d4ef92c4-19e6-468e-925f-52943000e482', label='response3m: R = 1, NR = 0'))
save(c); print('saved', c.X.shape, 'patients', len(c.samples), c.samples.label.value_counts().to_dict())
