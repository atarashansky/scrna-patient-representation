"""Deng et al. 2020 (GSE151511): axi-cel CAR-T infusion products of 24 lymphoma patients, 10x 5'. One sample per patient.
Label from the GEO sample field "3mo pet/ct": CR = 1; PD and PR = 0; NE (not evaluable) dropped."""
import sys, os, io, re, tarfile, gzip, numpy as np, pandas as pd, scipy.sparse as sp, scipy.io
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
R = 'raw/GSE151511'; lab = {}; cur = None
for l in open(f'{R}/gsm_fields.txt'):
    if l.startswith('^SAMPLE'): cur = l.split('=')[1].strip()
    elif 'pet/ct:' in l: lab[cur] = l.split('pet/ct:')[1].strip()
t = tarfile.open(f'{R}/GSE151511_RAW.tar'); Xs, cells, S, genes = [], [], [], None
for m in t.getmembers():
    gsm = m.name.split('_')[0]; inner = tarfile.open(fileobj=io.BytesIO(t.extractfile(m).read()), mode='r:gz'); files = {os.path.basename(x.name): x for x in inner.getmembers() if x.isfile()}
    rd = lambda k: inner.extractfile(files[[f for f in files if k in f][0]]).read()
    raw = rd('matrix.mtx'); raw = gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else raw; M = scipy.io.mmread(io.BytesIO(raw)).T.tocsr().astype(np.float32)
    gt = rd('genes') if any('genes' in f for f in files) else rd('features'); gt = gzip.decompress(gt) if gt[:2] == b'\x1f\x8b' else gt; g = [x.split('\t')[1] for x in gt.decode().strip().split('\n')]
    if genes is None: genes = g
    assert g == genes; keep = np.asarray(M.sum(1)).ravel() >= 500; M = M[keep]
    print(gsm, lab.get(gsm), M.shape, flush=True); Xs.append(M); cells += [gsm] * M.shape[0]; S.append((gsm, lab.get(gsm), M.shape[0]))
S = pd.DataFrame(S, columns=['sample', 'detail', 'cells']); S['patient'] = S['sample']; S = S[S.detail.isin(['CR', 'PD', 'PR'])]; S['label'] = (S.detail == 'CR').astype(int)
c = Cohort('cart_deng_2020', sp.vstack(Xs).tocsr(), genes, pd.DataFrame({'sample': cells}), S[['sample', 'patient', 'label', 'detail', 'cells']],
           dict(citation='Deng et al., Nat Med 26, 1878 (2020), doi:10.1038/s41591-020-1061-7', accession='GSE151511', label='3-month PET/CT: CR = 1, PD or PR = 0; cells with fewer than 500 counts removed'))
save(c); print('saved', c.X.shape, c.samples.label.value_counts().to_dict())
