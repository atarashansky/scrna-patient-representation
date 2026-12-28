"""Sade-Feldman et al. 2018 (GSE120575): CD45+ cells from melanoma tumours of patients on checkpoint therapy, Smart-seq2.
Sample = one biopsy (e.g. Pre_P1, Post_P1_2); label = the lesion's response given in the GEO metadata (Responder = 1).
The matrix is the authors' normalised expression, log2(TPM + 1), so meta has normalized and logged set and names the transform
("matrix": "log2p1_tpm", see spr/data.py; 2^x - 1 sums to about 1e6 per cell, docs/fm_preprocessing_audit.md section 6)."""
import gzip, sys, os, re, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
R = 'raw/GSE120575'
rows = []; on = False
for line in gzip.open(f'{R}/GSE120575_patient_ID_single_cells.txt.gz', 'rt', errors='replace'):
    p = line.rstrip('\n').split('\t')
    if p[0].startswith('Sample name'): on = True; continue
    if on and p[0].startswith('Sample ') and len(p) > 6: rows.append((p[1], p[4], p[5], p[6]))
M = pd.DataFrame(rows, columns=['cell', 'sample', 'response', 'therapy']).drop_duplicates('cell').set_index('cell')
with gzip.open(f'{R}/GSE120575_Sade_Feldman_melanoma_single_cells_TPM_GEO.txt.gz', 'rt') as f:
    cells = f.readline().rstrip('\n').split('\t')[1:]; f.readline(); genes, data, idx, ptr = [], [], [], [0]
    for line in f:
        p = line.rstrip('\n').split('\t'); v = np.array(p[1:len(cells) + 1], dtype=np.float32); nz = np.nonzero(v)[0]
        genes.append(p[0]); data.append(v[nz]); idx.append(nz); ptr.append(ptr[-1] + len(nz))
cells = [c for c in cells if c]; X = sp.csr_matrix((np.concatenate(data), np.concatenate(idx), ptr), shape=(len(genes), len(cells))).T.tocsr()
print('matrix', X.shape, 'max', X.max(), 'cells with metadata', sum(c in M.index for c in cells))
keep = np.array([c in M.index for c in cells]); X = X[keep]; cells = [c for c, k in zip(cells, keep) if k]; m = M.loc[cells]
S = m.groupby('sample').agg(response=('response', 'first'), nresp=('response', 'nunique'), therapy=('therapy', 'first'), cells=('response', 'size')).reset_index()
assert (S.nresp == 1).all(); S['patient'] = S['sample'].map(lambda s: re.search(r'P\d+', s).group(0)); S['timepoint'] = S['sample'].str.split('_').str[0]
S['label'] = (S.response.str.strip() == 'Responder').astype(int); print(S[['sample', 'patient', 'label', 'cells']].to_string()); print(S.label.value_counts().to_dict(), S.patient.nunique(), 'patients')
save(Cohort('sade_feldman_2018', X, genes, pd.DataFrame({'sample': m['sample'].to_numpy()}), S[['sample', 'patient', 'label', 'timepoint', 'therapy', 'cells']],
            dict(citation='Sade-Feldman et al., Cell 175, 998 (2018)', accession='GSE120575', normalized=True, logged=True, matrix='log2p1_tpm', label='lesion response from the GEO sample table (Responder = 1)')))
