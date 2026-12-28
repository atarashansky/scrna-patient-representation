"""Zhang C et al. 2024 (Cell Rep Med, NEOTIDE / CTONG2104; GEO GSE241934): resected NSCLC after neoadjuvant anti-PD-1 plus
chemotherapy; 34 real-world patients (`Real`, EGFR wild-type) and 11 patients of the trial arm (`IIT`, EGFR-mutant, sintilimab).
Label = column `Pathological Response` of GSE241934_Real_Meta.txt.gz / GSE241934_IIT_Meta.txt.gz, one value per patient:
MPR and pCR = 1 (major pathological response; pCR is its complete subset), non-MPR = 0. All samples are POST-treatment
(surgical specimen); one sample per patient. The two matrices are MatrixMarket genes x cells, read as a stream.
Usage: python3 -P prep/nsclc_zhang_2024.py"""
import sys, os, gzip, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; R = 'raw/GSE241934/GSE241934_'; r = np.random.default_rng(0); Xs, Cs, Ss, genes = [], [], [], None
for arm, bcf in (('Real', 'RWC'), ('IIT', 'IIT')):
    M = pd.read_csv(f'{R}{arm}_Meta.txt.gz', sep='\t'); bc = pd.read_csv(f'{R}{bcf}_barcodes.tsv.gz', header=None)[0].to_numpy(); F = pd.read_csv(f'{R}{bcf}_features.tsv.gz', sep='\t', header=None)
    assert (M.cellID.to_numpy() == bc).all() and (M['orig.ident'] == M.sampleID).all() and (M.groupby('sampleID')['Pathological Response'].nunique() == 1).all() and (F[2] == 'Gene Expression').all()
    keep = np.zeros(len(M), bool)
    for p, ix in sorted(M.groupby('sampleID').indices.items()): keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
    new = np.cumsum(keep) - 1; f = gzip.open(f'{R}{arm}_Matrix.mtx.gz', 'rt'); assert f.readline().startswith('%%MatrixMarket matrix coordinate integer general'); ng, nc, nnz = map(int, f.readline().split()); assert (ng, nc) == (len(F), len(M))
    gi, ci, vv, seen = [], [], [], 0
    for ch in pd.read_csv(f, sep=' ', header=None, names=['g', 'c', 'v'], dtype=np.int32, chunksize=20_000_000):
        seen += len(ch); k = keep[ch.c.to_numpy() - 1]; gi.append(ch.g.to_numpy()[k] - 1); ci.append(new[ch.c.to_numpy()[k] - 1].astype(np.int32)); vv.append(ch.v.to_numpy()[k].astype(np.float32)); print(arm, seen, flush=True)
    assert seen == nnz; X = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ci), np.concatenate(gi))), shape=(int(keep.sum()), ng)); K = M[keep]
    print(arm, 'max |row sum - nCount_RNA|', np.abs(np.asarray(X.sum(1)).ravel() - K.nCount_RNA.to_numpy()).max())
    if genes is None: genes = F[1].tolist()
    assert F[1].tolist() == genes; Xs.append(X); Cs.append(pd.DataFrame({'sample': K.sampleID.to_numpy(), 'celltype': K['cell.type'].fillna(K.major_cell_type).to_numpy(), 'celltype_major': K.major_cell_type.to_numpy()}))
    S = M.groupby('sampleID').agg(detail=('Pathological Response', 'first'), response_rate=('Pathological Response Rate', 'first'), pd1=('PD1', 'first'), cycles=('Cycles', 'first'), histology=('Histology', 'first'), egfr=('EGFR', 'first'), cells_total=('cellID', 'size')).reset_index().rename(columns={'sampleID': 'sample'})
    S['study'] = arm; S['cells'] = S['sample'].map(Cs[-1]['sample'].value_counts()).to_numpy(); Ss.append(S)
X = sp.vstack(Xs).tocsr(); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0; S = pd.concat(Ss, ignore_index=True); assert S['sample'].is_unique and set(S.detail) <= {'MPR', 'pCR', 'non-MPR'}
u, inv = np.unique(genes, return_inverse=True)                                  # sum duplicated gene symbols
if len(u) < len(genes): print('duplicate symbols summed:', len(genes) - len(u)); X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr(); genes = list(u)
S['patient'] = S['sample']; S['label'] = S.detail.isin(['MPR', 'pCR']).astype(int); S['timepoint'] = 'post-treatment (surgery)'
c = Cohort('nsclc_zhang_2024', X, genes, pd.concat(Cs, ignore_index=True), S[['sample', 'patient', 'label', 'detail', 'study', 'timepoint', 'response_rate', 'pd1', 'cycles', 'histology', 'egfr', 'cells', 'cells_total']],
           dict(citation='Zhang C et al., Cell Rep Med (2024), doi:10.1016/j.xcrm.2024.101615, PMID 38897205 (NEOTIDE / CTONG2104)', source='GEO GSE241934 (Real_Matrix.mtx.gz + Real_Meta.txt.gz + RWC_barcodes/features; IIT_Matrix.mtx.gz + IIT_Meta.txt.gz + IIT_barcodes/features)',
                label='column `Pathological Response` in the two Meta tables (one value per patient): MPR and pCR = 1, non-MPR = 0 (pCR merged into MPR, the usual definition of major pathological response); the three-class value is in samples.csv `detail`, the continuous `Pathological Response Rate` in `response_rate` (as given, not cleaned)',
                timing='POST-treatment only: resected tumour after neoadjuvant therapy; no pre-treatment sample exists in the series. One sample per patient', treatment='neoadjuvant anti-PD-1 (column pd1) plus chemotherapy; study = Real (real-world cohort) or IIT (trial arm, EGFR-mutant, sintilimab)',
                note=f'two arms deposited as separate matrices with the same gene list (column study); celltype = cell.type, or major_cell_type where the authors give no subtype (Fibro, Endo, Epi); celltype_major = major_cell_type; cells capped at {CAP} per sample, seed 0'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), pd.crosstab(c.samples.study, c.samples.detail).to_dict(), 'max count', X.data.max()); print(c.samples[['sample', 'label', 'detail', 'study', 'cells', 'cells_total']].to_string())
