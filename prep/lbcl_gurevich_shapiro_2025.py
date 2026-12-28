"""Gurevich-Shapiro et al. 2025 (Cancer Res; GEO GSE267097): CD45+ PBMC at leukapheresis (before CD19 CAR-T) of 57 DLBCL
patients plus 11 healthy donors, 10x with sample hashing. Label = column `response_3m` per `Patient_ID` in
GSE267097_GEO_metadata.tsv.gz (R = 1, NR = 0; `???` and Healthy dropped). The cell-to-patient assignment and the cell types
(`annotated_clusters`, `broad_cluster_annotation`) come from the same table; counts come from the per-library 10x matrices
inside RAW.tar (read in place, nothing is extracted; the .rds is not used). One sample per patient.
Usage: python3 -P prep/lbcl_gurevich_shapiro_2025.py"""
import sys, os, gzip, tarfile, numpy as np, pandas as pd, scipy.sparse as sp, scipy.io as sio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; R = 'raw/GSE267097/'; M = pd.read_csv(R + 'GSE267097_GEO_metadata.tsv.gz', sep='\t', index_col=0); assert (M.groupby('Patient_ID').response_3m.nunique() == 1).all()
M.index = M.Library + '_' + M.BARCODE; assert M.index.is_unique; P = M.groupby('Patient_ID').response_3m.first(); print('donors', len(P), P.value_counts().to_dict(), '| response_1m_or_3m', M.groupby('Patient_ID').response_1m_or_3m.first().value_counts().to_dict())
M = M[M.response_3m.isin(['R', 'NR'])]; r = np.random.default_rng(0); keep = np.zeros(len(M), bool)
for p, ix in sorted(M.groupby('Patient_ID').indices.items()): keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
K = M[keep]; t = tarfile.open(R + 'GSE267097_RAW.tar'); mem = {m.name.split('_', 1)[1]: m for m in t.getmembers()}; Xs, cells, genes = [], [], None
for lib in sorted(K.Library.unique()):
    bc = pd.read_csv(gzip.open(t.extractfile(mem[lib + '_barcodes.tsv.gz']), 'rt'), header=None)[0].to_numpy(); F = pd.read_csv(gzip.open(t.extractfile(mem[lib + '_features.tsv.gz']), 'rt'), sep='\t', header=None)
    A = sio.mmread(gzip.open(t.extractfile(mem[lib + '_matrix.mtx.gz']), 'rb')).tocsc(); assert A.shape == (len(F), len(bc)); want = K.BARCODE[K.Library == lib].to_numpy(); pos = pd.Series(np.arange(len(bc)), index=bc)
    assert pos.index.is_unique and np.isin(want, bc).all(); ge = (F[2] == 'Gene Expression').to_numpy(); g = F[1][ge].tolist()
    if genes is None: genes = g
    assert g == genes; Xs.append(A[:, pos[want].to_numpy()][ge].T.tocsr().astype(np.float32)); cells += list(lib + '_' + want); d = np.asarray(Xs[-1].sum(1)).ravel() - K.nCount_RNA[K.Library == lib].to_numpy(); nf = (Xs[-1] > 0).sum(1).A1 - K.nFeature_RNA[K.Library == lib].to_numpy()
    print(lib, 'barcodes', len(bc), 'features', len(F), 'kept cells', len(want), '| row sum - nCount_RNA: exact', round(float((d == 0).mean()), 3), 'min', d.min(), 'max', d.max(), '| genes - nFeature_RNA: min', nf.min(), 'max', nf.max(), 'r', round(float(np.corrcoef(d + K.nCount_RNA[K.Library == lib].to_numpy(), K.nCount_RNA[K.Library == lib].to_numpy())[0, 1]), 5), flush=True); del A
X = sp.vstack(Xs).tocsr(); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0; K = K.loc[cells]
u, inv = np.unique(genes, return_inverse=True)                                  # sum duplicated gene symbols
if len(u) < len(genes): print('duplicate symbols summed:', len(genes) - len(u)); X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr(); genes = list(u)
print('max |row sum - nCount_RNA|', np.abs(np.asarray(X.sum(1)).ravel() - K.nCount_RNA.to_numpy()).max())
C = pd.DataFrame({'sample': K.Patient_ID.to_numpy(), 'celltype': K.annotated_clusters.to_numpy(), 'celltype_major': K.broad_cluster_annotation.to_numpy()})
S = M.groupby('Patient_ID').agg(detail=('response_3m', 'first'), response_1m_or_3m=('response_1m_or_3m', 'first'), product=('Product', 'first'), cart_type=('CART_Type', 'first'), library=('Library', lambda x: '|'.join(sorted(set(x)))), cells_total=('BARCODE', 'size')).reset_index().rename(columns={'Patient_ID': 'sample'})
S['patient'] = S['sample']; S['label'] = (S.detail == 'R').astype(int); S['timepoint'] = 'Leukapheresis'; S['cells'] = S['sample'].map(C['sample'].value_counts()).to_numpy()
c = Cohort('lbcl_gurevich_shapiro_2025', X, genes, C, S[['sample', 'patient', 'label', 'detail', 'response_1m_or_3m', 'timepoint', 'product', 'cart_type', 'library', 'cells', 'cells_total']],
           dict(citation='Gurevich-Shapiro et al., Cancer Res (2025), doi:10.1158/0008-5472.CAN-25-3596, PMID 41071708', source='GEO GSE267097 (GSE267097_RAW.tar per-library 10x matrices, GSE267097_GEO_metadata.tsv.gz)',
                label='column `response_3m` (response 3 months after CAR-T) per `Patient_ID` in GSE267097_GEO_metadata.tsv.gz: R = 1, NR = 0; patients with `???` and the healthy donors are dropped. `response_1m_or_3m` is kept as a column',
                timing='pre-treatment: PBMC at leukapheresis, one sample per patient', treatment='CD19 CAR-T: axi-cel (Axi-*), tisa-cel (Tis-*) or a point-of-care product (Poc-*); see columns product, cart_type',
                note=f'CD45+ PBMC, hashed libraries: a sample is the set of cells the authors assign to a patient (post-QC metadata table); celltype = annotated_clusters, celltype_major = broad_cluster_annotation; counts are the Cell Ranger matrices (33,694 gene features; 34 duplicated symbols summed): per-cell totals exceed the metadata nCount_RNA by a small amount in every cell (r > 0.9998 per library; cause not determined, the authors\' object probably holds fewer genes); cells capped at {CAP} per sample, seed 0'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), 'max count', X.data.max()); print(c.samples.to_string())
