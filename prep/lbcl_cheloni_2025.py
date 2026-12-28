"""Cheloni et al. 2025 (Nat Commun; GEO GSE290722): PBMC of 32 large B-cell lymphoma patients treated with axi-cel (ZUMA-1),
at leukapheresis and 4 weeks / 6 months / 12 months after infusion. Label = column `Response` per `Patient_ID` in
GSE290722_metadata.csv.gz: LtR (durable remission, > 1 year) = 1 against R (response followed by early relapse) and NR
(refractory) = 0; `Unknown` is dropped. Only the leukapheresis (pre-treatment) sample of each patient is kept. Cells are those
in the authors' metadata table, without the cells they call Doublets. Each sample is a dense genes x cells csv inside RAW.tar
(read in place, nothing is extracted), with the gene symbol in the last column.
Usage: python3 -P prep/lbcl_cheloni_2025.py"""
import sys, os, gzip, tarfile, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; R = 'raw/GSE290722/'; M = pd.read_csv(R + 'GSE290722_metadata.csv.gz', sep=' '); assert (M.groupby('Patient_ID').Response.nunique() == 1).all() and M.Patient_ID.nunique() == 32
print('patients per Response', M.groupby('Patient_ID').Response.first().value_counts().to_dict())
M = M[(M.TimePoint_Final == 'Leukapheresis') & M.Response.isin(['LtR', 'R', 'NR']) & (M.Compartment != 'Doublets')].set_index('Cell.id'); assert (M.groupby('Patient_ID')['orig.ident'].nunique() == 1).all()
r = np.random.default_rng(0); keep = set()
for p, ix in sorted(M.groupby('Patient_ID').indices.items()): keep.update(M.index[ix if len(ix) <= CAP else np.sort(r.choice(ix, CAP, replace=False))])
t = tarfile.open(R + 'GSE290722_RAW.tar'); Xs, cells, genes = [], [], None
for m in t.getmembers():
    a = m.name.split('_', 2)                                                   # GSMxxxx_P1_Leukapheresis_rna.csv.gz
    if not m.name.endswith('_Leukapheresis_rna.csv.gz') or a[1] not in set(M.Patient_ID): continue
    f = gzip.open(t.extractfile(m), 'rt'); h = [x.strip('"') for x in f.readline().rstrip('\n').split(',')]; assert h[-1] == 'Gene'; h = np.array(h[:-1])
    ki = np.flatnonzero([c in keep for c in h]); assert (M.loc[h[ki], 'Patient_ID'] == a[1]).all(); g, cols, rws, vals = [], [], [], []
    for i, line in enumerate(f):
        b, name = line.rstrip('\n').rsplit(',', 1); v = np.fromstring(b, dtype=np.float32, sep=','); assert len(v) == len(h); v = v[ki]; nz = np.flatnonzero(v)
        g.append(name.strip('"')); rws.append(np.full(len(nz), i, np.int32)); cols.append(nz.astype(np.int32)); vals.append(v[nz])
    if genes is None: genes = g
    assert g == genes; Xs.append(sp.csr_matrix((np.concatenate(vals), (np.concatenate(cols), np.concatenate(rws))), shape=(len(ki), len(g)))); cells += list(h[ki])
    print(m.name, 'cells in file', len(h), 'kept', len(ki), 'in metadata for patient', int((M.Patient_ID == a[1]).sum()), flush=True)
X = sp.vstack(Xs).tocsr(); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0; print('missing kept cells', len(keep - set(cells)))
u, inv = np.unique(genes, return_inverse=True)                                  # sum duplicated gene symbols
if len(u) < len(genes): print('duplicate symbols summed:', len(genes) - len(u)); X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr(); genes = list(u)
K = M.loc[cells]; C = pd.DataFrame({'sample': (K.Patient_ID + '_Leukapheresis').to_numpy(), 'celltype': K.Alias.to_numpy(), 'celltype_major': K.Compartment.to_numpy()})
print('max |row sum - nCount_RNA|', np.abs(np.asarray(X.sum(1)).ravel() - K.nCount_RNA.to_numpy()).max())
S = M.groupby('Patient_ID').agg(detail=('Response', 'first'), library=('orig.ident', 'first'), chip=('chip', 'first'), cells_total=('Response', 'size')).reset_index().rename(columns={'Patient_ID': 'patient'})
S['sample'] = S.patient + '_Leukapheresis'; S['label'] = (S.detail == 'LtR').astype(int); S['timepoint'] = 'Leukapheresis'; S['cells'] = S['sample'].map(C['sample'].value_counts()).to_numpy()
c = Cohort('lbcl_cheloni_2025', X, genes, C, S[['sample', 'patient', 'label', 'detail', 'timepoint', 'chip', 'library', 'cells', 'cells_total']],
           dict(citation='Cheloni et al., Nat Commun (2025), doi:10.1038/s41467-025-59904-x, PMID 40410132', source='GEO GSE290722 (GSE290722_RAW.tar per-sample *_rna.csv.gz, GSE290722_metadata.csv.gz)',
                label='column `Response` per `Patient_ID` in GSE290722_metadata.csv.gz: LtR = 1, R and NR = 0; Unknown (3 patients) dropped. Per the GEO series summary the groups are durable remission > 1 year (LtR), early relapse < 6 months (R) and refractory disease (NR). The source analyses three groups; the binary merge (durable remission against the rest) is ours, the three-class value is in samples.csv `detail`',
                timing='pre-treatment: leukapheresis PBMC only (Days = 0), one sample per patient; the 4-week, 6-month and 12-month samples are dropped', treatment='axicabtagene ciloleucel (CD19 CAR-T), ZUMA-1',
                note=f'cells = those in the authors\' metadata (post-QC), without Compartment "Doublets"; celltype = Alias, celltype_major = Compartment; 10x chip (column chip) is partly aligned with outcome (e.g. four NR patients share chip P): check batch confounding; cells capped at {CAP} per sample, seed 0'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), c.samples.detail.value_counts().to_dict(), 'max count', X.data.max()); print(c.samples.to_string())
