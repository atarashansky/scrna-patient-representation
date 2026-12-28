"""Li et al. 2024 (Nat Commun, doi:10.1038/s41467-024-51580-7; GEO GSE266546): inDrops scRNA-seq of terminal-ileum and ascending-colon
specimens from Crohn's disease patients and non-IBD controls (Vanderbilt). Task built here: histologically ACTIVE against INACTIVE
Crohn's disease in the terminal-ileum biopsy, the paper's own two groups (blinded pathologist grading: active = mild / moderate /
severe activity, inactive = normal_CD / quiescent). A severity label of the sampled tissue; non-IBD controls are dropped.

Files (open, GEO): GSE266546_Annotation_TI_Endoscopy.txt.gz (one row per QC-passed cell: barcode, SampleID, PatientID, Tissue,
Histology, Source, Celltypes) and GSE266546_Raw_counts_TI_Endoscopy.txt.gz (dense text, genes x cells, UMI counts).

Rules, all fixed without the label: terminal-ileum endoscopic biopsies only (the surgical resections are a different specimen type from
a different patient set, and the ascending-colon biopsies come from the same patients, so they must not become a second cohort); one
sample per patient = the one with most cells; samples under 50 cells dropped; 2,000 cells per sample (seed 0); duplicate symbols summed.
run = the part of SampleID before '-YX-' (the sequencing-core order number, our parsing; the only batch-like field in the deposit).
Usage: python3 -I prep/cd_li_2024.py [--dry] [--root DIR]     (writes DIR/cd_li_2024, default DIR = data)"""
import sys, os, gzip, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
DRY = '--dry' in sys.argv; ROOT = sys.argv[sys.argv.index('--root') + 1] if '--root' in sys.argv else 'data'
NAME, CAP, MIN, R = 'cd_li_2024', 2000, 50, 'raw/GSE266546/GSE266546_'; POS, NEG = ['Mild', 'Moderate', 'Severe'], ['Normal_CD', 'Quiescent']
A = pd.read_csv(R + 'Annotation_TI_Endoscopy.txt.gz', sep='\t', dtype=str); assert A.Barcodes.is_unique and set(A.Tissue) == {'Terminal Ileum'} and set(A.Source) == {'Endoscopy'}
assert (A.groupby('SampleID')[['PatientID', 'Histology']].nunique() == 1).all().all()
S = A.groupby('SampleID').agg(patient=('PatientID', 'first'), detail=('Histology', 'first'), cells_total=('Barcodes', 'size')).reset_index().rename(columns={'SampleID': 'sample'})
print('samples', len(S), 'patients', S.patient.nunique(), 'Histology of samples', S.detail.value_counts().to_dict())
S = S[S.detail.isin(POS + NEG)]; assert (S.groupby('patient').detail.nunique() == 1).all(), 'a patient has samples with different labels'
print('Crohn samples', len(S), 'patients', S.patient.nunique(), '; under', MIN, 'cells:', int((S.cells_total < MIN).sum())); S = S[S.cells_total >= MIN]
S = S.sort_values(['cells_total', 'sample'], ascending=[False, True]).drop_duplicates('patient').sort_values('sample').reset_index(drop=True)      # never reads the label
S['label'] = S.detail.isin(POS).astype(int); S['run'] = S['sample'].str.split('-YX-').str[0]; S['source'] = 'Endoscopy'
print(S.to_string()); print('class counts', S.label.value_counts().to_dict()); print('\nrun x label\n', pd.crosstab(S.run, S.label).to_string())
if DRY: sys.exit()
F = A[A.SampleID.isin(S['sample'])].reset_index(drop=True); r = np.random.default_rng(0); keep = np.zeros(len(F), bool)
for s, ix in sorted(F.groupby('SampleID').indices.items()): keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
K = F[keep].sort_values('SampleID', kind='stable')
f = gzip.open(R + 'Raw_counts_TI_Endoscopy.txt.gz', 'rt'); h = f.readline().rstrip('\n').split('\t'); assert len(set(h)) == len(h) == len(A) and set(h) == set(A.Barcodes), 'matrix columns are not the annotated cells'
pos = {b: i for i, b in enumerate(h)}; ci = np.array([pos[b] for b in K.Barcodes]); genes, rw, cl, vl = [], [], [], []
for i, line in enumerate(f):
    nm, b = line.rstrip('\n').split('\t', 1); v = np.array(b.split('\t'), dtype=np.float32); assert len(v) == len(h); v = v[ci]; nz = np.flatnonzero(v)
    genes.append(nm); rw.append(np.full(len(nz), i, np.int32)); cl.append(nz.astype(np.int32)); vl.append(v[nz])
    if i % 5000 == 0: print('genes read', i, flush=True)
X = sp.csr_matrix((np.concatenate(vl), (np.concatenate(cl), np.concatenate(rw))), shape=(len(K), len(genes)))
assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0, 'not raw integer counts'
u, inv = np.unique(genes, return_inverse=True); ndup = len(genes) - len(u); ng = len(genes)
if ndup: X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr(); genes = list(u)
S['cells'] = S['sample'].map(K.SampleID.value_counts()).to_numpy()
meta = dict(citation='Li et al., Nat Commun (2024), doi:10.1038/s41467-024-51580-7, PMID 39169060 (full text read at Europe PMC, PMC11339313)',
    source='GEO GSE266546: GSE266546_Annotation_TI_Endoscopy.txt.gz and GSE266546_Raw_counts_TI_Endoscopy.txt.gz',
    label=f'annotation column Histology of the terminal-ileum biopsy: {POS} = 1 (active Crohn\'s disease), {NEG} = 0 (inactive Crohn\'s disease); non-IBD controls dropped. The grouping is the paper\'s (Methods: H&E sections graded blind by a gastrointestinal pathologist as inactive (normal_CD, quiescent) or active (mild, moderate, severe)). A severity label of the sampled tissue, not an outcome',
    timing='not a treatment-response cohort: biopsy and grading are of the same specimen at one time. Paper (Results): 6% of the Crohn\'s patients were treatment naive, the rest on or after various treatments; the per-patient treatment table is Supplementary Data 1, which is not in GEO and was not read',
    treatment='mixed and not released per patient in GEO (see timing)', tissue='terminal ileum, endoscopic biopsy, all cells (epithelium-rich dissociation)',
    assay='inDrops (TruDrop library structure), cells; reads quantified with dropEst 0.8.6 (paper, Methods); one centre (Vanderbilt)',
    note=f'Cells are the authors\' QC-passed cells (paper: over 40% mitochondrial reads, under 500 UMIs, under 200 or over 6,000 genes removed, then clusters of empty droplets and doublets removed by hand; samples under 100 cells excluded). One sample per patient = the terminal-ileum endoscopy sample with most cells. The ascending-colon samples of the same patients (GSE266546_*_AC_Endoscopy) and the surgical specimens are not used and must not be added as a separate cohort (same patients). run = SampleID before -YX- (our parsing). Sex and age are not released per patient in GEO (paper, in aggregate: Crohn\'s patients 63% female, age 18-75). celltype = the authors\' Celltypes; their LND class is the cell type the paper reports as expanded in active disease. {ng:,} genes as deposited; {ndup} duplicate gene symbols summed. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped.',
    converter='prep/cd_li_2024.py')
c = Cohort(NAME, X, genes, pd.DataFrame({'sample': K.SampleID.to_numpy(), 'celltype': K.Celltypes.to_numpy()}), S[['sample', 'patient', 'label', 'detail', 'run', 'source', 'cells_total', 'cells']], meta)
save(c, ROOT); print('saved', ROOT, c.name, c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), 'max count', X.data.max(), 'duplicates summed', ndup)
