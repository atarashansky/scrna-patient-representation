"""GEO GSE277937 (PMID 42275255, "Single-cell RNA sequencing of ide-cel infusion product [scRNAseq]"): idecabtagene vicleucel
(BCMA CAR-T) infusion products of 40 multiple-myeloma patients, bag washout, 10x 5', one product per patient.
Label = GEO sample field `9 month_response`: DR = 1, NDR = 0 (the record does not expand the abbreviations).
Per-sample Cell Ranger 7.1 filtered matrices (barcodes / features / matrix); reference = GRCh38 plus the CAR constructs,
which appear as two extra features named Abecma and Carvykti.
raw/GSE277937/gsm_fields.txt is the GEO sample text (acc.cgi?acc=GSE277937&targ=gsm&form=text&view=brief).
Usage: python3 -P prep/untar_to.py raw/GSE277937/GSE277937_RAW.tar raw/GSE277937/extracted;  python3 -P prep/mm_idecel_gse277937.py"""
import sys, os, re, glob, gzip, numpy as np, pandas as pd, scipy.sparse as sp, scipy.io
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; MIN = 50; G = []
for blk in open('raw/GSE277937/gsm_fields.txt').read().split('^SAMPLE = ')[1:]:
    d = dict(re.findall(r'!Sample_characteristics_ch1 = ([^:\n]+): (.*)', blk)); d['gsm'] = blk.split('\n')[0].strip(); d['title'] = re.search(r'!Sample_title = (.*)', blk).group(1); G.append(d)
S = pd.DataFrame(G); assert len(S) == 40 and set(S['9 month_response']) == {'DR', 'NDR'} and (S.tissue == 'IP').all() and (S['product received'] == 'ide-cel').all()
S['sample'] = S.title.str.extract(r'^(CAR-\d+), scRNAseq$')[0]; S['patient'] = S['sample']; S['label'] = (S['9 month_response'] == 'DR').astype(int); assert S['sample'].notna().all() and S['sample'].is_unique
r = np.random.default_rng(0); Xs, cells, genes, tot = [], [], None, {}
for _, s in S.iterrows():
    p, = glob.glob(f"raw/GSE277937/extracted/{s.gsm}_{s['sample']}_matrix.mtx.gz"); b = p[:-len('matrix.mtx.gz')]
    F = pd.read_csv(b + 'features.tsv.gz', sep='\t', header=None); bc = pd.read_csv(b + 'barcodes.tsv.gz', header=None)[0]; X = sp.csr_matrix(scipy.io.mmread(gzip.open(p)).T, dtype=np.float32)
    assert X.shape == (len(bc), len(F)) and (genes is None or (F[1].to_numpy() == genes).all()) and (F[2] == 'Gene Expression').all(); genes = F[1].to_numpy().astype(str); ids = F[0].to_numpy(); tot[s['sample']] = len(bc)
    ix = np.arange(len(bc)) if len(bc) <= CAP else np.sort(r.choice(len(bc), CAP, replace=False)); Xs.append(X[ix]); cells += [s['sample']] * len(ix); print(s['sample'], s.gsm, X.shape, 'median UMI', int(np.median(np.asarray(X.sum(1)).ravel())), flush=True); del X
X = sp.vstack(Xs).tocsr(); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0; print('non-ENSG features', [g for g, i in zip(genes, ids) if not i.startswith('ENSG')])
u, inv = np.unique(genes, return_inverse=True); print('duplicate symbols summed:', len(genes) - len(u)); X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr()
S['cells_total'] = S['sample'].map(tot); S = S[S.cells_total >= MIN].rename(columns={'9 month_response': 'detail'})
c = Cohort('mm_idecel_gse277937', X, u, pd.DataFrame({'sample': cells}), S[['sample', 'patient', 'label', 'detail', 'gsm', 'cells_total']],
           dict(citation='PMID 42275255; GEO series GSE277937, "Single-cell RNA sequencing of ide-cel infusion product [scRNAseq]" (authors and journal not read; cite the GEO record)', source='GEO GSE277937 (GSE277937_RAW.tar, per-sample barcodes / features / matrix)',
                label='GEO sample field "9 month_response": DR = 1, NDR = 0. The GEO record does not expand DR / NDR (presumably durable vs non-durable response at 9 months; not confirmed against the paper)',
                timing='pre-treatment: the sample is the infusion product itself (bag washout), i.e. before infusion', treatment='idecabtagene vicleucel (ide-cel, BCMA CAR-T), multiple myeloma',
                note=f'Sample = manufactured CAR-T product, not patient tissue. One product per patient is inferred from the sample titles (CAR-<id>); GEO has no patient-id field. Cell Ranger 7.1 filtered matrices with a GRCh38 reference extended by the CAR constructs: the features "Abecma" and "Carvykti" are transgene counts and are kept as genes. No author cell types in GEO. Duplicate gene symbols summed. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict()); print(c.samples[['sample', 'label', 'detail', 'cells_total']].to_string())
