"""GEO GSE279904 (PMID 40691440, "Lymphoid subsets in the AML bone marrow microenvironment following chemotherapy induction"):
bone marrow aspirates of 22 AML patients collected POST-induction, 10x, one sample per patient.
Label = GEO sample field `response`: CR = 1, Refractory = 0.
The deposited h5 files are UNFILTERED Cell Ranger matrices (about 0.4-0.6 million barcodes each, empty droplets included) and
the series has no list of called cells, so cells are called here: barcodes with at least MIN_UMI UMIs and MIN_GENES detected genes.
raw/GSE279904/gsm_fields.txt is the GEO sample text (acc.cgi?acc=GSE279904&targ=gsm&form=text&view=brief).
Usage: python3 -P prep/untar_to.py raw/GSE279904/GSE279904_RAW.tar raw/GSE279904/extracted;  python3 -P prep/aml_gse279904.py"""
import sys, os, re, glob, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; MIN = 50; MIN_UMI = 1000; MIN_GENES = 300; G = []
for blk in open('raw/GSE279904/gsm_fields.txt').read().split('^SAMPLE = ')[1:]:
    d = dict(re.findall(r'!Sample_characteristics_ch1 = ([^:\n]+): (.*)', blk)); d['gsm'] = blk.split('\n')[0].strip(); d['title'] = re.search(r'!Sample_title = (.*)', blk).group(1); G.append(d)
S = pd.DataFrame(G); assert len(S) == 22 and set(S.response) == {'CR', 'Refractory'} and S.title.is_unique and (S.tissue == 'Bone Marrow').all()
S['sample'] = S.title; S['patient'] = S.title; S['label'] = (S.response == 'CR').astype(int)
r = np.random.default_rng(0); Xs, cells, genes, tot, nbc = [], [], None, {}, {}
for _, s in S.iterrows():
    p, = glob.glob(f'raw/GSE279904/extracted/{s.gsm}_*.h5'); m = h5py.File(p, 'r')['matrix']; ng, nb = m['shape'][:]; nm = m['features/name'][:].astype(str); assert (m['features/feature_type'][:] == b'Gene Expression').all()
    assert genes is None or (nm == genes).all(); genes = nm
    X = sp.csr_matrix((m['data'][:].astype(np.float32), m['indices'][:], m['indptr'][:]), shape=(nb, ng)); umi = np.asarray(X.sum(1)).ravel(); ok = np.flatnonzero((umi >= MIN_UMI) & (np.diff(X.indptr) >= MIN_GENES))
    tot[s['sample']] = len(ok); nbc[s['sample']] = int(nb); ix = ok if len(ok) <= CAP else np.sort(r.choice(ok, CAP, replace=False)); Xs.append(X[ix]); cells += [s['sample']] * len(ix); print(s['sample'], s.gsm, 'barcodes', nb, 'called', len(ok), 'median UMI of called', int(np.median(umi[ok])), flush=True); del X
X = sp.vstack(Xs).tocsr(); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0
u, inv = np.unique(genes, return_inverse=True); print('duplicate symbols summed:', len(genes) - len(u)); X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr()
S['cells_total'] = S['sample'].map(tot); S['barcodes_deposited'] = S['sample'].map(nbc); S = S[S.cells_total >= MIN].rename(columns={'response': 'detail', 'Sex': 'sex'})
c = Cohort('aml_gse279904', X, u, pd.DataFrame({'sample': cells}), S[['sample', 'patient', 'label', 'detail', 'treatment', 'age', 'sex', 'gsm', 'cells_total', 'barcodes_deposited']],
           dict(citation='PMID 40691440; GEO series GSE279904, "Lymphoid subsets in the AML bone marrow microenvironment following chemotherapy induction" (authors and journal not read; cite the GEO record)', source='GEO GSE279904 (GSE279904_RAW.tar, one 10x h5 per sample)',
                label='GEO sample field "response": CR = 1, Refractory = 0',
                timing='POST-treatment: bone marrow aspirates collected after induction chemotherapy (GEO series summary); no pre-treatment sample exists in the series, so the sample may reflect the response and not only predict it',
                treatment='induction chemotherapy, regimen differs by patient (samples.csv column treatment, as given in GEO)',
                note=f'The deposited matrices are unfiltered (all barcodes) and no list of called cells is deposited, so cells were called here with a fixed rule: at least {MIN_UMI} UMIs and {MIN_GENES} detected genes (cells_total = called cells, barcodes_deposited = all barcodes). This is our choice, not the authors\' filter; sample RO50236 has an unusually flat UMI curve (over 100,000 barcodes with 100+ UMIs), so its called cells may include ambient-rich droplets. Reference holds protein-coding genes only (20,030 features); duplicate gene symbols summed. No author cell types in GEO. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict()); print(c.samples[['sample', 'label', 'detail', 'treatment', 'cells_total']].to_string())
