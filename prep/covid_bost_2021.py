"""Bost et al. 2021 (Nat Commun, doi:10.1038/s41467-021-21702-6; GEO GSE157344): blood (and BAL, not used) of COVID-19 patients,
10x 3' v3.1, one blood sample per subject. Kept: blood samples with GEO `clinic status` = Severe COVID and a `clinical outcome`.
Label = GEO sample field `clinical outcome`: Alive = 1, Dead = 0 (NA dropped: mild COVID and healthy controls).
raw/GSE157344/gsm_fields.txt is the GEO sample text (acc.cgi?acc=GSE157344&targ=gsm&form=text&view=brief).
Usage: python3 -P prep/untar_to.py raw/GSE157344/GSE157344_RAW.tar raw/GSE157344/extracted Sangue;  python3 -P prep/covid_bost_2021.py"""
import sys, os, re, glob, gzip, io, tarfile, numpy as np, pandas as pd, scipy.sparse as sp, scipy.io
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; G = []
for blk in open('raw/GSE157344/gsm_fields.txt').read().split('^SAMPLE = ')[1:]:
    d = dict(re.findall(r'!Sample_characteristics_ch1 = ([^:\n]+): (.*)', blk)); d['gsm'] = blk.split('\n')[0].strip(); d['title'] = re.search(r'!Sample_title = (.*)', blk).group(1); G.append(d)
G = pd.DataFrame(G); S = G[(G.tissue == 'Blood') & (G['clinic status'] == 'Severe COVID') & G['clinical outcome'].isin(['Alive', 'Dead'])].copy()
S['sample'] = S.title; S['patient'] = S['subject id'].str.replace(' ', '_'); S['label'] = (S['clinical outcome'] == 'Alive').astype(int); assert S.patient.is_unique
r = np.random.default_rng(0); Xs, cells, genes, tot = [], [], None, {}
for _, s in S.iterrows():
    p, = glob.glob(f'raw/GSE157344/extracted/{s.gsm}_*'); t = tarfile.open(p); m = {x.name.split('/')[-1].split('.')[0]: x for x in t if x.isfile()}
    rd = lambda k: gzip.open(io.BytesIO(t.extractfile(m[k]).read()))
    F = pd.read_csv(rd('features'), sep='\t', header=None); bc = pd.read_csv(rd('barcodes'), header=None)[0]; X = sp.csr_matrix(scipy.io.mmread(rd('matrix')).T, dtype=np.float32)
    assert X.shape == (len(bc), len(F)) and (genes is None or (F[1].to_numpy() == genes).all()); genes = F[1].to_numpy(); ftype = F[2].to_numpy(); ids = F[0].to_numpy(); tot[s['sample']] = len(bc)
    ix = np.arange(len(bc)) if len(bc) <= CAP else np.sort(r.choice(len(bc), CAP, replace=False)); Xs.append(X[ix]); cells += [s['sample']] * len(ix); print(s['sample'], s.gsm, X.shape, flush=True)
X = sp.vstack(Xs).tocsr(); assert abs(X.data - np.round(X.data)).max() == 0; print('feature types', pd.Series(ftype).value_counts().to_dict(), 'non-ENSG', [g for g, i in zip(genes, ids) if not i.startswith('ENSG')][:40])
u, inv = np.unique(genes, return_inverse=True); print('duplicate symbols summed:', len(genes) - len(u)); X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr()
S['cells_total'] = S['sample'].map(tot); S = S.rename(columns={'clinical outcome': 'detail', 'sofa score': 'sofa', 'Sex': 'sex'})
c = Cohort('covid_bost_2021', X, u, pd.DataFrame({'sample': cells}), S[['sample', 'patient', 'label', 'detail', 'sofa', 'age', 'sex', 'gsm', 'cells_total']],
           dict(citation='Bost et al., Nat Commun (2021), doi:10.1038/s41467-021-21702-6, PMID 33674591', source='GEO GSE157344',
                label='GEO sample field "clinical outcome": Alive = 1, Dead = 0; samples with NA dropped; restricted to "clinic status" = Severe COVID',
                timing='not a treatment cohort: one blood sample per patient taken during hospitalisation for severe COVID-19, before the outcome',
                note=f'Blood only (BAL samples not used). Subject "Patient 4" (GEO: clinic status Healthy control, yet outcome Alive, SOFA 7 and a BAL sample) is excluded because its fields contradict each other. Cell Ranger filtered matrices, no author cell types in GEO. Duplicate gene symbols summed. Cells capped at {CAP} per sample, seed 0'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict()); print(c.samples[['sample', 'label', 'cells_total']].to_string())
