"""GEO GSE178404 (PMID 34529726, "Identification of immune correlates of fatal outcomes in critically ill COVID-19 patients"):
PBMC of 24 ICU patients (12 COVID-19, 12 influenza), Seq-Well S^3, one sample per patient, Drop-seq pipeline (hg19).
Label = GEO sample field `survival outcome`: Yes = 1 (survived), No = 0 (died).
Each sample is a dense genes x barcodes text table of UMI counts with its own gene list (union taken, absent genes = 0).
raw/GSE178404/gsm_fields.txt is the GEO sample text (acc.cgi?acc=GSE178404&targ=gsm&form=text&view=brief).
Usage: python3 -P prep/untar_to.py raw/GSE178404/GSE178404_RAW.tar raw/GSE178404/extracted;  python3 -P prep/covid_flu_icu_gse178404.py"""
import sys, os, re, glob, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; MIN = 50; G = []
for blk in open('raw/GSE178404/gsm_fields.txt').read().split('^SAMPLE = ')[1:]:
    d = dict(re.findall(r'!Sample_characteristics_ch1 = ([^:\n]+): (.*)', blk)); d['gsm'] = blk.split('\n')[0].strip(); d['title'] = re.search(r'!Sample_title = (.*)', blk).group(1); G.append(d)
S = pd.DataFrame(G); assert len(S) == 24 and set(S['survival outcome']) == {'Yes', 'No'} and S.title.is_unique
S['patient'] = S.title.str.extract(r'patient (\S+)$')[0]; S['patient'] = 'P' + S.patient; S['sample'] = S.patient; S['label'] = (S['survival outcome'] == 'Yes').astype(int); assert S.patient.is_unique and S.patient.notna().all()
r = np.random.default_rng(0); Ms, gl, cells, tot, umi = [], [], [], {}, {}
for _, s in S.iterrows():
    p, = glob.glob(f'raw/GSE178404/extracted/{s.gsm}_*'); T = pd.read_csv(p, sep='\t', index_col=0); assert T.index.is_unique and T.columns.is_unique
    X = sp.csr_matrix(T.to_numpy().T.astype(np.float32)); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0; n = X.shape[0]; tot[s['sample']] = n; umi[s['sample']] = int(np.median(np.asarray(X.sum(1)).ravel()))
    ix = np.arange(n) if n <= CAP else np.sort(r.choice(n, CAP, replace=False)); Ms.append(X[ix]); gl.append(T.index.to_numpy().astype(str)); cells += [s['sample']] * len(ix); print(s['sample'], s.gsm, X.shape, 'median UMI', umi[s['sample']], 'min UMI', int(X.sum(1).min()), flush=True)
u = np.unique(np.concatenate(gl)); print('genes per sample', min(map(len, gl)), max(map(len, gl)), 'union', len(u))                 # unique symbols by construction
X = sp.vstack([(m @ sp.csr_matrix((np.ones(len(g), np.float32), (np.arange(len(g)), np.searchsorted(u, g))), shape=(len(g), len(u)))) for m, g in zip(Ms, gl)]).tocsr()
S['cells_total'] = S['sample'].map(tot); S['median_umi'] = S['sample'].map(umi); S = S[S.cells_total >= MIN].rename(columns={'survival outcome': 'detail', 'Sex': 'sex'})
c = Cohort('covid_flu_icu_gse178404', X, u, pd.DataFrame({'sample': cells}), S[['sample', 'patient', 'label', 'detail', 'disease', 'sex', 'gsm', 'cells_total', 'median_umi']],
           dict(citation='PMID 34529726; GEO series GSE178404, "Identification of immune correlates of fatal outcomes in critically ill COVID-19 patients" (authors and journal not read; cite the GEO record)', source='GEO GSE178404 (GSE178404_RAW.tar, one *_dge.txt.gz per sample)',
                label='GEO sample field "survival outcome": Yes = 1 (survived), No = 0 (died)',
                timing='not a treatment cohort: one PBMC sample per ICU patient; time of sampling relative to admission and death is not given in the GEO fields',
                note=f'CAVEAT, outcome is almost fully confounded with disease: all 12 influenza patients survived, 10 of 12 COVID-19 patients died (samples.csv column disease), so a classifier can score well by telling influenza from COVID-19. Within COVID-19 alone the classes are 2 vs 10, below the benchmark minimum. Seq-Well S^3 (not 10x), Drop-seq pipeline, hg19 gene symbols; barcodes as deposited (no further quality filter applied here, no author cell types in GEO). Each sample has its own gene list; the union is used and absent genes are 0. Gene symbols are unique within each file, so nothing was summed. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), pd.crosstab(c.samples.disease, c.samples.detail).to_dict()); print(c.samples[['sample', 'label', 'disease', 'cells_total', 'median_umi']].to_string())
