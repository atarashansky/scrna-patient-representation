"""Kim et al. 2020 (Nat Commun, PMID 32385277; GEO GSE131907): lung adenocarcinoma, 10x, 58 samples from 44 patients
(tumour lung, normal lung, normal and metastatic lymph node, brain metastasis, pleural effusion), 208,506 cells.
Label = GEO sample field `tumor stage` (I, II, III, IV; checked against column Stages of the Feature Summary sheet):
advanced III-IV = 1, early I-II = 0. Not a treatment cohort.
One tumour-bearing sample per patient, by priority tLung > tL/B > mLN > mBrain > PE. Normal lung and normal lymph node are never
used, so the 11 patients with only normal tissue (P0001 and the 10 nLN patients, all stage I-II) are dropped.
Counts: GSE131907_Lung_Cancer_raw_UMI_matrix.txt.gz (dense genes x cells text), read line by line; the normalised matrix and
the rds files are not read. raw/GSE131907/gsm_fields.txt is the GEO sample text (acc.cgi?acc=GSE131907&targ=gsm&form=text&view=brief).
Usage: python3 -P prep/luad_kim_2020.py"""
import sys, os, re, gzip, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
from prep.xlsx_rows import rows
CAP = 2000; MIN = 50; R = 'raw/GSE131907/GSE131907_Lung_Cancer_'; PRIORITY = ['tLung', 'tL/B', 'mLN', 'mBrain', 'PE']; G = []
for blk in open('raw/GSE131907/gsm_fields.txt').read().split('^SAMPLE = ')[1:]:
    d = dict(re.findall(r'!Sample_characteristics_ch1 = ([^:\n]+): (.*)', blk)); d['gsm'] = blk.split('\n')[0].strip(); d['title'] = re.search(r'!Sample_title = (.*)', blk).group(1); G.append(d)
G = pd.DataFrame(G).rename(columns={'patient id': 'patient', 'tumor stage': 'stage', 'tissue origin abbrevation': 'tissue'}); assert len(G) == 58 and G.title.is_unique and G.patient.nunique() == 44 and set(G.stage) == {'I', 'II', 'III', 'IV'}
T = rows(R + 'Feature_Summary.xlsx'); h = T[2]; T = pd.DataFrame([dict(zip(h, x)) for x in T[3:] if len(x) >= 12 and x[0].isdigit()]).set_index('Samples'); assert len(T) == 58
G = G.join(T[['Sex', 'Age', 'Smoking', 'EGFR', 'Stages', 'No. of single-cells']], on='title'); assert (T.loc[G.title, 'Patient id'].to_numpy() == G.patient).all() and (T.loc[G.title, 'Tissue origins'].to_numpy() == G.tissue).all()
assert (G.Stages.str.extract(r'^(IV|III|II|I)')[0] == G.stage).all() and (G.groupby('patient').stage.nunique() == 1).all()           # the sheet's sub-stage (IA, IIIA, ...) agrees with the GEO field
A = pd.read_csv(R + 'cell_annotation.txt.gz', sep='\t'); assert A.Index.is_unique and set(A.Sample) == set(G.title) and (A.Sample.value_counts().reindex(G.title).to_numpy() == G['No. of single-cells'].astype(int)).all()
G['rank'] = G.tissue.map({t: i for i, t in enumerate(PRIORITY)}); S = G.dropna(subset=['rank']).sort_values(['patient', 'rank']).drop_duplicates('patient').copy()
S['sample'] = S.title; S['label'] = S.stage.isin(['III', 'IV']).astype(int); S['cells_total'] = S['No. of single-cells'].astype(int); S = S[S.cells_total >= MIN]
r = np.random.default_rng(0); keepid = []
for s, ix in sorted(A.groupby('Sample').indices.items()):
    if s in set(S['sample']): keepid += list(A.Index.to_numpy()[ix if len(ix) <= CAP else np.sort(r.choice(ix, CAP, replace=False))])
f = gzip.open(R + 'raw_UMI_matrix.txt.gz', 'rt'); hdr = f.readline().rstrip('\n').split('\t')[1:]; assert len(hdr) == len(A) and set(hdr) == set(A.Index); pos = pd.Series(np.arange(len(hdr)), index=hdr)
cols = np.sort(pos[keepid].to_numpy()); ids = np.asarray(hdr)[cols]; genes, dat, ind, ptr = [], [], [], [0]
for n, line in enumerate(f):
    g, rest = line.split('\t', 1); v = np.fromstring(rest, dtype=np.int32, sep='\t'); assert len(v) == len(hdr), (g, len(v))                   # a non-integer field would stop the parse short
    v = v[cols]; nz = np.flatnonzero(v); genes.append(g); dat.append(v[nz].astype(np.float32)); ind.append(nz.astype(np.int32)); ptr.append(ptr[-1] + len(nz))
    if n % 3000 == 0: print(n, g, flush=True)
X = sp.csr_matrix((np.concatenate(dat), np.concatenate(ind), np.array(ptr)), shape=(len(genes), len(cols))).T.tocsr(); assert X.data.min() > 0
genes = np.asarray(genes); u, inv = np.unique(genes, return_inverse=True); print('genes', len(genes), 'duplicate symbols summed:', len(genes) - len(u))
if len(u) < len(genes): X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr()
C = A.set_index('Index').loc[ids]; S = S.rename(columns={'stage': 'detail', 'Stages': 'stage_detail', 'Sex': 'sex', 'Age': 'age', 'Smoking': 'smoking', 'EGFR': 'egfr'})
c = Cohort('luad_kim_2020', X, u, pd.DataFrame({'sample': C.Sample.to_numpy(), 'celltype': C.Cell_subtype.fillna(C['Cell_type.refined']).fillna(C.Cell_type).to_numpy(), 'celltype_major': C.Cell_type.to_numpy()}),
           S[['sample', 'patient', 'label', 'detail', 'stage_detail', 'tissue', 'sex', 'age', 'smoking', 'egfr', 'gsm', 'cells_total']],
           dict(citation='Kim et al., Nat Commun (2020), PMID 32385277 (GEO series GSE131907, "Single cell RNA sequencing of lung adenocarcinoma"; the series also lists PMID 40517220)', source='GEO GSE131907 (GSE131907_Lung_Cancer_raw_UMI_matrix.txt.gz, _cell_annotation.txt.gz, _Feature_Summary.xlsx)',
                label='GEO sample field "tumor stage": III and IV = 1 (advanced), I and II = 0 (early); the stage (detail) and the sheet\'s sub-stage (stage_detail) are in samples.csv',
                timing='not a treatment cohort: stage at sampling. The GEO series says the surgical samples (tumour, brain metastasis) were obtained without prior treatment; treatment status of the EBUS / bronchoscopy / effusion samples is not stated in the GEO fields',
                note=f'CAVEAT, stage is confounded with tissue and sampling method (samples.csv column tissue): every early-stage sample is a resected primary tumour (tLung), while advanced-stage samples are 2 resected primaries (tLung, stage III), 4 bronchoscopic primary biopsies (tL/B), lymph-node metastases, brain metastases and one pleural effusion; a classifier can score well by recognising the tissue. Restricting to primary lung tumour would leave 9 early vs 6 advanced (15 patients, below the benchmark minimum). One tumour-bearing sample per patient by priority {" > ".join(PRIORITY)}; normal lung and normal lymph node never used, which drops 11 stage I-II patients who have only normal tissue. Cells are the authors\' QC-passed cells (cell annotation table); celltype = Cell_subtype (falling back to Cell_type.refined, then Cell_type where the authors give none), celltype_major = Cell_type. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), pd.crosstab(c.samples.tissue, c.samples.detail).to_dict(), 'max count', X.data.max()); print(c.samples[['sample', 'patient', 'label', 'detail', 'tissue', 'cells_total']].to_string())
