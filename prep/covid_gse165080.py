"""GEO GSE165080 (PMIDs 35281000, 35716403, 36055412; "Identification of distinct immune cell subsets associated with various
clinical presentations, disease severity and viral persistence of SARS-CoV-2 infection"): PBMC, 10x, 53 samples, one per person
(42 COVID-19, 11 healthy controls). Label = GEO sample field `disease severity`: Severe = 1, Moderate = 0.
Dropped: Health control (11), asymptomatic (5) and Severe Recovery (12; severe patients sampled in recovery, so merging them
into Severe would tie the label to the sampling phase). The original class is kept in samples.csv `detail`.
Also dropped: COV078 and COV077, suspected second samples of patients COV011 and COV012 (see SUSPECT below).
Cells are assigned to samples through GSE165080_cell_batch.tsv.gz (batch `<run>_COV_<n>_5` / `<run>_NC_<n>_5` = GEO title COV<nnn> / HC<nn>).
The single MatrixMarket file (genes x cells, all barcodes of all samples) is read as a stream.
raw/GSE165080/gsm_fields.txt is the GEO sample text (acc.cgi?acc=GSE165080&targ=gsm&form=text&view=brief).
Usage: python3 -P prep/covid_gse165080.py"""
import sys, os, re, gzip, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP = 2000; MIN = 50; R = 'raw/GSE165080/GSE165080_'; G = []
for blk in open('raw/GSE165080/gsm_fields.txt').read().split('^SAMPLE = ')[1:]:
    d = dict(re.findall(r'!Sample_characteristics_ch1 = ([^:\n]+): (.*)', blk)); d['gsm'] = blk.split('\n')[0].strip(); d['title'] = re.search(r'!Sample_title = (.*)', blk).group(1); G.append(d)
G = pd.DataFrame(G); assert len(G) == 53 and G.title.is_unique and G['disease severity'].value_counts().to_dict() == {'Moderate': 13, 'Severe Recovery': 12, 'Severe': 12, 'Health control': 11, 'asymptomatic': 5}
B = pd.read_csv(R + 'cell_batch.tsv.gz', sep='\t'); bc = pd.read_csv(R + 'barcodes.tsv.gz', header=None)[0].to_numpy(); F = pd.read_csv(R + 'genes.tsv.gz', sep='\t', header=None); assert (B.Cell.to_numpy() == bc).all() and (F[2] == 'Gene Expression').all()
p = B.batch.str.extract(r'^(\w+?)_(COV|NC)_(\d+)_5$'); assert p.notna().all().all(); B['title'] = np.where(p[1] == 'COV', 'COV' + p[2].str.zfill(3), 'HC' + p[2].str.zfill(2)); B['run'] = p[0]
assert set(B.title) == set(G.title) and B.groupby('title').batch.nunique().max() == 1                                            # every batch maps to exactly one GEO sample and back
SUSPECT = ['COV078', 'COV077']      # listed in GEO right after COV011 and COV012, out of numeric order, with the same age, sex, severity, duration and comorbidity: possibly second samples of those two patients
S = G[G['disease severity'].isin(['Severe', 'Moderate']) & ~G.title.isin(SUSPECT)].copy(); S['sample'] = S.title; S['patient'] = S.title; S['label'] = (S['disease severity'] == 'Severe').astype(int)
S['cells_total'] = S.title.map(B.title.value_counts()); S['run'] = S.title.map(B.drop_duplicates('title').set_index('title').run); S = S[S.cells_total >= MIN]
r = np.random.default_rng(0); keep = np.zeros(len(B), bool); want = set(S['sample'])
for s, ix in sorted(B.groupby('title').indices.items()):
    if s in want: keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
new = np.cumsum(keep) - 1; f = gzip.open(R + 'matrix.mtx.gz', 'rt'); assert f.readline().startswith('%%MatrixMarket matrix coordinate integer general'); h = f.readline()
while h.startswith('%'): h = f.readline()
ng, nc, nnz = map(int, h.split()); assert (ng, nc) == (len(F), len(B)); gi, ci, vv, seen = [], [], [], 0
for ch in pd.read_csv(f, sep=' ', header=None, names=['g', 'c', 'v'], dtype=np.int32, chunksize=20_000_000):
    seen += len(ch); k = keep[ch.c.to_numpy() - 1]; gi.append(ch.g.to_numpy()[k] - 1); ci.append(new[ch.c.to_numpy()[k] - 1].astype(np.int32)); vv.append(ch.v.to_numpy()[k].astype(np.float32)); print(seen, flush=True)
assert seen == nnz; X = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ci), np.concatenate(gi))), shape=(int(keep.sum()), ng)); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0
genes = F[1].to_numpy().astype(str); u, inv = np.unique(genes, return_inverse=True); print('duplicate symbols summed:', len(genes) - len(u)); X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr()
S = S.rename(columns={'disease severity': 'detail', 'disease duration': 'duration', 'patient comorbidity': 'comorbidity', 'gender': 'sex'}); um = np.asarray(X.sum(1)).ravel(); print('UMI per kept cell: min', um.min(), 'median', np.median(um))
c = Cohort('covid_gse165080', X, u, pd.DataFrame({'sample': B.title.to_numpy()[keep]}), S[['sample', 'patient', 'label', 'detail', 'duration', 'comorbidity', 'age', 'sex', 'run', 'gsm', 'cells_total']],
           dict(citation='PMIDs 35281000, 35716403, 36055412; GEO series GSE165080, "Identification of distinct immune cell subsets associated with various clinical presentations, disease severity and viral persistence of SARS-CoV-2 infection" (authors and journals not read; cite the GEO record)',
                source='GEO GSE165080 (GSE165080_matrix.mtx.gz, _barcodes.tsv.gz, _genes.tsv.gz, _cell_batch.tsv.gz)', label='GEO sample field "disease severity": Severe = 1, Moderate = 0; Health control, asymptomatic and Severe Recovery samples dropped',
                timing='not a treatment cohort: one PBMC sample per patient; day of sampling relative to onset is not in the GEO fields (only "disease duration" short term / long term, samples.csv column duration)',
                note=f'Judgement call: the 12 "Severe Recovery" samples are dropped and not merged into Severe, because they are severe cases sampled in recovery and would tie the positive class to a different sampling phase; with them the cohort would be 13 Moderate vs 24 ever-severe. GEO has no patient-id field; patient = sample title. Samples COV078 and COV077 are dropped as suspected repeat samples of COV011 and COV012 (listed directly after them out of numeric order with identical age, sex, severity, duration and comorbidity; not confirmed), which leaves 10 Severe instead of 12. The deposited matrix has 222,457 barcodes, more than the 119,799 cells of the series summary, so it is before the authors\' final cell filter; no further filter is applied here and there are no author cell types in GEO. Sequencing run prefix of the batch name is in column run. Duplicate gene symbols summed. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), pd.crosstab(c.samples.run, c.samples.detail).to_dict()); print(c.samples[['sample', 'label', 'detail', 'run', 'cells_total']].to_string())
