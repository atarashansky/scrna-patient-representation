"""Griffiths et al. 2021 (Nat Cancer, FELINE trial; GEO GSE158724): snRNA-seq of ER+ breast tumours under neoadjuvant letrozole
with or without ribociclib. Label = GEO sample field `response` (Responder = 1, Non-responder = 0), read from the two series
matrix files (raw/GSE158724/geo_meta/, fetched from the GEO FTP). Only day-0 ("time point: start") 10x samples are kept, one per
patient; the 13 iCell8 samples (other platform, read counts, at most 220 cells) are left out. The deposited matrix holds only
the cells the authors call "Cancer cells". The matrix is a dense genes x cells text table.
Usage: zcat raw/GSE158724/GSE158724_10x.counts.txt.gz | python3 -P prep/breast_griffiths_2021.py"""
import sys, os, gzip, glob, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
CAP, MINC = 2000, 50; rows = []
for f in sorted(glob.glob('raw/GSE158724/geo_meta/GSE158724-GPL*.txt.gz')):
    L = [l.rstrip('\n').split('\t') for l in gzip.open(f, 'rt') if l.startswith('!Sample_')]; d = [dict(sample=x.strip('"')) for x in next(l for l in L if l[0] == '!Sample_title')[1:]]
    for l in L:
        if l[0] == '!Sample_characteristics_ch1':
            for i, x in enumerate(l[1:]):
                if ': ' in x: k, v = x.strip('"').split(': ', 1); d[i][k] = v      # rows are not aligned by key: parse each cell
    rows += d
G = pd.DataFrame(rows); assert len(G) == 95 and G.patient.nunique() == 41 and (G.groupby('patient').response.nunique() == 1).all()
B = G[(G['days treated'] == '0') & (G.platform == '10X')].set_index('sample')
hdr = sys.stdin.readline().rstrip('\n').split('\t')[1:]; T = pd.read_csv('raw/GSE158724/GSE158724_10x.cell_types.txt.gz', sep='\t'); assert hdr == T.Cell.tolist()
M = pd.DataFrame({'sample': [c.rsplit('_', 1)[0] for c in hdr], 'celltype': T['Cell Type'].to_numpy()}); tot = M['sample'].value_counts()
S = B[B.index.map(tot).fillna(0) >= MINC].reset_index(); print('baseline 10x samples', len(B), 'dropped for <', MINC, 'cells:', {s: int(tot.get(s, 0)) for s in B.index if tot.get(s, 0) < MINC})
r = np.random.default_rng(0); keep = np.zeros(len(M), bool); want = set(S['sample'])
for s, ix in M.groupby('sample').indices.items():
    if s in want: keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
kidx = np.flatnonzero(keep); genes, cols, rws, vals = [], [], [], []
for g, line in enumerate(sys.stdin):
    a, b = line.split('\t', 1); v = np.fromstring(b, dtype=np.float32, sep='\t'); assert len(v) == len(hdr); v = v[kidx]; nz = np.flatnonzero(v)
    genes.append(a); cols.append(np.full(len(nz), g, np.int32)); rws.append(nz.astype(np.int32)); vals.append(v[nz])
    if g % 5000 == 0: print(g, flush=True)
X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rws), np.concatenate(cols))), shape=(len(kidx), len(genes))); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0
assert len(set(genes)) == len(genes), 'duplicate gene symbols'
K = M[keep]; S['label'] = (S.response == 'Responder').astype(int); S['cells_total'] = S['sample'].map(tot).to_numpy(); S['cells'] = S['sample'].map(K['sample'].value_counts()).to_numpy()
S = S.rename(columns={'response': 'detail', 'treatment arm': 'arm', 'time point': 'timepoint', 'ribo schedule': 'ribo_schedule', 'days treated': 'days_treated'})
c = Cohort('breast_griffiths_2021', X, genes, K, S[['sample', 'patient', 'label', 'detail', 'timepoint', 'days_treated', 'arm', 'treatment', 'ribo_schedule', 'cells', 'cells_total']],
           dict(citation='Griffiths et al., Nat Cancer 2, 658-671 (2021), doi:10.1038/s43018-021-00215-7 (FELINE trial)', source='GEO GSE158724 (GSE158724_10x.counts.txt.gz, GSE158724_10x.cell_types.txt.gz, series matrix files for GPL24676/GPL16791)',
                label='GEO sample characteristic `response` (one value per patient): Responder = 1, Non-responder = 0', timing='pre-treatment: only samples with `time point: start` / `days treated: 0` are kept (day 14 and day 180 samples dropped); one sample per patient',
                treatment='neoadjuvant letrozole (arm A) or letrozole + ribociclib (arm B intermittent, arm C continuous); see columns arm, treatment, ribo_schedule',
                note=f'single-nucleus 10x, tumour biopsy; the GEO matrix contains only cells annotated "Cancer cells" (the only value of celltype); iCell8 samples excluded; baseline samples with fewer than {MINC} cells dropped; cells capped at {CAP} per sample, seed 0'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict(), 'int counts max', X.data.max()); print(c.samples[['sample', 'label', 'arm', 'cells', 'cells_total']].to_string())
