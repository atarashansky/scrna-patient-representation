"""Leach, Vestal and Fernandez Perez 2025 (bioRxiv preprint, doi:10.1101/2025.09.25.678673, not peer reviewed; GEO GSE317902): PBMC
scRNA-seq (10x, hashed) of 33 patients with fibrotic hypersensitivity pneumonitis enrolled in a 52-week randomised trial of
pirfenidone against placebo (NCT02958917, National Jewish Health). Task built here: PROGRESSION EVENT during the trial (1) against
no event (0), the deposit's own binary progression-free-survival field.

Files (open, GEO): GSE317902_RAW.tar (per patient GSM*_<patient>_barcodes.txt.gz, _genes.txt.gz, _matrix.mtx.gz, extracted to
raw/GSE317902/ext/) and GSE317902_cell_metadata.csv.gz (one row per cell of the authors' object, patients and the healthy controls of
another series; per-cell QC fields and, repeated on every cell of a patient, the clinical fields).

Label: cell-metadata column PFS.YorN, constant within a patient: True = 1, False = 0. The preprint (Methods) defines PFS as the time
from randomisation to the first of: relative decline of 10% or more in FVC and / or DLCO, acute respiratory exacerbation, a decrease of
50 m or more in the 6-minute walk distance, an increase of background prednisone or introduction of immunosuppression because of
clinical deterioration, or death. No time is released, only the yes / no and the event types (PFStype.* columns).

Rules, all fixed without the label: one library per patient (the deposit has one); the cells are all cells of the per-patient matrix (their number
equals the number of metadata rows of that patient for all 33 patients, but the metadata has no barcodes, is in another order and its
nCount_RNA differs from the matrix column sums, so cells cannot be matched to metadata rows and no cell type is carried over); samples under 50 cells dropped; 2,000 cells per sample (seed 0); duplicate gene symbols summed.
Usage: python3 -I prep/run_isolated.py prep/fhp_leach_2025.py [--dry] [--root DIR]     (writes DIR/fhp_leach_2025, default DIR = data)"""
import sys, os, glob, gzip, numpy as np, pandas as pd, scipy.sparse as sp, scipy.io
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
DRY = '--dry' in sys.argv; ROOT = sys.argv[sys.argv.index('--root') + 1] if '--root' in sys.argv else 'data'
NAME, CAP, MIN, R = 'fhp_leach_2025', 2000, 50, 'raw/GSE317902/'
A = pd.read_csv(R + 'GSE317902_cell_metadata.csv.gz', low_memory=False); A = A[A.Pheno == 'HP'].reset_index(drop=True); A = A.rename(columns={'cell.sample.ID': 'sample'})
PER = ['AGE', 'SEX', 'RACE', 'ETHNICITY', 'Randomization.Assignment', 'Immunosuppresant.at.day.1', 'Type.immunos.drug', 'Baseline_FVCprct', 'Baseline_DLCOprct', 'Baseline_DTA', 'Baseline_DTA.30p', 'PFS.YorN',
       'PFStype.AcuteExacerbation', 'PFStype.CHANGEBACKGROUNDTX', 'PFStype.FVCdecline', 'PFStype.DLCOdecline', 'PFStype.6MWdecline', 'PFStype.Death', 'hash.ID']
assert (A.groupby('sample')[PER].nunique(dropna=False) == 1).all().all(), 'a clinical field varies within a patient'
S = A.groupby('sample')[PER].first().reset_index(); S['cells_total'] = S['sample'].map(A['sample'].value_counts()); S['lanes'] = S['sample'].map(A.groupby('sample').Pool.agg(lambda v: '|'.join(sorted(set(v), key=lambda x: int(x[1:])))))
assert S['PFS.YorN'].isin([True, False]).all(); S['label'] = S['PFS.YorN'].astype(bool).astype(int); S['patient'] = S['sample']
ev = [c for c in PER if c.startswith('PFStype.')]; S['detail'] = ['event: ' + '+'.join(c[8:] for c in ev if r[c] == True) if r['label'] else 'no event' for _, r in S.iterrows()]
assert ((S[ev] == True).any(axis=1) == (S.label == 1)).all(), 'PFS.YorN is not "any event type"'
S = S.rename(columns={'AGE': 'age', 'SEX': 'sex', 'RACE': 'race', 'ETHNICITY': 'ethnicity', 'Randomization.Assignment': 'arm', 'Immunosuppresant.at.day.1': 'immunosuppressant_day1', 'Type.immunos.drug': 'immunosuppressant_type',
                      'Baseline_FVCprct': 'baseline_fvc_pct', 'Baseline_DLCOprct': 'baseline_dlco_pct', 'Baseline_DTA': 'baseline_dta', 'hash.ID': 'hashtag'})
S['hashtag'] = S.hashtag.str.split('-').str[1]; S['lane_group'] = S.lanes
cols = ['sample', 'patient', 'label', 'detail', 'arm', 'lane_group', 'hashtag', 'sex', 'age', 'race', 'ethnicity', 'immunosuppressant_day1', 'immunosuppressant_type', 'baseline_fvc_pct', 'baseline_dlco_pct', 'baseline_dta', 'cells_total']
print(S[cols].to_string()); print('under', MIN, 'cells:', S[S.cells_total < MIN]['sample'].tolist()); S = S[S.cells_total >= MIN].reset_index(drop=True); print('class counts', S.label.value_counts().to_dict())
for k in ('arm', 'lane_group', 'hashtag', 'sex', 'immunosuppressant_day1', 'race'): print(f'\n{k} x label\n', pd.crosstab(S[k].fillna('NA'), S.label).to_string())
r = np.random.default_rng(0); mats, obs, genes = [], [], None
for s in S['sample']:
    f = glob.glob(R + f'ext/GSM*_{s}_matrix.mtx.gz'); assert len(f) == 1, (s, f); pre = f[0][:-len('matrix.mtx.gz')]
    g = pd.read_csv(pre + 'genes.txt.gz', sep='\t', header=None); gn = g[g.shape[1] - 1 if g.shape[1] < 3 else 1].astype(str).to_numpy(); assert genes is None or (genes == gn).all(); genes = gn
    nb = sum(1 for _ in gzip.open(pre + 'barcodes.txt.gz', 'rt')); a = A[A['sample'] == s]
    if DRY: print(s, 'matrix cells', nb, 'metadata cells', len(a)); continue
    X = scipy.io.mmread(pre + 'matrix.mtx.gz').tocsc(); assert X.shape == (len(gn), nb), (s, X.shape, len(gn), nb)
    assert nb == len(a), f'{s}: {nb} matrix cells, {len(a)} metadata rows'
    X = X.T.tocsr(); ix = np.sort(r.choice(nb, CAP, replace=False)) if nb > CAP else np.arange(nb); mats.append(X[ix]); obs.append(pd.DataFrame({'sample': [s] * len(ix)}))
if DRY: sys.exit()
X = sp.vstack(mats).tocsr().astype(np.float32); C = pd.concat(obs, ignore_index=True); genes = list(genes); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0, 'not raw integer counts'
u, inv = np.unique(genes, return_inverse=True); ndup = len(genes) - len(u)
if ndup: X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr(); genes = list(u)
S['cells'] = S['sample'].map(C['sample'].value_counts()).to_numpy()
meta = dict(citation='Leach, Vestal and Fernandez Perez, bioRxiv preprint (2025), doi:10.1101/2025.09.25.678673, not peer reviewed (JATS full text read from bioRxiv); no journal version located',
    source='GEO GSE317902: GSE317902_RAW.tar (per-patient 10x matrices) and GSE317902_cell_metadata.csv.gz',
    label='cell-metadata column PFS.YorN (constant within a patient): True = 1 (a progression event), False = 0. Preprint, Methods: progression-free survival = time from randomisation to the first of a relative decline of 10% or more in FVC and / or DLCO, acute respiratory exacerbation, a decrease of 50 m or more in 6-minute walk distance, an increase of background prednisone by 10 mg or more or introduction of corticosteroids / steroid-sparing therapy because of clinical deterioration, or death; the trial lasted 52 weeks. The converter checks that PFS.YorN equals "any PFStype.* column is True". No event time is released, and whether a patient without an event completed the 52 weeks is not stated',
    timing='NOT VERIFIED AS PRE-TREATMENT. The preprint says clinical data "were collected at the time of blood draw" and reports them as baseline values, and the deposit names them Baseline_* and Immunosuppresant.at.day.1, which points to a blood draw at the baseline visit; neither source states that the draw preceded the first dose of study drug',
    treatment='randomised: pirfenidone (22 patients) or placebo (11) for 52 weeks, on top of background therapy (trial NCT02958917); samples.csv column arm',
    tissue='PBMC', assay='10x Genomics, cells, hashed samples pooled over lanes (cell-metadata columns hash.ID and Pool; Cell Ranger 3.0.2 by the GEO record, which also names a GEM-X kit, so the chemistry is not verified); one centre (National Jewish Health)',
    note=f'A PREPRINT COHORT: label, timing and trial facts rest on the deposit and on a preprint. Cells are all cells of the per-patient matrices ({len(genes):,} genes, a gene-filtered matrix; integer counts). Their number per patient equals the number of rows of that patient in the cell metadata for all 33 patients, but the metadata has no barcodes and its per-cell nCount_RNA does not equal the matrix column sums (similar distribution, different values), so cells cannot be matched to it: no cell type is carried over, and which processing step the deposited counts come from is not verified. The label mixes a treatment effect with prognosis: the arm is associated with the label (see the audit), so arm must not be used as a feature and results should be read with it in mind. samples.csv columns detail (the event types) and label are outcomes; arm, immunosuppressant_*, baseline_* are clinical covariates, never features. lane_group = the set of Pool values (10x lanes) of the patient\'s cells. The 36 healthy controls of the metadata file come from another series (GSE196735) and are not used. {ndup} duplicate gene symbols summed. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped.',
    converter='prep/fhp_leach_2025.py')
c = Cohort(NAME, X, genes, C, S[cols + ['cells']], meta); save(c, ROOT); print('saved', ROOT, c.name, c.X.shape, c.samples.label.value_counts().to_dict(), 'max count', X.data.max(), 'duplicates summed', ndup)
