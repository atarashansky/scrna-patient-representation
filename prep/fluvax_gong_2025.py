"""Gong et al. 2025 (Nature, doi:10.1038/s41586-025-09686-5; GEO GSE271896): the Sound Life cohort, 96 healthy adults (25-35 and 55-65
years) followed for two years with seasonal influenza vaccination, PBMC scRNA-seq (10x 3' v3, hashed). Task built here: HIGH (1)
against LOW (0) antibody responder to one strain of the 2020-2021 vaccine, from the PBMC sample taken on the day of vaccination
("Flu Year 1 Day 0"). An immunological response in healthy adults, not a clinical outcome.

Files (open): one `<GSM>_<pool>_<PBMC sample>_labeled.h5` per sample on GEO (raw UMI counts, cells x genes as CSR under matrix/, cell
table under matrix/observations), the GEO sample records (raw/GSE271896/geo_records.txt: subject id, visit, batch id, sex, race, CMV,
birth year) and the paper's source data for Fig. 4 (41586_2025_9686_MOESM8_ESM.xlsx from the PMC open-access files of PMC12711581,
sheet Fig4b: per subject and flu season the response group and response score for each strain), stored under raw/GSE271896/paper/.

Label: column "Response_Group-<strain>" of sheet Fig4b, rows of season 2020-2021: "high responder" = 1, "low responder" = 0, "middle
responder" and blank dropped. The groups are the paper's: response score = residual of (day 7 - day 0 HAI inhibition) ~ day 0
inhibition + sex + CMV, fitted per strain and season; high = top 25%, middle = middle 50%, low = bottom 25%.
Default strain is Flu B/Phuket HA, the strain the paper analyses; --strain selects another one and changes the cohort name.

Rules, all fixed without the label: the "Flu Year 1 Day 0" sample of each subject (one per subject in the deposit); samples under 50
cells dropped; 2,000 cells per sample (seed 0); duplicate gene symbols summed. All cells of the deposited file are kept: the files are
the per-sample output of the authors' hashing pipeline and precede the paper's doublet / quality filter (see note in meta.json).
Usage: python3 -I prep/run_isolated.py prep/fluvax_gong_2025.py [--dry] [--root DIR] [--strain 'Flu B/Washington HA' | 'A/Guangdong']"""
import sys, os, glob, re, numpy as np, pandas as pd, scipy.sparse as sp, h5py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spr.data import Cohort, save
from xlsx_rows import rows
DRY = '--dry' in sys.argv; ROOT = sys.argv[sys.argv.index('--root') + 1] if '--root' in sys.argv else 'data'
STRAIN = sys.argv[sys.argv.index('--strain') + 1] if '--strain' in sys.argv else 'Flu B/Phuket HA'
STRAINS = {'Flu B/Phuket HA': '', 'Flu B/Washington HA': '_bwashington', 'A/Guangdong': '_aguangdong'}; SHORT = {'Flu B/Phuket HA': 'bphuket', 'Flu B/Washington HA': 'bwashington', 'A/Guangdong': 'aguangdong'}
NAME, CAP, MIN, R, VISIT, SEASON = 'fluvax_gong_2025' + STRAINS[STRAIN], 2000, 50, 'raw/GSE271896/', 'Flu Year 1 Day 0', '2020-2021'
G, cur = [], None                                                             # GEO sample records
for line in open(R + 'geo_records.txt', errors='replace'):
    line = line.rstrip('\n')
    if line.startswith('^SAMPLE'): cur = {'gsm': line.split('= ')[1]}; G.append(cur)
    elif cur is not None and line.startswith('!Sample_characteristics_ch1 = '): k, v = line.split(' = ', 1)[1].split(': ', 1); cur[k] = v
    elif cur is not None and line.startswith('!Sample_title = '): cur['title'] = line.split(' = ', 1)[1]
G = pd.DataFrame(G); print('GEO samples', len(G), 'subjects', G['subject id'].nunique(), '| visit', VISIT, int((G.visit == VISIT).sum()))
G = G[G.visit == VISIT].copy(); assert G['subject id'].is_unique and (G['sample bridging_control'] == 'FALSE').all()
G['sample'] = G.title.str.split(' ').str[0]; assert G['sample'].is_unique
t = rows(R + 'paper/41586_2025_9686_MOESM8_ESM.xlsx', 0); h = t[0]; F = pd.DataFrame([r + [''] * (len(h) - len(r)) for r in t[1:] if r and r[0].strip()], columns=h)
assert set(F.Flu_Year) == {'2020-2021', '2021-2022'} and set(F.Flu_Day) == {'Day_7'}, (set(F.Flu_Year), set(F.Flu_Day))
F = F[F.Flu_Year == SEASON]; assert F.subjectGuid.is_unique and set(F.subjectGuid) <= set(G['subject id']), 'a subject of Fig. 4b has no day-0 sample in GEO'
S = G.merge(F.drop(columns='sample'), left_on='subject id', right_on='subjectGuid'); assert (S.Sex == S['subject.biologicalSex']).all() and (S['cmv status'] == S.CMV).all(), 'GEO and Fig. 4b disagree on sex or CMV'
assert (S['subject id'].str[:3] == S['cohort.cohortGuid']).all()
for s in STRAINS:
    S['group_' + SHORT[s]] = S['Response_Group-' + s].str.replace(' responder', ''); S['score_' + SHORT[s]] = pd.to_numeric(S['Response_Score-' + s], errors='coerce').round(4)
print('subjects in Fig. 4b for', SEASON, len(S), '|', STRAIN, S['Response_Group-' + STRAIN].value_counts(dropna=False).to_dict())
S = S[S['Response_Group-' + STRAIN].isin(['high responder', 'low responder'])].copy(); S['label'] = (S['Response_Group-' + STRAIN] == 'high responder').astype(int); S['detail'] = S['Response_Group-' + STRAIN]
S = S.rename(columns={'subject id': 'patient', 'batch id': 'batch', 'Sex': 'sex', 'cmv status': 'cmv', 'birth year': 'birth_year'}); S['age_group'] = S['cohort.cohortGuid'].map({'BR1': 'young', 'BR2': 'older'})
S['covid_vaccine_before'] = [(d not in ('NA', '') and float(d) <= 0) for d in S['covid vax_dose_1_relative_to_first_visit_(days)']]
S = S.sort_values('sample').reset_index(drop=True); dec = lambda a: np.array([x.decode() for x in a], dtype=object)
files = {}
for f in glob.glob(R + 'GSM*_labeled.h5'): files.setdefault(os.path.basename(f).split('_')[0], []).append(f)
miss = [g for g in S.gsm if len(files.get(g, [])) != 1]; assert not miss, f'missing or duplicate files: {miss}'
obs, mats, genes, nh = [], [], None, []; r = np.random.default_rng(0)
for i, (s, gsm) in enumerate(zip(S['sample'], S.gsm)):
    f = h5py.File(files[gsm][0], 'r'); m = f['matrix']; o = m['observations']; n = len(o['n_umis']); assert set(dec(o['pbmc_sample_id'][:])) == {s}, (s, gsm)
    S.loc[i, 'cells_total'] = n; S.loc[i, 'pool'] = '|'.join(sorted(set(dec(o['pool_id'][:])))); assert set(dec(o['batch_id'][:])) == {S.batch[i]}
    hc = pd.Series(dec(o['hto_category'][:])).value_counts().to_dict(); nh.append(hc.get('singlet', 0) / n)
    g = dec(m['features/name'][:]); assert genes is None or (genes == g).all(); genes = g
    if DRY or n < MIN: continue
    shape = [int(v) for v in m['shape'][:]]; assert shape[0] == len(g)
    X = sp.csr_matrix((m['data'][:].astype(np.float32), m['indices'][:].astype(np.int32), m['indptr'][:].astype(np.int64)), shape=(n, len(g)))
    assert (np.asarray(X.sum(1)).ravel()[:200] == o['n_umis'][:200]).all(), s + ': row sums are not n_umis (orientation?)'
    ix = np.sort(r.choice(n, CAP, replace=False)) if n > CAP else np.arange(n); mats.append(X[ix]); obs.append(pd.DataFrame({'sample': s, 'celltype': dec(o['seurat_pbmc_type'][:])[ix]}))
    print(i, s, n, flush=True)
S['cells_total'] = S.cells_total.astype(int); cols = ['sample', 'patient', 'label', 'detail'] + [f'{a}_{SHORT[s]}' for s in STRAINS for a in ('group', 'score')] + ['batch', 'pool', 'age_group', 'birth_year', 'sex', 'race', 'cmv', 'covid_vaccine_before', 'cells_total']
print(S[cols].to_string()); print('singlet fraction of the deposited cells: min', min(nh)); print('under', MIN, 'cells:', S[S.cells_total < MIN]['sample'].tolist()); S = S[S.cells_total >= MIN].reset_index(drop=True)
print('class counts', S.label.value_counts().to_dict())
for k in ('age_group', 'sex', 'cmv', 'race', 'batch', 'covid_vaccine_before'): print(f'\n{k} x label\n', pd.crosstab(S[k], S.label).to_string())
if DRY: sys.exit()
X = sp.vstack(mats).tocsr(); C = pd.concat(obs, ignore_index=True); genes = list(genes); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() > 0
u, inv = np.unique(genes, return_inverse=True); ndup = len(genes) - len(u)
if ndup: X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr(); genes = list(u)
S['cells'] = S['sample'].map(C['sample'].value_counts()).to_numpy()
meta = dict(citation='Gong et al., Nature (2025), doi:10.1038/s41586-025-09686-5, PMID 41162704 (full text and the Fig. 4 source data read from the PMC open-access files of PMC12711581)',
    source='GEO GSE271896: <GSM>_<pool>_<PBMC sample>_labeled.h5 of the "Flu Year 1 Day 0" samples and the GEO sample records; labels from the paper\'s source data for Fig. 4 (41586_2025_9686_MOESM8_ESM.xlsx, sheet Fig4b), PMC12711581',
    label=f'sheet Fig4b, season {SEASON}, column "Response_Group-{STRAIN}": high responder = 1, low responder = 0; middle responder and blank dropped. The groups are the paper\'s: response score = residual of the linear model (day 7 - day 0 HAI inhibition) ~ day 0 inhibition + sex + CMV, per strain and season (Methods); high = top 25%, middle = middle 50%, low = bottom 25% of the score (Extended Data Fig. 5 legend). HAI = Meso Scale Discovery haemagglutination-inhibition assay on plasma. An antibody response in healthy adults, not a clinical outcome',
    timing=f'pre-vaccination: GEO visit "{VISIT}", the blood draw on the day of the {SEASON} influenza vaccination; the response is measured from day 0 to day 7 (paper, Results and Methods)',
    treatment='inactivated, non-adjuvanted quadrivalent influenza vaccine, 2020-2021 season (Fluzone; paper, Methods)', tissue='PBMC (thawed), all cells',
    assay='10x Genomics Chromium 3\' v3, cells, samples hashed with oligonucleotide-tagged antibodies and pooled (paper, Methods); one centre; batch = GEO "batch id", pool = pool_id of the file',
    note=f'Healthy adults in two age groups (BR1 = 25-35 years, BR2 = 55-65 years); age group is associated with the label for B/Phuket (the paper reports fewer high responders among older adults), see the audit. Only the two extreme quartile groups are used, so the task is easier than a split of the whole cohort. Cells are all cells of the deposited per-sample files (hashing singlets; minimum singlet fraction {min(nh):.3f}); the paper\'s later filter (scrublet doublets, over 5,000 or under 200 genes, over 10% mitochondrial UMIs) and its final annotation are not in the deposit and were not applied; celltype = seurat_pbmc_type of the file (label transfer by the authors\' pipeline). samples.csv columns detail, group_* and score_* are outcomes (response group and score per strain) and must never be used as features. {ndup} duplicate gene symbols summed. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped.',
    converter='prep/fluvax_gong_2025.py' + ('' if not STRAINS[STRAIN] else f" --strain '{STRAIN}'"))
c = Cohort(NAME, X, genes, C, S[cols + ['cells']], meta); save(c, ROOT); print('saved', ROOT, c.name, c.X.shape, c.samples.label.value_counts().to_dict(), 'max count', X.data.max(), 'duplicates summed', ndup)
