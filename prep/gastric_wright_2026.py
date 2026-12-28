"""Wright et al. 2026 (Cell Rep Med, doi:10.1016/j.xcrm.2026.102910; GEO GSE315928): paired scRNA / TCR-seq of primary-tumour biopsies
from 33 patients with treatment-naive advanced gastric cancer in a phase II trial (NCT04249739, Samsung Medical Center) of 5-FU /
platinum with pembrolizumab added from the second cycle. Task built here: SLOW (1) against FAST (0) progressor from the BASELINE biopsy,
the paper's own two groups (progression-free survival above / below 6 months).

Files (open): one h5ad per biopsy on GEO (GSE315928_<patient>_<B|F1|F2>.h5ad; only the 33 baseline files are used) and the paper's
supplementary tables from the PMC open-access bucket (PMC13400181: mmc2.xlsx = Table S1, clinical data per patient with PFS and OS in
days and their event indicators; mmc3.xlsx = Table S2, the 33 patients with their group), stored under raw/GSE315928/paper/.

The h5ad files hold only X = log1p(count / total_counts * 2540) (and the same matrix as layer log1p_norm) plus obs total_counts. The
counts are recovered as expm1(X) * total_counts / 2540 and rounded; the converter asserts for every cell that the values are within
0.02 of an integer before rounding and that the recovered counts sum to obs total_counts exactly, so the matrix written is the
integer UMI matrix and not an approximation.

Rules, all fixed without the label: baseline (B) biopsy only, one per patient; samples under 50 cells dropped; 2,000 cells per sample
(seed 0); duplicate gene symbols summed. batch = obs `batch` (one value per file and a different value in every baseline file, so it is a sample number in effect and gives no shared-batch information; kept as deposited).
Also writes docs/survival/gastric_wright_2026.csv (PFS and OS per patient from Table S1) unless --dry.
Usage: python3 -I prep/run_isolated.py prep/gastric_wright_2026.py [--dry] [--root DIR]     (writes DIR/gastric_wright_2026, default DIR = data)"""
import sys, os, glob, numpy as np, pandas as pd, scipy.sparse as sp, h5py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spr.data import Cohort, save
from xlsx_rows import rows
DRY = '--dry' in sys.argv; ROOT = sys.argv[sys.argv.index('--root') + 1] if '--root' in sys.argv else 'data'
NAME, CAP, MIN, R, TARGET = 'gastric_wright_2026', 2000, 50, 'raw/GSE315928/', 2540.0
t = rows(R + 'paper/mmc2.xlsx'); h = [c.strip() for c in t[0]]; T1 = pd.DataFrame([r[:len(h)] for r in t[1:] if r and r[0].strip()], columns=h)
T1 = T1.rename(columns={h[0]: 'patient', h[2]: 'sex', h[3]: 'age', h[4]: 'best_response', h[5]: 'fast', h[6]: 'pd_event', h[7]: 'death', h[8]: 'pfs_days', h[9]: 'os_days', h[10]: 'her2', h[11]: 'ebv', h[12]: 'pdl1', h[16]: 'msi'})
assert h[5].startswith('Response caegory (0 = Slow Progressor, 1 = fast progressor)') and h[6].startswith('PD 0= no progression') and h[7].startswith('vital status, 0=alive, 1=dead') and h[8] == 'PFS (days)' and h[9] == 'OS (days)', h
T1 = T1[['patient', 'sex', 'age', 'best_response', 'fast', 'pd_event', 'death', 'pfs_days', 'os_days', 'her2', 'ebv', 'pdl1', 'msi']].copy()                   # the other columns are not used (some header cells are empty)
for k in ('fast', 'pd_event', 'death', 'pfs_days', 'os_days', 'age'): T1[k] = T1[k].astype(float).astype(int)
t = rows(R + 'paper/mmc3.xlsx'); T2 = pd.DataFrame([r[:5] for r in t[1:] if r and r[0].strip()], columns=['patient', 'B', 'F1', 'F2', 'group'])
assert T1.patient.is_unique and T2.patient.is_unique and set(T2.patient) <= set(T1.patient) and (T2.B == 'Available').all()
S = T2[['patient', 'group']].merge(T1, on='patient'); assert len(S) == len(T2) == 33
assert ((S.group == 'Fast') == (S.fast == 1)).all() and set(S.group) == {'Slow', 'Fast'}, 'Table S1 and Table S2 disagree on the group'
assert ((S.pfs_days < 183) == (S.fast == 1)).all(), 'group is not PFS under 6 months'; assert (S[S.fast == 1].pd_event == 1).all()   # every fast progressor has an observed progression
S['sample'] = S.patient + '_B'; S['label'] = (S.fast == 0).astype(int); S['detail'] = S.group; S['cells_total'] = 0; S['batch'] = ''
files = {os.path.basename(f)[len('GSE315928_'):-len('.h5ad')]: f for f in glob.glob(R + 'GSE315928_*_B.h5ad')}; assert set(S['sample']) <= set(files), sorted(set(S['sample']) - set(files))
dec = lambda a: np.array([x.decode() if isinstance(x, bytes) else x for x in a], dtype=object)
cat = lambda g: dec(g['categories'][:])[g['codes'][:]] if len(g['categories']) else np.full(len(g['codes']), '', dtype=object)
obs, mats, genes = [], [], None; r = np.random.default_rng(0)
for s in sorted(S['sample']):
    f = h5py.File(files[s], 'r'); o = f['obs']; n = len(o['total_counts']); b = sorted(set(cat(o['batch']))); assert set(cat(o['sample'])) == {s} and set(cat(o['timepoint'])) == {'B'} and len(b) == 1
    S.loc[S['sample'] == s, 'cells_total'] = n; S.loc[S['sample'] == s, 'batch'] = b[0]; g = dec(f['var/_index'][:]); assert genes is None or (genes == g).all(); genes = g
    if DRY or n < MIN: continue
    ix = np.sort(r.choice(n, CAP, replace=False)) if n > CAP else np.arange(n); x = f['X']
    X = sp.csr_matrix((x['data'][:].astype(np.float64), x['indices'][:], x['indptr'][:]), shape=tuple(x.attrs['shape'])); tot = o['total_counts'][:].astype(np.float64)
    X.data = np.expm1(X.data); X = sp.diags(tot / TARGET) @ X; X = X.tocsr(); assert abs(X.data - np.round(X.data)).max() < 0.02, (s, abs(X.data - np.round(X.data)).max())
    X.data = np.round(X.data); assert X.data.min() >= 1 and (np.asarray(X.sum(1)).ravel() == tot).all(), s + ': recovered counts do not sum to total_counts'
    mats.append(X[ix]); obs.append(pd.DataFrame({'sample': s, 'celltype': cat(o['annot_final'])[ix], 'celltype_major': cat(o['annot_1st'])[ix]}))
S['cells_total'] = S.cells_total.astype(int); print(S[['sample', 'patient', 'label', 'detail', 'best_response', 'pfs_days', 'pd_event', 'os_days', 'death', 'batch', 'sex', 'age', 'her2', 'ebv', 'pdl1', 'msi', 'cells_total']].to_string())
print('under', MIN, 'cells:', S[S.cells_total < MIN]['sample'].tolist()); S = S[S.cells_total >= MIN].reset_index(drop=True); print('class counts', S.label.value_counts().to_dict())
for k in ('batch', 'sex', 'her2', 'ebv', 'pdl1', 'msi', 'best_response'): print(f'\n{k} x label\n', pd.crosstab(S[k], S.label).to_string())
if DRY: sys.exit()
X = sp.vstack(mats).tocsr(); C = pd.concat(obs, ignore_index=True); genes = list(genes)
u, inv = np.unique(genes, return_inverse=True); ndup = len(genes) - len(u)
if ndup: X = (X @ sp.csr_matrix((np.ones(len(genes), np.float32), (np.arange(len(genes)), inv)), shape=(len(genes), len(u)))).tocsr(); genes = list(u)
S['cells'] = S['sample'].map(C['sample'].value_counts()).to_numpy()
meta = dict(citation='Wright et al., Cell Rep Med (2026), doi:10.1016/j.xcrm.2026.102910, PMID 42392078 (full text and Tables S1, S2 read from the PMC open-access files of PMC13400181)',
    source='GEO GSE315928: GSE315928_<patient>_B.h5ad (33 baseline files of 94); clinical data from the paper\'s Table S1 (mmc2.xlsx) and Table S2 (mmc3.xlsx), PMC13400181',
    label='Table S1 column "Response caegory (0 = Slow Progressor, 1 = fast progressor)": slow progressor = 1, fast progressor = 0. The grouping is the paper\'s (Results): progression-free survival above 6 months = slow (n = 22), below 6 months = fast (n = 11), 6 months being the median PFS of the phase III trials in this population; the converter checks that the group equals PFS (days) under 183 and that Table S2 gives the same group for all 33 patients. Slow progressors include patients censored without progression after more than 6 months',
    timing='pre-treatment: file suffix B = baseline biopsy of the primary tumour, taken before any therapy in treatment-naive patients (GEO sample record: biopsies one day prior to cycle 1, one day before cycle 2 and one day before cycle 7; paper, Results: biopsies at baseline, after one cycle of chemotherapy (F1) and after seven cycles with pembrolizumab (F2); F1 and F2 are not used)',
    treatment='first-line 5-FU / platinum, pembrolizumab added from cycle 2, trastuzumab for HER2-positive tumours (phase II trial NCT04249739, Samsung Medical Center)',
    tissue='primary gastric tumour, endoscopic biopsy, all cells', assay='droplet scRNA-seq with paired scTCR-seq, reads quantified with Cell Ranger 5.0 (10x Genomics software; neither the paper text nor the GEO record names the kit), cells; one centre',
    note=f'COUNTS ARE RECOVERED, EXACTLY: the deposit holds only X = log1p(count / total_counts * {TARGET:g}); counts = expm1(X) * obs total_counts / {TARGET:g}, asserted for every cell to be within 0.02 of integers and to sum to total_counts. Cells are the authors\' QC-passed cells (paper: DoubletDetection, over 20% mitochondrial reads or over 6,000 genes removed); celltype = obs annot_final, celltype_major = obs annot_1st. Minority class has 11 patients, one under the 12 this pass asked for. samples.csv columns detail, best_response, pfs_days, pd_event, os_days and death are outcomes and must never be used as features; the per-patient PFS and OS are also in docs/survival/{NAME}.csv. batch is obs batch as deposited: every baseline file has its own value, so NO SHARED-BATCH INFORMATION IS RELEASED and label x batch cannot be checked. {ndup} duplicate gene symbols summed. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped.',
    converter='prep/gastric_wright_2026.py')
cols = ['sample', 'patient', 'label', 'detail', 'best_response', 'pfs_days', 'pd_event', 'os_days', 'death', 'batch', 'sex', 'age', 'her2', 'ebv', 'pdl1', 'msi', 'cells_total', 'cells']
c = Cohort(NAME, X, genes, C, S[cols], meta); save(c, ROOT); print('saved', ROOT, c.name, c.X.shape, c.samples.label.value_counts().to_dict(), 'max count', X.data.max(), 'duplicates summed', ndup)
src = 'Table S1 (mmc2.xlsx) of Wright et al. 2026, PMC13400181: '
E = pd.concat([pd.DataFrame({'patient': S.patient, 'endpoint': 'PFS', 'time': S.pfs_days, 'time_unit': 'days', 'event': S.pd_event, 'source': src + 'PFS (days); PD 0 = no progression, 1 = progression'}),
               pd.DataFrame({'patient': S.patient, 'endpoint': 'OS', 'time': S.os_days, 'time_unit': 'days', 'event': S.death, 'source': src + 'OS (days); vital status 0 = alive, 1 = dead'})])
os.makedirs('docs/survival', exist_ok=True); E[['patient', 'time', 'time_unit', 'event', 'source', 'endpoint']].to_csv(f'docs/survival/{NAME}.csv', index=False); print('wrote', f'docs/survival/{NAME}.csv', len(E))
