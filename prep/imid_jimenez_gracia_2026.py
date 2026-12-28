"""Inflammation Atlas (Jimenez-Gracia et al. 2026, Nat Med, doi:10.1038/s41591-025-04126-3; Zenodo 10.5281/zenodo.14851902):
PBMC, 10x 3' v3, genotype-multiplexed. Only the in-house studies SCGT00 and SCGT00val carry a therapy response: 208 patients with
six immune-mediated diseases (RA, PS, PSA, CD, UC, SLE), one sample each (sample ids end _T0).
Label = column `therapyResponse` of INFLAMMATION_ATLAS_afterQC_sampleMetadata.csv: R = 1, NR = 0 ("na" dropped).
The labelled samples are spread over the three h5ad files (main 149, validation 27, external 32); all three are read and
written as ONE cohort with a `disease` column. Genes = the 22,838 Ensembl ids of the main file (the external file has more;
its extra genes are dropped). Cells annotated Doublets or LowQuality_cells (main file only) are removed before capping.
Supplementary_Table_1.xlsx gives the split (sheet bySampleID_afterQC), a finer treatmentStatus and the multiplexing pool.
Usage: python3 -P prep/imid_jimenez_gracia_2026.py"""
import sys, os, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort, save
from prep.xlsx_rows import rows
CAP = 2000; MIN = 50; R = 'raw/zenodo_14851902/'; DROP = ['Doublets', 'LowQuality_cells']
M = pd.read_csv(R + 'INFLAMMATION_ATLAS_afterQC_sampleMetadata.csv'); assert M.sampleID.is_unique; S = M[M.therapyResponse.isin(['R', 'NR'])].copy(); assert len(S) == 208 and S.patientID.is_unique and set(M.therapyResponse) == {'R', 'NR', 'na'}
T = rows(R + 'Supplementary_Table_1.xlsx', 2); B = pd.DataFrame(T[1:], columns=T[0]).set_index('sampleID'); T = rows(R + 'Supplementary_Table_1.xlsx', 3); P = pd.DataFrame(T[1:], columns=T[0]).set_index('sampleID')
assert (B.therapyResponse[S.sampleID].to_numpy() == S.therapyResponse).all() and (B.patientID[S.sampleID].to_numpy() == S.patientID).all() and set(P.index) == set(S.sampleID)             # sheet and csv agree on every labelled sample
S['split'] = B.datasetSplitting[S.sampleID].to_numpy(); S['treatment_status'] = B.treatmentStatus[S.sampleID].to_numpy(); S['pool'] = P.patientPool[S.sampleID].to_numpy()
def cat(o, k): g = o[k]; return np.array([x.decode() if isinstance(x, bytes) else x for x in g['categories'][:]], dtype=object)[g['codes'][:]]
r = np.random.default_rng(0); Xs, Cs, ens0, sym0 = [], [], None, None
for name in ('main', 'validation', 'external'):
    f = h5py.File(f'{R}INFLAMMATION_ATLAS_{name}_afterQC.h5ad', 'r'); o = f['obs']; l1, l2 = ('Level1', 'Level2') if 'Level1' in o else ('Level1pred', 'Level2pred')
    D = pd.DataFrame({'sample': cat(o, 'sampleID'), 'celltype': cat(o, l2), 'celltype_major': cat(o, l1)}); ok = (D['sample'].isin(set(S.sampleID)) & ~D.celltype_major.isin(DROP)).to_numpy()
    print(name, 'cells', len(D), 'of labelled samples', int(D['sample'].isin(set(S.sampleID)).sum()), 'after removing', DROP, int(ok.sum()), flush=True); keep = np.zeros(len(D), bool)
    for s, ix in D[ok].groupby('sample').indices.items(): ix = np.flatnonzero(ok)[ix]; S.loc[S.sampleID == s, ['cells_total', 'file']] = [len(ix), name]; keep[ix if len(ix) <= CAP else r.choice(ix, CAP, replace=False)] = True
    v = f['var']; ens = v['ensembl_gene_id'][:].astype(str); sym = v['symbol/categories'][:].astype(str)[v['symbol/codes'][:]]; assert (v['symbol/codes'][:] >= 0).all() and len(set(ens)) == len(ens)
    if ens0 is None: ens0, sym0 = ens, sym
    col = pd.Series(np.arange(len(ens0)), index=ens0).reindex(ens).fillna(-1).to_numpy().astype(np.int64); assert (np.sort(col[col >= 0]) == np.arange(len(ens0))).all() and (sym[col >= 0] == sym0[col[col >= 0]]).all()   # every gene of the main file is present, with the same symbol
    g = f['X']; assert g.attrs['encoding-type'] == 'csr_matrix' and g['data'].dtype.kind == 'i'; ip = g['indptr'][:].astype(np.int64); rr_all = np.flatnonzero(keep); dat, ind, ptr = [], [], [0]; a = 0
    while a < len(rr_all):                                        # kept rows are read in runs spanning at most 40,000 file rows, so memory stays bounded
        e = a + int(np.searchsorted(rr_all[a:a + 20000], rr_all[a] + 40000)); rr = rr_all[a:e]; a = e; lo, hi = ip[rr[0]], ip[rr[-1] + 1]; d = g['data'][lo:hi]; i = col[g['indices'][lo:hi]]
        for x in rr: dd = d[ip[x] - lo:ip[x + 1] - lo]; ii = i[ip[x] - lo:ip[x + 1] - lo]; m = ii >= 0; dat.append(dd[m].astype(np.float32)); ind.append(ii[m].astype(np.int32)); ptr.append(ptr[-1] + int(m.sum()))
        print(name, a, len(rr_all), flush=True)
    Xs.append(sp.csr_matrix((np.concatenate(dat), np.concatenate(ind), np.array(ptr)), shape=(len(rr_all), len(ens0)))); Cs.append(D[keep])
X = sp.vstack(Xs).tocsr(); assert abs(X.data - np.round(X.data)).max() == 0 and X.data.min() >= 0; X.eliminate_zeros(); C = pd.concat(Cs, ignore_index=True)
u, inv = np.unique(sym0, return_inverse=True); print('duplicate symbols summed:', len(sym0) - len(u)); X = (X @ sp.csr_matrix((np.ones(len(sym0), np.float32), (np.arange(len(sym0)), inv)), shape=(len(sym0), len(u)))).tocsr()
assert S.cells_total.notna().all(); S = S[S.cells_total >= MIN].rename(columns={'sampleID': 'sample', 'patientID': 'patient', 'therapyResponse': 'detail', 'studyID': 'study'}); S['label'] = (S.detail == 'R').astype(int); S['cells_total'] = S.cells_total.astype(int)
S['cells'] = S['sample'].map(C['sample'].value_counts()); um = np.asarray(X.sum(1)).ravel(); print('UMI per kept cell: min', um.min(), 'median', np.median(um), 'max count', X.data.max())
tab = pd.crosstab(S.disease, S.detail); dis = '; '.join(f'{d} {int(tab.loc[d, "R"])} R / {int(tab.loc[d, "NR"])} NR' for d in tab.index); ts = S.treatment_status.value_counts().to_dict()
c = Cohort('imid_jimenez_gracia_2026', X, u, C, S[['sample', 'patient', 'label', 'detail', 'disease', 'study', 'split', 'file', 'treatment_status', 'pool', 'sex', 'age', 'cells', 'cells_total']],
           dict(citation='Jimenez-Gracia et al., Nat Med (2026), doi:10.1038/s41591-025-04126-3, PMID 41526507 (citation as recorded in docs/cohorts4.md; data record doi:10.5281/zenodo.14851902)',
                source='Zenodo 14851902 (INFLAMMATION_ATLAS_main_afterQC.h5ad, _validation_afterQC.h5ad, _external_afterQC.h5ad, INFLAMMATION_ATLAS_afterQC_sampleMetadata.csv, Supplementary_Table_1.xlsx)',
                label='column `therapyResponse` of INFLAMMATION_ATLAS_afterQC_sampleMetadata.csv (identical in Supplementary_Table_1.xlsx sheet bySampleID_afterQC): R = 1, NR = 0; samples with "na" (all other studies and the healthy controls) dropped. The response criteria are not given in the files',
                timing=f'NOT established as pre-treatment. The sample sheet gives treatmentStatus = ongoing for all 208 labelled patients, i.e. on treatment at sampling; sample ids end _T0 and timepoint_replicate is 0, but no file says whether T0 precedes the therapy whose response is recorded',
                treatment=f'therapy is NOT named for the SCGT00 patients (Supplementary_Table_1 treatmentStatus = "ongoing"); for the 32 SCGT00val rheumatoid-arthritis patients the supplementary table gives TNF or antiIL6R. Counts of samples.csv column treatment_status: {ts}',
                note=f'One cohort across six diseases (samples.csv column disease): {dis}. Response rate is close to balanced within every disease and within most multiplexing pools (column pool, 8 patients each). The patients come from three files (column file; split = the atlas\'s own split, study = SCGT00 or SCGT00val); SCGT00val is a separate RA study. Genes: the 22,838 Ensembl ids of the main and validation files, also all present in the external file, whose further genes are dropped; duplicate gene symbols summed. Cells annotated {DROP} by the authors (main file only) are removed before capping, so cells_total counts the remaining cells. celltype / celltype_major = authors\' Level2 / Level1 in the main file and the predicted Level2pred / Level1pred in the validation and external files. Cells capped at {CAP} per sample, seed 0; samples under {MIN} cells dropped'))
save(c); print('saved', c.X.shape, 'patients', c.samples.patient.nunique(), c.samples.label.value_counts().to_dict()); print(pd.crosstab([c.samples.file, c.samples.study, c.samples.disease], c.samples.detail)); print(c.samples.cells_total.describe())
