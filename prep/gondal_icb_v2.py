"""Gondal et al. 2025 curated immune-checkpoint collection (CELLxGENE h5ad, raw counts in raw/X): corrected converter.

prep/gondal_icb.py filtered CELLS by Combined_outcome before building samples. In a study where part of a labelled
sample's cells carry another outcome value (UT = untreated, n/a), that removes cells of some samples only, and which
samples lose cells can depend on the label. Here the outcome column is used only to LABEL samples:

  sample = study x donor x time point (Pre / Post), as before
  label  = 1 if the sample has Favourable cells and no Unfavourable cells, 0 for the reverse;
           a sample with both is dropped and reported; a sample with neither (only UT / n/a) has no label and is dropped
  cells  = ALL cells of a labelled sample, whatever their own outcome value
  then the same uniform rules as before: samples under 50 cells dropped; a study needs 10 samples and 4 patients per class

A cohort is written only for a study whose cell set differs from what prep/gondal_icb.py produced, under the name
<old name>_r2; the old folders are never touched. counts.npz is written last and moved into place in one step, because a
background loop starts scoring any folder that has samples.csv, counts.npz and meta.json.

  CORES=26-27 MEM=24G ./capped.sh python3 prep/gondal_icb_v2.py [--dry]      (--dry: tables only, writes nothing)"""
import sys, os, json, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spr.data import Cohort
DRY = '--dry' in sys.argv; LAB = ['Favourable', 'Unfavourable']; SRC = 'raw/cellxgene/gondal_icb.h5ad'
f = h5py.File(SRC, 'r'); o = f['obs']
def cat(k): c = [x.decode() for x in o[k]['categories'][:]]; return np.array(c, dtype=object)[o[k]['codes'][:]]
D = pd.DataFrame({k: cat(k) for k in ['Study_name', 'donor_id', 'pre_post', 'Combined_outcome', 'outcome', 'author_cell_type_update', 'assay', 'Cancer_type_update', 'disease']})
D['sample'] = D.Study_name + '|' + D.donor_id + '|' + D.pre_post
v = f['raw/var']; names = v['feature_name'] if 'feature_name' in v else f['var/feature_name']
genes = [x.decode() for x in (names['categories'][:][names['codes'][:]] if isinstance(names, h5py.Group) else names[:])]
g = f['raw/X']; n, ng = len(D), len(genes); ptr = g['indptr'][:]; assert len(ptr) == n + 1

def rows(idx):
    """CSR of the given (sorted) cell rows, read run by run so that only these cells are held in memory."""
    cut = np.flatnonzero(np.diff(idx) != 1) + 1; data, ind, cnt = [], [], []
    for run in np.split(idx, cut):
        a, b = ptr[run[0]], ptr[run[-1] + 1]; data.append(g['data'][a:b].astype(np.float32)); ind.append(g['indices'][a:b]); cnt.append(np.diff(ptr[run[0]:run[-1] + 2]))
    return sp.csr_matrix((np.concatenate(data), np.concatenate(ind), np.concatenate([[0], np.cumsum(np.concatenate(cnt))])), shape=(len(idx), ng))

def by_class(S, col):
    """{value of col: {'1': samples with label 1, '0': samples with label 0}}"""
    t = pd.crosstab(S[col], S.label); return {str(k): {'1': int(t.loc[k].get(1, 0)), '0': int(t.loc[k].get(0, 0))} for k in t.index}

def per_class(S, col):
    return {str(l): dict(n=int(len(x)), min=int(x.min()), median=float(x.median()), max=int(x.max())) for l, x in ((l, S.loc[S.label == l, col]) for l in (1, 0))}

report = []
for study, d in D.groupby('Study_name'):
    is_lab = d.Combined_outcome.isin(LAB)
    S = d.groupby('sample').agg(patient=('donor_id', 'first'), timepoint=('pre_post', 'first'), cells=('sample', 'size'), cancer=('Cancer_type_update', 'first'),
                                disease=('disease', lambda x: '/'.join(sorted(set(x)))), assay=('assay', lambda x: '/'.join(sorted(set(x))))).reset_index()
    L = d[is_lab].groupby('sample').agg(out=('Combined_outcome', 'first'), nout=('Combined_outcome', 'nunique'), detail=('outcome', 'first'), cells_labelled=('sample', 'size')).reset_index()
    S = S.merge(L, on='sample', how='left'); S['cells_labelled'] = S.cells_labelled.fillna(0).astype(int); S['cells_other_outcome'] = S.cells - S.cells_labelled
    other = d[~is_lab].groupby('sample').Combined_outcome.agg(lambda x: json.dumps({k: int(c) for k, c in x.value_counts().items()}))
    S['other_outcome_values'] = S['sample'].map(other).fillna('')
    unl, amb = S[S.nout.isna()], S[S.nout > 1]; S = S[S.nout == 1].copy(); S['label'] = (S.out == 'Favourable').astype(int)
    for l, x in S.groupby('label'):                       # what the old cell filter removed from samples that have a label
        report.append(dict(study=study, sample_class=LAB[1 - l], samples=len(x), cells=int(x.cells.sum()), samples_that_lost_cells=int((x.cells_other_outcome > 0).sum()), cells_removed_by_old_filter=int(x.cells_other_outcome.sum())))
    report.append(dict(study=study, sample_class='no label (only UT / n/a)', samples=len(unl), cells=int(unl.cells.sum()), samples_that_lost_cells=len(unl), cells_removed_by_old_filter=int(unl.cells.sum())))
    report.append(dict(study=study, sample_class='AMBIGUOUS (both)', samples=len(amb), cells=int(amb.cells.sum()), samples_that_lost_cells=len(amb), cells_removed_by_old_filter=int(amb.cells_other_outcome.sum())))
    if len(amb): print('AMBIGUOUS samples dropped,', study, '\n', amb.to_string(), flush=True)
    lost = S[S.cells_other_outcome > 0]
    if len(lost): print('labelled samples whose cells the old filter removed,', study, '\n', lost[['sample', 'label', 'cells', 'cells_labelled', 'cells_other_outcome', 'other_outcome_values']].to_string(index=False), flush=True)
    old = S[S.cells_labelled >= 50]; S = S[S.cells >= 50]; pp = S.groupby('patient').label.first()
    if len(S) < 10 or min(pp.sum(), len(pp) - pp.sum()) < 4: print('skip', study, 'samples', len(S), 'patients by label', pp.value_counts().to_dict()); continue
    mixed = S.groupby('patient').label.nunique(); assert (mixed == 1).all(), f'{study}: patients with two labels {mixed[mixed > 1].index.tolist()}'
    idx = d.index[d['sample'].isin(S['sample'])].to_numpy(); idx_old = d.index[is_lab & d['sample'].isin(old['sample'])].to_numpy()
    name = 'icb_' + study.lower()
    if len(idx) == len(idx_old) and (idx == idx_old).all(): print('unchanged', name, 'samples', len(S), 'cells', len(idx), '(old cell filter removed nothing from its samples; no new cohort written)', flush=True); continue
    new_samples = sorted(set(S['sample']) - set(old['sample'])); ch = S[S.cells_other_outcome > 0]
    added = d.loc[np.setdiff1d(idx, idx_old)]; added_ct = {k: int(c) for k, c in added.author_cell_type_update.value_counts().items()}
    ct_presence = {}                                      # cell types of the restored cells: in how many samples of each class and time point do they occur at all
    for ct in added_ct:
        has = d[d.author_cell_type_update == ct].groupby('sample').size(); T = S.assign(has=S['sample'].map(has).fillna(0) > 0)
        ct_presence[ct] = {f'{tp} label {l}': f'{int(x.has.sum())} of {len(x)} samples' for (tp, l), x in T.groupby(['timepoint', 'label'])}
    timing = by_class(S, 'timepoint'); assay = by_class(S, 'assay'); cells_pc = per_class(S, 'cells')
    meta = dict(citation='Gondal et al., Sci Data (2025), doi:10.1038/s41597-025-04381-6', study=study, source='CELLxGENE c1d02236-6709-4feb-b7d6-30e2a203e8d1', label='Combined_outcome: Favourable = 1',
        supersedes=name, converter='prep/gondal_icb_v2.py',
        timing=dict(kind='mixed' if len(timing) > 1 else list(timing)[0].lower(), column='pre_post (samples.csv column timepoint)', samples_by_class=timing,
                    patients_with_pre_and_post=int((S.groupby('patient').timepoint.nunique() > 1).sum()), patients=int(S.patient.nunique())),
        assay=dict(values=sorted(d.loc[idx, 'assay'].unique().tolist()), samples_by_class=assay),
        cells_per_sample_by_class=cells_pc, disease_by_class=by_class(S, 'disease'),
        fix=dict(cells_old=int(len(idx_old)), cells_new=int(len(idx)), cells_restored=int(len(idx) - len(idx_old)), samples_old=int(len(old)), samples_new=int(len(S)), samples_added=new_samples,
                 samples_with_restored_cells={r['sample']: dict(label=int(r.label), cells_restored=int(r.cells_other_outcome), outcome_values_of_restored_cells=json.loads(r.other_outcome_values)) for _, r in ch.iterrows()},
                 restored_cells_by_celltype=added_ct, presence_of_those_celltypes=ct_presence, ambiguous_samples_dropped=amb['sample'].tolist()),
        note=(f'Corrected version of {name}. prep/gondal_icb.py kept only cells whose Combined_outcome is Favourable or Unfavourable; in this study that removed '
              f'{len(idx) - len(idx_old)} cells from {len(ch)} samples ({int((ch.label == 0).sum())} with label 0, {int((ch.label == 1).sum())} with label 1), a cell filter that depended on the label. '
              f'Here the label is decided per sample from its Favourable / Unfavourable cells and all cells of a labelled sample are kept ({len(idx_old)} -> {len(idx)} cells, {len(old)} -> {len(S)} samples; '
              f'samples with both values: {len(amb)}). Restored cells by cell type: {added_ct}. '
              f'Label-associated technical covariates (samples with label 1 / label 0): time point {timing}; assay {assay}; disease {by_class(S, "disease")}; cells per sample {cells_pc}. '
              f'CAVEAT that the fix exposes and does not remove: occurrence of the restored cell types by time point and label: {ct_presence}; the source tags these cells with outcome values of their own '
              f'(samples.csv column other_outcome_values), so their presence in a sample may reflect how the collection was curated and not biology. '
              f'Sample ids are the same as in {name}; do not use both in one benchmark.'))
    S = S[['sample', 'patient', 'label', 'timepoint', 'cells', 'detail', 'cancer', 'disease', 'assay', 'cells_labelled', 'cells_other_outcome', 'other_outcome_values']]
    print(name + '_r2', 'samples', len(S), 'patients', S.patient.nunique(), 'label', S.label.value_counts().to_dict(), 'cells', len(idx), 'was', len(idx_old), flush=True); print(json.dumps(meta, indent=1), flush=True)
    if DRY: continue
    X = rows(idx); assert np.abs(X.data - np.round(X.data)).max() == 0, 'raw/X is not integer'
    c = Cohort(name + '_r2', X, genes, pd.DataFrame({'sample': d.loc[idx, 'sample'].to_numpy(), 'celltype': d.loc[idx, 'author_cell_type_update'].to_numpy()}), S, meta)
    assert len(c.cells) == len(idx) and len(c.samples) == len(S) and (np.bincount(c.sidx) == c.samples.cells.to_numpy()).all()
    out = os.path.join('data', c.name); assert not os.path.exists(os.path.join(out, 'counts.npz')), out + ' already has counts.npz; refusing to overwrite'
    os.makedirs(out, exist_ok=True); open(f'{out}/genes.txt', 'w').write('\n'.join(c.genes) + '\n'); c.cells.to_csv(f'{out}/cells.csv', index=False); c.samples.to_csv(f'{out}/samples.csv', index=False)
    json.dump(c.meta, open(f'{out}/meta.json', 'w'), indent=1)
    with open(f'{out}/counts.partial', 'wb') as h: sp.save_npz(h, c.X)          # counts last, moved into place in one step
    os.replace(f'{out}/counts.partial', f'{out}/counts.npz'); print('saved', c.name, c.X.shape, flush=True)
print(pd.DataFrame(report).to_string(index=False))
