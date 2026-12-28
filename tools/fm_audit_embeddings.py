"""tools/fm_audit_embeddings.py   Read-only audit helper: integrity of the stored cell embeddings runs/emb/<cohort>_<model>.npz.
Per file: cells embedded, cells per sample (min / max), samples of the cohort with no embedded cell, all-zero rows (cells that the
script could not tokenise are left as zero vectors), and whether the cell draw (idx) is the same as Geneformer V2's for the cohort.
Run:  taskset -c 29 python3 -I tools/fm_audit_embeddings.py"""
import sys, os, glob, json, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
T = ['geneformer_v1', 'geneformer_v2', 'geneformer_v2big', 'geneformer_v2cancer', 'scgpt', 'uce4', 'uce33', 'scvi_census']
for d in sorted(os.listdir('data')):
    fs = {t: f'runs/emb/{d}_{t}.npz' for t in T if os.path.exists(f'runs/emb/{d}_{t}.npz')}
    if not fs: continue
    cells = pd.read_csv(f'data/{d}/cells.csv', dtype={'sample': str}, usecols=['sample']); S = pd.read_csv(f'data/{d}/samples.csv', dtype={'sample': str})
    keep = cells['sample'].isin(S['sample']).to_numpy(); cells = cells[keep].reset_index(drop=True); S = S[S['sample'].isin(cells['sample'])]      # as spr.data.Cohort
    sidx = pd.Categorical(cells['sample'], categories=S['sample']).codes; n = np.bincount(sidx, minlength=len(S)); ref = None
    for t, f in fs.items():
        z = np.load(f); idx, E = z['idx'], z['E']; assert idx.max() < len(cells), (d, t, 'idx beyond the cohort: stale embedding')
        per = np.bincount(sidx[idx], minlength=len(S)); zero = int((np.abs(E).sum(1) == 0).sum())
        if t.startswith(('geneformer', 'scgpt', 'uce')):
            if ref is None: ref = idx
            same = bool(len(idx) == len(ref) and (idx == ref).all())
        else: same = None
        print(json.dumps(dict(cohort=d, model=t, cells_in_cohort=int(len(cells)), embedded=int(len(idx)), dim=int(E.shape[1]), samples=int(len(S)), per_sample_min=int(per.min()), per_sample_max=int(per.max()),
                              samples_without_cells=int((per == 0).sum()), samples_under_cap_fully_embedded=bool((per[n <= 500] == n[n <= 500]).all()), zero_rows=zero, nonfinite=int((~np.isfinite(E)).sum()), same_draw_as_first=same,
                              mtime=int(os.path.getmtime(f)), data_mtime=int(os.path.getmtime(f'data/{d}/counts.npz')))), flush=True)
