"""tools/fm_emb_compare.py <cohort> <a.npz> <b.npz>   Compares two cell-embedding files of the same cells (idx must be equal).
Prints one JSON line: per-cell cosine similarity (median, 5th percentile, minimum) and, for the per-sample mean embeddings that the
`_mean` representations use, the cosine between the two means of each sample and the size of the change relative to the spread
between samples (norm of the difference of a sample's two means / median distance between the means of different samples in a).
Used to measure the UCE letter-case fix (docs/fm_preprocessing_audit.md).   Run: taskset -c 24-25 python3 -I tools/fm_emb_compare.py ..."""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
import numpy as np, pandas as pd
name, fa, fb = sys.argv[1:4]; a, b = np.load(fa), np.load(fb); assert len(a['idx']) == len(b['idx']) and (a['idx'] == b['idx']).all(), 'different cells'
A, B = a['E'].astype(np.float64), b['E'].astype(np.float64); cos = lambda x, y: (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-12)
cells = pd.read_csv(f'data/{name}/cells.csv', dtype={'sample': str}, usecols=['sample']); S = pd.read_csv(f'data/{name}/samples.csv', dtype={'sample': str})
cells = cells[cells['sample'].isin(S['sample']).to_numpy()].reset_index(drop=True); s = pd.factorize(cells['sample'].to_numpy()[a['idx']])[0]; n = s.max() + 1      # cell order as in spr.data.Cohort
mean = lambda E: np.stack([E[s == k].mean(0) for k in range(n)]); MA, MB = mean(A), mean(B); d = np.linalg.norm(MA - MB, axis=1)
D = np.linalg.norm(MA[:, None] - MA[None], axis=2); between = float(np.median(D[np.triu_indices(n, 1)])); c = cos(A, B); cm = cos(MA, MB)
print(json.dumps(dict(cohort=name, a=fa, b=fb, cells=int(len(c)), samples=int(n), cell_cos_median=round(float(np.median(c)), 5), cell_cos_p05=round(float(np.percentile(c, 5)), 5), cell_cos_min=round(float(c.min()), 5),
                      sample_mean_cos_median=round(float(np.median(cm)), 6), sample_mean_cos_min=round(float(cm.min()), 6), sample_mean_shift_median=round(float(np.median(d)), 5), sample_mean_shift_max=round(float(d.max()), 5),
                      between_sample_distance_median=round(between, 5), shift_over_between_median=round(float(np.median(d)) / between, 4), shift_over_between_max=round(float(d.max()) / between, 4))))
