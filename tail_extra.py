"""python tail_extra.py <cohort>   A label-free "tail" block: for each principal component of the bag cache (runs/prep/<cohort>.npz,
the 30 components the PCA-space methods use), the 5th and 95th percentile over the sample's own cells (linear interpolation; minimum
and maximum when the sample has fewer than 20 cells). 60 features: the 30 lower tails, then the 30 upper tails. Every other block of
ours_v1 is an average over cells; this one keeps the extremes that an average washes out. Saves runs/blocks/<cohort>.extra_tail.npz
(rep `pca_tail`, block `tail`); bench.py standardises it on the training rows like every other block.
Pre-specified on 2026-12-27 and run once (methods pca_tail and ours_v3t); not tuned afterwards."""
import sys, os, numpy as np
name = sys.argv[1]; d = np.load(f'runs/prep/{name}.npz'); Z, sidx = d['Z'], d['sidx']; b = np.load(f'runs/blocks/{name}.npz'); ns = len(b['y']); assert (d['y'] == b['y']).all(), 'bag cache does not match the block file'
order = np.argsort(sidx, kind='stable'); st = np.r_[0, np.cumsum(np.bincount(sidx, minlength=ns))]; out = np.zeros((ns, 2 * Z.shape[1]), np.float32); few = 0
for i in range(ns):
    z = Z[order[st[i]:st[i + 1]]]; assert len(z), f'sample {i} has no cells'
    if len(z) < 20: lo, hi = z.min(0), z.max(0); few += 1
    else: lo, hi = np.percentile(z, [5, 95], axis=0)
    out[i] = np.r_[lo, hi]
assert np.isfinite(out).all(); tmp = f'runs/blocks/.{name}.tail_tmp.npz'; np.savez(tmp, **{'pca_tail.tail': out}); os.replace(tmp, f'runs/blocks/{name}.extra_tail.npz')
print('saved', name, out.shape, 'samples under 20 cells:', few, flush=True)
