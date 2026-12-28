"""python3 fm/pulsar_embed.py <cohort> [--seed N --compare]   PULSAR donor embeddings, zero-shot, as two sample representations.

PULSAR (Pang et al., bioRxiv doi:10.1101/2025.11.24.685470; code github.com/snap-stanford/PULSAR, MIT) is a transformer over a
donor's cells: input 1,280-d UCE 33-layer cell embeddings, output a 512-d donor embedding. Two public checkpoints are used, both
self-supervised only: `pulsar_all` = KuanP/PULSAR-all-tissue (stage 1, pan-tissue) and `pulsar_pbmc` = KuanP/PULSAR-pbmc (stage 2,
continued on blood). KuanP/PULSAR-aligned is NOT used: it was fine-tuned with disease labels.

Reads runs/emb/<cohort>_uce33.npz (E = cells x 1280, idx = positions in the cohort's cell order; sample of a cell = sidx[idx] from
runs/prep/<cohort>.npz) and writes runs/blocks/<cohort>.extra_pulsar.npz with keys `pulsar_all.pulsar_all` and
`pulsar_pbmc.pulsar_pbmc` (samples x 512 float32, rows in the sample order of runs/blocks/<cohort>.npz), which bench.py merges into
the cohort's blocks; a line of counts goes to runs/blocks/<cohort>.extra_pulsar.json. With `--seed N --compare` nothing is written:
the embeddings are recomputed with sampling seed N and the per-sample cosine similarity to the saved file is printed.

The recipe is the authors' reference inference, `extract_donor_embeddings_from_h5ad`, at commit 7a806fe of the repository
(third_party/pulsar, file src/pulsar/utils.py unless another file is named):
 * Cells per donor: 1,024 (`sample_cell_num=1024`, utils.py:103, used at :160; every example notebook passes 1024).
 * Sampling: `np.random.choice(num_cells, max_length, replace=True)` when the donor has fewer than 1,024 cells (utils.py:44-46);
   otherwise `replace=replace` with the function default `replace=True` (utils.py:47-48, default at :108). So the default draws
   with replacement in both cases. The same is done here. (examples/example_flu_vaccine_response.ipynb passes replace=False,
   which only matters for donors with at least 1,024 cells; no stored sample has that many, see "Deviations".)
 * Seed: `np.random.seed(seed)` with default `seed=0` (utils.py:109, :139), then one draw per donor in dataset order. Here:
   `np.random.RandomState(seed)` (the same generator as numpy's global one), one draw per sample in sample order, seed 0.
 * Normalisation: none. The stored UCE embedding is passed as it is (dataset.py:119-125 reads `adata.obsm["X_uce"]`; the only
   normalisation in dataset.py, :238-246, is under `use_hvg`, which the inference utility never sets). Our UCE embeddings have unit
   L2 norm, as UCE itself outputs them.
 * Model input: the 1,024 x 1,280 matrix; the model prepends its learned CLS vector after projecting the cells to 512-d
   (model.py:457-469). No attention mask, no cell-state ids, no positional encoding.
 * Donor embedding: encoder output at position 0, `output[0][:, 0, :]` (utils.py:185), 512-d. The decoder and `out_proj` are not
   used. The model is in eval mode (utils.py:165), so dropout is off and the batch composition does not matter (batch size 10
   here as in utils.py:106).
 * Resamples: one (`resample_num=1`, utils.py:104; no notebook changes it and each takes `["embedding"][0]`). Not averaged here
   either.

Deviations from the reference, to be disclosed wherever these numbers are shown:
 1. Fewer cells than the model's context. The stored UCE-33 embeddings cover at most 500 cells per sample (fm/uce_embed.py draws
    500 without replacement, fixed seed), so every sample has fewer than 1,024 embedded cells and is filled to 1,024 by sampling
    with replacement: the authors' own rule for small donors (utils.py:44-46), but applied here to all samples, including those
    with 1,024 or more cells in the data. The script prints and saves the number of samples affected.
 2. Precision. The reference runs the model and the input in bfloat16 on a GPU (utils.py:178; notebooks:
    `pulsar_model.to(torch.bfloat16)`). Here: float32 on the CPU; the input is the stored float16 embedding.
 3. Loading. Weights are read with safetensors (no pickle) into the authors' `PULSAR` class built from the checkpoint's
    config.json, instead of `PULSAR.from_pretrained`. The all-tissue file stores the model under the prefix `pulsar.` plus five
    tensors of the training head (`mask_element`, `in_proj_mask_embedding.proj_{1,2}.{weight,bias}`), which its model card says
    are unused at inference; the prefix is removed, exactly those five are dropped, and the load is strict.
 4. Tissue. The card of PULSAR-pbmc says it "might not work for tissue types other than PBMC"; it is run on every cohort anyway
    so that both columns are complete.
"""
import sys, os, json, time, numpy as np
os.environ['CUDA_VISIBLE_DEVICES'] = ''                                           # CPU only
import torch
torch.set_num_threads(2); torch.set_num_interop_threads(1)
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = {'pulsar_all': 'all_tissue', 'pulsar_pbmc': 'pbmc'}                       # models/pulsar/<dir>/{config.json, model.safetensors}
HEAD = {'mask_element', 'in_proj_mask_embedding.proj_1.weight', 'in_proj_mask_embedding.proj_1.bias', 'in_proj_mask_embedding.proj_2.weight', 'in_proj_mask_embedding.proj_2.bias'}
NCELL, BATCH = 1024, 10

def load_model(d):
    """The authors' PULSAR class with the weights of models/pulsar/<d>, strict."""
    sys.path.insert(0, f'{R}/third_party/pulsar/src'); from pulsar.model import PULSAR, PULSARConfig; sys.path.pop(0)
    from safetensors.torch import load_file
    cfg = PULSARConfig(**json.load(open(f'{R}/models/pulsar/{d}/config.json'))); assert cfg.input_size == 1280 and cfg.seq_length == NCELL
    sd = load_file(f'{R}/models/pulsar/{d}/model.safetensors')
    if any(k.startswith('pulsar.') for k in sd):
        extra = {k for k in sd if not k.startswith('pulsar.')}; assert extra == HEAD, sorted(extra ^ HEAD); sd = {k[7:]: v for k, v in sd.items() if k.startswith('pulsar.')}
    m = PULSAR(cfg); m.load_state_dict(sd, strict=True); return m.float().eval()

def draws(counts, seed):
    """The reference's draw: one np.random.choice(n, 1024, replace=True) per sample, in order, from a generator seeded once."""
    r = np.random.RandomState(seed); return [r.choice(int(n), NCELL, replace=True) for n in counts]

def embed(name, seed=0):
    e = np.load(f'{R}/runs/emb/{name}_uce33.npz'); E, idx = e['E'], e['idx']; p = np.load(f'{R}/runs/prep/{name}.npz'); b = np.load(f'{R}/runs/blocks/{name}.npz'); ns = len(b['y'])
    assert (p['y'] == b['y']).all(), 'bag cache does not match the block file'; assert E.shape == (len(idx), 1280), E.shape
    s = p['sidx'][idx]; rows = [np.flatnonzero(s == i) for i in range(ns)]; cnt = np.array([len(x) for x in rows]); full = np.bincount(p['sidx'], minlength=ns)
    assert cnt.min() > 0, f'samples without embedded cells: {np.flatnonzero(cnt == 0).tolist()}'
    D = draws(cnt, seed) if (cnt < NCELL).all() else None; assert D is not None, 'a sample has 1,024 or more embedded cells: decide the replace rule first (see docstring)'
    X = np.stack([E[rows[i][D[i]]] for i in range(ns)])                         # samples x 1024 x 1280, float16
    info = dict(cohort=name, samples=int(ns), seed=seed, cells_embedded_min=int(cnt.min()), cells_embedded_median=float(np.median(cnt)), cells_embedded_max=int(cnt.max()),
                samples_under_1024_embedded=int((cnt < NCELL).sum()), samples_with_1024_or_more_cells_in_cohort=int((full >= NCELL).sum()))
    out = {}
    for rep, d in CKPT.items():
        m = load_model(d); Z = np.zeros((ns, m.config.hidden_size), np.float32)
        with torch.no_grad():
            for a in range(0, ns, BATCH): Z[a:a + BATCH] = m(torch.from_numpy(X[a:a + BATCH].astype(np.float32)))[0][:, 0, :].numpy()
        assert np.isfinite(Z).all(), rep; assert Z.std(0).max() > 0, rep + ': constant across samples'; out[f'{rep}.{rep}'] = Z; del m
    return out, info

if __name__ == '__main__':
    a = sys.argv[1:]; name = a[0]; seed = int(a[a.index('--seed') + 1]) if '--seed' in a else 0; t = time.time(); out, info = embed(name, seed); f = f'{R}/runs/blocks/{name}.extra_pulsar.npz'
    if '--compare' in a:
        ref = np.load(f); cos = lambda A, B: (A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)
        for k, Z in out.items(): c = cos(Z, ref[k]); print(f'{name} {k.split(".")[0]} seed {seed} vs saved: cosine per sample mean {c.mean():.4f} min {c.min():.4f}', flush=True)
        sys.exit()
    assert seed == 0, 'the saved block uses the reference seed 0; other seeds only with --compare'
    tmp = f'{R}/runs/blocks/.{name}.pulsar_tmp.npz'; np.savez(tmp, **out); os.replace(tmp, f); json.dump(info, open(f[:-4] + '.json', 'w'))
    print('saved', name, {k: v.shape for k, v in out.items()}, 'samples', info['samples'], 'with fewer than 1024 embedded cells:', info['samples_under_1024_embedded'],
          '| of these with 1024 or more cells in the cohort:', info['samples_with_1024_or_more_cells_in_cohort'], f'| embedded cells per sample {info["cells_embedded_min"]}-{info["cells_embedded_max"]} | {time.time() - t:.0f}s', flush=True)
