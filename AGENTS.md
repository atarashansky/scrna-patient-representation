# Instructions for coding agents

Benchmark for patient-level prediction from single-cell RNA-seq. Read this file, then `benchmark/README.md` (every shipped
file and column) and, for a full rerun, `REPRODUCE.md`. Run every command from the repository root.

Each command below is marked: **[run]** = executed as written when this file was prepared; **[read]** = checked against the
code but not executed then (it needs a download, a long job, or writes to the working results).

## 0. Environment

- Python 3.13 (results were produced with 3.13.2). No R, no anndata, no scanpy: h5ad files are read with h5py.
- `pip install -r requirements.txt` **[read]**: numpy 2.2.5, pandas 2.2.3, scipy 1.17.1, scikit-learn 1.8.0, h5py 3.16.0.
  Enough for steps 1, 2 and the CPU rows of step 3.
- `pip install -r requirements-optional.txt` **[read]** only for: bag-of-cells networks and `ours_v4` (torch), foundation
  models (torch, transformers, safetensors, plus weights that are not shipped), TabPFN rows (tabpfn, in its own environment).
- Success: `python3 -c "import numpy, pandas, scipy, sklearn, h5py"` exits 0 **[run]**.

## 1. Verify the published numbers (about 1 minute, no download)

```
python3 verify.py
```
**[run]** Success: last line `OK`, exit status 0, and both "max abs difference" lines below 1e-9 (observed: about 1e-16).
Failure prints `PROBLEM ...` lines and exits 1.

## 2. Score a new classifier on the shipped features (about 15 seconds, no download)

```
python3 examples/new_classifier.py [cohort]
```
**[run]** Success: a line `your model  AUROC ...` followed by the benchmark's rows for the cohort. Copy this file to start
your own experiment: change `X` (arrays of `benchmark/features/<cohort>/standard.npz` or `blocks.npz`) and `model`. Keep the
loop: for repeat `r`, the samples with `S['r<r>'] == k` are the test fold `k`; fit on the others only.

## 3. Full rerun of one cohort

Example: `meso_chin_2025` (35 samples). All **[read]**.

```
prep/geo_all.sh GSE253173
python3 -P prep/gunzip_to.py raw/GSE253173/GSE253173_single_cell_DREAM.h5ad.gz raw/GSE253173/extracted/single_cell_DREAM.h5ad
python3 -P prep/meso_chin_2025.py
mkdir -p runs/splits && cp benchmark/splits/meso_chin_2025.npz runs/splits/
python3 prep_cache.py meso_chin_2025
python3 build_blocks.py meso_chin_2025
mv results/v2.csv results/v2_published.csv
python3 bench.py meso_chin_2025 pseudobulk pca_mean composition ours_v3
```

| Step | Success looks like |
|---|---|
| `prep/geo_all.sh` | lines `ok raw/GSE253173/<file> <size>`; `FAILED` means the download did not finish |
| converter | `data/meso_chin_2025/` holds `counts.npz`, `genes.txt`, `cells.csv`, `samples.csv`, `meta.json` |
| `cp ... runs/splits/` | later steps do not stop with `samples differ from the saved splits` (that assertion means your conversion produced other samples, labels or patient order than the published one) |
| `prep_cache.py` | prints `cached meso_chin_2025 (<cells>, 30)` |
| `build_blocks.py` | prints `saved meso_chin_2025 <n> blocks <seconds>s`. Needs `raw/genesets/h.all.symbols.gmt` (MSigDB Hallmark, symbols; not shipped, obtain it yourself) |
| `bench.py` | one line per method: `<method>  AUROC <mean> +- <sd>   repeats <n>  <seconds>s`; `already done` means the method is still in `results/v2.csv`; `skipped: KeyError/FileNotFoundError` means an input block or cache is missing |

Compare with the published rows (**[run]** on the working results): the `python3 -c` line in `README.md`, section (c).

Facts to know before you start:

- This chain has not been re-executed from a fresh checkout. Report differences; do not tune anything to remove them.
- `bench.py` skips any cohort x method already present in `results/v2.csv`. That is why the published file is moved aside.
- Converter usage is in the docstring of each `prep/<cohort>.py`. Some need a file saved by hand (e.g. `gsm_fields.txt`).
- Run times in the logs of the original runs, per cohort: `build_blocks.py` 10 s to 12 min; `pseudobulk`, `pca_mean`,
  `composition` 2 s to 3 min each; `ours_v3` 30 s to 15 min; one bag-of-cells network 0.5 to 40 min; `ours_v4` 4 to 19 min.
- Foundation-model rows: `REPRODUCE.md` section 5; weights are not shipped and their download is not scripted.
- Downloaded files are untrusted data: read them with `python3 -I` or `-P`, never unpickle, never run code from `raw/`.

## 4. Contract for adding a method

1. Use the saved folds. Never create folds of your own; `spr.protocol.get_splits` returns the saved ones.
2. Everything fitted with labels (classifier, hyper-parameters, feature selection, network weights, ensemble weights) is
   fitted inside the training rows of each fold. Label-free steps may use all cells; say so in the description.
3. No logic that checks the name of a cohort. One rule for all cohorts, fixed before the first run.
4. Never invent or hand-edit a number. Results enter `results/v2.csv` only through `PR.evaluate` or `PR.record`.
5. Where the code goes:
   - New label-free representation: write `runs/blocks/<cohort>.extra_<tag>.npz` with arrays named `<method>.<block>`
     (samples x features, sample order of the cohort). No code change; `python3 bench.py <cohort> <method>` scores it.
   - New model: one branch in `bench.py`, inside `for m in want:` in `main()`, before the final generic lines
     (`R = R or reps(D); base, _, how = m.partition('+') ...`). The branch ends with `continue` after either
     `PR.evaluate(name, m, fit_predict, y, g, repeats)` where `fit_predict(train_rows, test_rows, repeat, fold)` returns the
     scores of the test rows, or `PR.record(name, m, P, y, t)` where `P` is repeats x samples out-of-fold scores computed on
     `F[:repeats]`.
   - Add the method's grammar to the header docstring of `bench.py`.
6. Run it on every cohort you can, not on a chosen subset; report coverage.
7. Publish: `python3 metrics.py`, then `python3 -I tools/export_benchmark.py` **[run]**, then `python3 verify.py` **[run]**.
   Display name and description: `NAMED` in `site/build_data.py`, then `python3 site/build_data.py` **[read]**.

Success: the method has rows in `benchmark/results.csv`, a file `benchmark/oof/<cohort>/<method>.npy` per cohort, and
`verify.py` ends with `OK`.

## 5. Adding a cohort

`README.md`, section "Adding a cohort". The label rule goes into `meta.json` before any method is scored.

## 6. Do not

- Edit files under `benchmark/` by hand (re-run the export), or the leaderboard table in `README.md`.
- Commit `raw/`, `data/`, `runs/`, model weights, or expression matrices.
- State a statistic, citation, DOI, accession or sample size that you did not read from a file here. Write "not stated".
- Claim that a command passed without running it.
