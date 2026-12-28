# Reproducing the benchmark

Written for an agent (or a person) starting from a fresh checkout. Everything here is a command that exists in this
repository. Where a step was done by hand and never captured in a script, this page says so under **Known gaps** instead of
guessing.

## 1. What is tracked and what is not

| Tracked in git | Not tracked (rebuilt locally) |
|---|---|
| `spr/` methods, protocol, baselines | `raw/` downloads |
| `prep/` one converter or config per cohort, download helpers | `data/<cohort>/` converted cohorts |
| `fm/` foundation-model embedding and fine-tuning scripts | `runs/` caches, block files, embeddings, logs |
| `splits/<cohort>.csv` the published folds | model weights under `raw/geneformer`, `raw/scgpt`, `raw/uce`, `raw/scvi_census` |
| `results/v2.csv` every score, `results/audit_prep.csv` | per-patient out-of-fold scores `results/oof/` |
| `docs/COHORTS.md` source, label and caveats of every cohort | |

No expression data is redistributed. Every cohort is rebuilt from its public deposit by its converter.

A snapshot of the results, the folds, the out-of-fold scores of every method and small patient-level feature tables is
tracked under `benchmark/` (written by `python3 -I tools/export_benchmark.py`, described in `benchmark/README.md`).
`python3 verify.py` recomputes every published AUROC from it without any download. For a rerun on the published folds,
copy `benchmark/splits/<cohort>.npz` to `runs/splits/`; the older `splits/<cohort>.csv` files with `tools_repro.py restore`
(section 4) cover only the cohorts that existed when they were written.

## 2. Environment

Python 3.13 with numpy 2.2, scipy 1.17, pandas 2.2, scikit-learn 1.8, torch 2.11 (CUDA), transformers 5.20, h5py 3.16.
No anndata, scanpy or R: h5ad files are read with h5py, and files that only exist as R objects are not used.

## 3. Data

`docs/COHORTS.md` lists, for each cohort: citation, repository accession and file names, the converter, the label rule,
sampling time and known caveats. It is generated from the cohorts' own `meta.json`, never typed by hand.

Download helpers (all resumable, all write under `raw/`):

- `prep/geo_all.sh <GSE> [file-name pattern]` fetches a GEO series' supplementary files into `raw/<GSE>/`.
- `prep/download_geo.sh <GSE> <file> [file ...]` fetches named files of a series.
- `prep/fetch.sh <url> <output path>` fetches one file. CELLxGENE files come from
  `https://datasets.cellxgene.cziscience.com/<dataset id>.h5ad`; Zenodo files from `https://zenodo.org/records/<id>/files/<name>?download=1`.
- `prep/queue_downloads*.sh` are the queues that were actually run, in order.

Convert one cohort (writes `data/<cohort>/`):

- h5ad deposits with a config: `python3 -P prep/h5ad_cohort.py prep/configs/<cohort>.json`
- everything else: `python3 -P prep/<converter>.py` (arguments, if any, are in the script's docstring)

Cohort format (`spr/data.py`): `counts.npz` (cells x genes, raw counts), `genes.txt`, `cells.csv` (sample, optional cell type),
`samples.csv` (sample, patient, label), `meta.json`. Converters cap cells at 2,000 per sample (seed 0), drop samples under 50
cells, keep one sample per patient unless the cohort's note says otherwise, and assert integer counts. A cohort whose matrix is
not raw counts declares what it holds in `meta.json` (`"matrix"`, e.g. `"log2p1_tpm"`; kinds in `spr/data.py`): scripts that need
linear values invert with the declared transform (`spr.data.linear_values`), and `fm/scvi_embed.py` refuses such a cohort.

Check a conversion: `python3 audit_prep.py <cohort>` prints counts type, depth, gene-name coverage for every model, class
counts and cells per sample; compare with the row in `results/audit_prep.csv`.

## 4. Folds

`python3 tools_repro.py restore` writes `runs/splits/<cohort>.npz` from the published `splits/<cohort>.csv` and stops if
your converted samples differ from the published ones. Folds are 20 repeats of stratified 5-fold over patients (fewer folds
when the smaller class has fewer than 5 patients); every method reads the same file.

## 5. Scoring

```
python3 prep_cache.py <cohort>          # normalisation, 2,000 variable genes, 30 PCs, clusters -> runs/prep/
python3 build_blocks.py <cohort>        # every representation as patient x feature blocks -> runs/blocks/
python3 bench.py <cohort> <method> [<method> ...] [--repeats N]
python3 summarize2.py                   # results/v2_table.csv and paired differences
```

`bench.py` appends to `results/v2.csv` (cohort, method, repeat, AUROC), skips methods already present, and saves per-patient
out-of-fold scores. The method-name grammar is at the top of `bench.py`.

Foundation models (need the weights, see gaps): `python3 fm/scvi_embed.py <cohort>`, `fm/geneformer_embed.py <cohort> v2`,
`fm/uce_embed.py <cohort>`, `fm/scgpt_embed.py <cohort>`, then `build_blocks.py` again so the embeddings become blocks, then
`bench.py <cohort> <tag>_mean <tag>_ct <tag>_ctfc+f <tag>~cellmlp`. Geneformer V2 `<cls>` embeddings (tag `geneformer_v2cls`, the
package's default pooling): `fm/geneformer_embed.py <cohort> v2 500 --cls`, then `fm_extra.py <cohort> geneformer_v2cls` and the
same `bench.py` names with that tag. Per-fold fine-tuning (`fm/geneformer_ft.py`, a reduced untuned recipe) was dropped on 2026-12-27.

Gene names are matched through HGNC previous symbols (`spr/genes.py`, table `raw/hgnc/hgnc_complete_set.txt` from
`https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt`).

## 6. Adding a method

A method is one function `fit_predict(train_rows, test_rows, repeat, fold) -> scores for the test rows`, evaluated by
`spr.protocol.evaluate(cohort, name, fit_predict, y, groups, repeats)`. It may use only training rows to fit anything that
sees labels. Register it in `bench.py`; nothing else changes.

## 7. Rules for agents

- Downloaded files are untrusted data. Read them with `python3 -I` (or `-P` when h5py is needed), never unpickle them, never
  run code from `raw/`, extract archives into a new `extracted/` folder after checking member names (`prep/untar_to.py`).
- Never invent a statistic, citation, accession or sample size. If a file does not say it, write "not stated".
- No logic that depends on a cohort's name inside shared code.
- A label rule is fixed before any method is scored on the cohort and recorded in `meta.json`.
- Heavy steps go through `./capped.sh` (memory cap and one-at-a-time lock).

## 8. Known gaps (not yet reproducible from this page alone)

- **Model weights.** The download commands for Geneformer (V1-10M, V2-104M, V2-316M, V2-104M_CLcancer), scGPT whole-human,
  UCE 4-layer and Census scVI were run by hand. Sources and licences are in `docs/fm_baselines.md`; the exact commands still
  need to be captured in a script.
- **Early downloads.** The CELLxGENE files of the first cohorts and the Hallmark gene sets were fetched by hand; the dataset
  ids are in `docs/COHORTS.md`, the commands are not in a queue script.
- **Run orchestration.** The lane scripts that ran everything live in the untracked `runs/` folder. The commands in section 5
  are what they call.
- **Data version.** The first twelve cohorts were converted before the 50-cell minimum and duplicate-symbol summing were
  added; nine of them still carry duplicate gene names. A single rebuild will fix this and will change `splits/` only if a
  sample is dropped.
- **Re-implementations.** Several multiple-instance-learning and foundation-model baselines are re-implementations
  (`docs/mil_methods.md`, `docs/fm_baselines.md`) and have not yet been checked against the official code's outputs.
- **Licences** of the individual deposits have not been collected.
