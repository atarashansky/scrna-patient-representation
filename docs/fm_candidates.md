# Foundation-model candidates not yet integrated

Compiled 2026-12-27. Web reading only: Hugging Face (HF) API file listings, model cards, GitHub READMEs and
licence files, arXiv/bioRxiv pages, Crossref. No weights or datasets were downloaded, nothing was run, no licence
was accepted and no site was signed in to.

Already integrated and not covered here: Geneformer V1 / V2-104M / V2-316M / V2-104M_CLcancer, scGPT whole-human,
UCE 4-layer, Census scVI. `docs/fm_baselines.md` (2026-12-24) holds the architecture and re-implementation notes for
most models below; this page adds what that page left open (pretraining corpus, donor-level evidence, access and
licence mechanics, newly found models) and gives one ranking. Where nothing changed, the entry says "see
fm_baselines".

**Marks.** [API] = HF API listing read today (sizes, gating flag, licence tag). [C] = model card or README opened
today. [P] = paper page opened today (through an automatic summariser: re-read numbers before citing).
[fb] = taken from `docs/fm_baselines.md`, not re-opened. "Not verified" = could not be opened or was not found.
GPU memory and speed figures are estimates unless a source is quoted; nothing was benchmarked.

## 0. Findings that change earlier notes

1. **PULSAR needs UCE 33-layer embeddings, not the 4-layer ones the repo has.** PULSAR methods section 4.1.2:
   "Universal Cell Embeddings (UCE, 33 Layers 650M Parameters)" [P]. The UCE README says embeddings of the two
   checkpoints are not interchangeable [fb]. `runs/emb/*_uce4.npz` cannot be fed to PULSAR. This settles the open
   point in `docs/missing_baselines.md` section 5.
2. **A third PULSAR checkpoint exists**: `KuanP/PULSAR-all-tissue` (stage-1, pan-tissue, 2026-10-14) [API][C]. The
   card of `PULSAR-pbmc` says it "might not work for tissue types other than PBMC"; the all-tissue model is the one
   to use for tumour cohorts.
3. **TEDDY weights are public** (`Merck/TEDDY`, Apache-2.0 tag, safetensors) [API][C]. `missing_baselines.md` had
   "weights not confirmed".
4. **Pretraining overlap is the rule, not the exception.** Every candidate except CancerFoundation was trained on
   CELLxGENE and/or scBaseCount (SRA-wide). `docs/COHORTS.md` lists at least seven benchmark cohorts taken from
   CELLxGENE (cart_li_2023, covid_combat_2022, covid_ifn_2021, covid_ren_2021, covid_stephenson_2021, icb_bassez,
   icb_alvarez_breckenridge) and the rest from GEO. Self-supervised exposure to the cells is likely for most models;
   exposure to **disease labels** was found for TEDDY (annotation supervision), PULSAR-aligned and
   Stack-Large-Aligned (donor / cell-type alignment). Which Census release contains which cohort was not checked.
5. **Scale of a run.** The 24 cohorts embedded so far hold 888,341 capped cells (`runs/emb/*_uce4.npz`). Any model
   slower than about 20 cells/s needs more than 12 GPU hours.
6. **Licences accepted by downloading.** The Arc Institute model licences (STATE, Stack) state "By downloading ...
   You acknowledge that You accept and agree to be bound" [C]. There is no click-through, form or login, but the
   download itself is the acceptance. Owner decision (section 4).

## 1. Ranked table

Rank = expected value for the benchmark: recognised by the field x feasible on one 16 GB GPU x openly downloadable.
"Gated" is the HF API flag; all entries below are `gated: False` or hosted without login unless stated.

| # | Model | Weights (location, size) | Format | Licence (weights) | Params | 16 GB | Input | Trained on | Main risk |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **UCE 33-layer** | figshare 24320806, `33l_8ep_1024t_1280.torch` 5,686 MB [fb]; HF mirror `minwoosun/uce-650m` 5,686 MB [API] | torch pickle | MIT (repo; figshare has no licence field) | ~650M | fits at small batch; slow (est. ~10 cells/s) | raw counts, symbols | 36M cells, CELLxGENE-based corpus (paper, not re-read) | GPU time: est. about one day for 888k cells |
| 2 | **PULSAR** (`-all-tissue`, `-pbmc`) | HF `KuanP/PULSAR-all-tissue` 358.7 MB, `KuanP/PULSAR-pbmc` 349.5 MB [API] | safetensors | MIT | 87.4M / 89.7M | trivial | 1,280-d UCE-33l cell embeddings, 1,024 cells per donor | Census LTS 2023-07-25, 36.2M cells, 6,807 samples; pbmc: +8.7M blood cells | depends on rank 1; PBMC scope; cohort overlap |
| 3 | **scFoundation** | official SharePoint; HF `genbio-ai/scFoundation` `models.ckpt` 1,432.6 MB [fb] | torch pickle (dict of configs + state dicts) | **"scFoundation License", non-commercial** | ~100M | yes | raw counts, 19,264 symbols | >50M human cells (README) [C] | licence; encoder re-implementation |
| 4 | **TranscriptFormer TF-Sapiens** | S3 `czi-transcriptformer/weights/tf_sapiens.tar.gz` 1,820 MB [fb] | state dict in tar.gz | MIT | 368M + 61M frozen | README: batch 1-4 on 16 GB [C] | raw counts, Ensembl | 57M human cells, CELLxGENE [C] | custom flex-attention; slow |
| 5 | **SCimilarity v1.1** | Zenodo 10685499, 30.3 GB tarball [fb] | torch pickle | **CC-BY-SA-4.0** | ~30M (MLP) | CPU is enough | symbols, log-normalised | see fm_baselines 4.5 | 30 GB transfer for a 0.1 GB encoder |
| 6 | **C2S-Scale Gemma-2 2B** | HF `vandijklab/C2S-Scale-Gemma-2-2B` 5.23 GB [fb], not gated [API] | safetensors | CC-BY-4.0 (card); Gemma base terms not verified | 2B | yes in bf16 | top-ranked symbols as text | >57M human + mouse cells, 800+ datasets from CELLxGENE and HCA [C] | embedding recipe is a prompt convention; throughput |
| 7 | STATE SE-600M | HF `arcinstitute/SE-600M` `model.safetensors` 2,860 MB + `protein_embeddings.pt` 411 MB [fb] | safetensors (+ one `.pt`) | **Arc State Model Non-Commercial License**, accepted by downloading | ~715M (from size) | batch 4-8 (est.) | counts, symbols | not stated on the card; paper not opened | licence; re-implementation |
| 8 | Tahoe-x1 70M / 1.3B | HF `tahoebio/Tahoe-x1` 284 MB / 5,416 MB [fb] | safetensors | Apache-2.0 | 70M / 1.3B | yes | counts, Ensembl | 266M profiles: CELLxGENE, scBaseCamp, Tahoe-100M [C] | llm-foundry attention keys to re-map |
| 9 | TEDDY-G 400M (also 160M, 70M) | HF `Merck/TEDDY`, `teddy/models/teddy_g/400M/model.safetensors` 1,577 MB (616 / 285 MB) [API] | safetensors | Apache-2.0 (card tag; `pyproject.toml` says MIT) | 400M / 160M / 70M | yes | counts, Ensembl, Geneformer-style ranks, 2,048 tokens | 116M cells, CELLxGENE downloaded 2024-06-11, human + mouse, **with disease / tissue / cell-type / sex labels as supervision** [P] | label leakage for CELLxGENE cohorts; low name recognition |
| 10 | scConcept `corpus40M-model30M` | HF `theislab/scConcept` 358.3 MB (+0.65 MB gene map) [API] | Lightning `.ckpt` pickle | MIT | 30M | yes | raw counts, Ensembl, top 1,000 non-zero genes | 40M cells, CELLxGENE 2023 [C] | pickle checkpoint; package pins `torch==2.9` |
| 11 | Stack-Large | HF `arcinstitute/Stack-Large` `bc_large.ckpt` 2,610 MB + gene list `.pkl` [API] | Lightning `.ckpt` pickle + pickle gene list | **Arc Stack Model Non-Commercial License**, accepted by downloading | 217M | not stated; tested on H100 80 GB [C] | counts, symbols, chunks of cells from one sample | scBaseCount, ~150M human cells [C] | licence; two pickles; embedding of a cell depends on the other cells in the chunk |
| 12 | scPRINT-2 `small-v2` | HF `jkobject/scPRINT` `small-v2.ckpt` 889.7 MB [API] | Lightning `.ckpt` pickle | Apache-2.0 tag (code GPL-3.0) | not verified | yes (est.) | raw counts, Ensembl or symbols, organism id | >350M cells, 22,000 datasets, 16 species [C] | 115 KB model file; pickle |
| 13 | CellPLM 85M | Dropbox folder [fb]; size not verified | `.ckpt` pickle | BSD-2 (code); weights licence not found | ~85M | yes | counts, Ensembl | see fm_baselines 5.5 | batch-dependent embeddings; Dropbox |
| 14 | BMFM-RNA (IBM) | HF `ibm-research/biomed.rna.bert.110m.wced.multitask.v1` `last.ckpt` 3,746 MB; `...llama.47m.wced.multitask.v1` 566 MB [API] | Lightning `.ckpt` pickle | Apache-2.0 | 110M / 47M | yes (est.) | raw counts, symbols [C] | CELLxGENE (+PanglaoDB tag); cell-type / tissue labels, adversarial donor-ID loss [C] | needs the `biomed-multi-omic` package or a rebuild; pickle |
| 15 | Nicheformer | HF `theislab/Nicheformer` 195.9 MB [fb] | safetensors | MIT | ~49M | yes | counts, Ensembl, 3 context tokens | see fm_baselines 5.3 | spatial focus |
| 16 | AIDO.Cell / GB.Cell-100M | HF `genbio-ai/GB.Cell-100M` 399.5 MB [fb] | safetensors | **GenBio AI Community License, non-commercial** | 100M | slow: 19,266 tokens per cell | counts, symbols | see fm_baselines 5.4 | licence; a few cells/s |
| 17 | scGPT continual-pretrained | see fm_baselines 4.2 | `.pt` pickle | MIT | ~51M | yes | as scGPT | as scGPT | none: one more checkpoint for the existing script |
| 18 | MaxToki-217M | HF `theodoris-lab/MaxToki` `MaxToki-217M-HF/model.safetensors` 867.8 MB (1B: 4,196 MB) [API] | safetensors | Apache-2.0 | 217M / 1B | yes | Geneformer-style tokens (median + token dictionaries) [C] | 175M human transcriptomes [C] | generative decoder; no documented cell-embedding recipe found |

## 2. Per-model notes

Only facts opened today, plus pointers. Engineering detail for ranks 3-8, 13, 15-17 is in `docs/fm_baselines.md`.

### 2.1 UCE 33-layer

- Paper: Rosen et al., Nature (2026), doi:10.1038/s41586-026-10689-z (DOI as printed in the repository README
  citation block [C]); preprint bioRxiv 10.1101/2023.11.28.568918. Code `github.com/snap-stanford/UCE`, MIT.
- Weights: `https://figshare.com/articles/dataset/Universal_Cell_Embedding_Model_Files/24320806`, file
  `33l_8ep_1024t_1280.torch`, 5,686.3 MB, direct `https://ndownloader.figshare.com/files/43423236` [fb]. No login.
  HF mirrors: `minwoosun/uce-650m` (`pytorch_model.bin` 5,686.2 MB, MIT tag, not gated) [API];
  `perturblab/uce-33-layer` (`model.pt` 5,686.2 MB, no licence tag) [API]. Byte identity not verified.
- Format: torch pickle state dict. The repo already loads the 4-layer file with `weights_only=True, mmap=True`.
- Size / speed: README: "For the 33 layer model, on a 80GB GPU, you should use 25" (batch size) [C]. On 16 GB with
  the repo's 0.6 memory cap: small batches in fp16; throughput not stated anywhere, estimated around 10 cells/s.
- Input: identical to `fm/uce_embed.py` (raw counts, symbols "*not ENSEMBLIDs*" [C]). The script needs the layer
  count changed from 4 to 33 and a smaller batch; all assets in `raw/uce/` are reused.
- Pretraining overlap: CELLxGENE-based corpus; release and cohort list not verified today.
- Donor-level evidence: it is the cell encoder of PULSAR (below). No stand-alone donor-level evaluation found.

### 2.2 PULSAR

- Paper: Pang, Rosen, Kedzierska, He, Rajagopal, Gustafson, Huynh, Leskovec. bioRxiv doi:10.1101/2025.11.24.685470.
  Code `github.com/snap-stanford/PULSAR`, MIT (LICENSE opened) [C].
- Weights [API]: `KuanP/PULSAR-pbmc` (`model.safetensors` 349.5 MB, 87,372,288 parameters), `KuanP/PULSAR-aligned`
  (same size; fine-tuned from `-pbmc` "using disease labels"), `KuanP/PULSAR-all-tissue` (358.7 MB, 89,667,841
  parameters; includes the self-supervised training head, five tensors reported unused at inference [C]). MIT, not
  gated, safetensors.
- Config (`PULSAR-pbmc/config.json`) [C]: `input_size` 1280, `hidden_size` 512, 8 encoder layers, 8 heads,
  intermediate 4096, `seq_length` 1024, 6-layer decoder (not needed for embeddings).
- Inference (`src/pulsar/utils.py::extract_donor_embeddings_from_h5ad`) [C]: per donor sample 1,024 cell embeddings
  (with replacement when the donor has fewer, which is always the case at our 500-cell cap), cast to bfloat16, donor
  embedding = encoder output at position 0 (CLS), 512-d. Sampling is random: seed it; `resample_num` allows averaging.
- Dependencies: `requires-python >=3.13`, `torch>=2.8.0`, `transformers>=4.57.0`, scanpy, duckdb, datasets [C].
  `model.py` is 29 KB; the encoder is a standard transformer and can be loaded from the safetensors file without the
  package (key names not read).
- Pretraining [C]: stage 1 on CZ CELLxGENE Census LTS 2023-07-25, 36.2M cells, 6,807 samples, 53 tissues; stage 2
  (pbmc) on 8.736M cells from 2,588 blood samples filtered from stage 1. The aligned model used disease labels of
  2,804 donors from 41 studies (32 from CELLxGENE); COMBAT is named among the cohorts in the text read [P]. The full
  list was not read (page truncated). **Use `-all-tissue` and `-pbmc` only; never `-aligned`.**
- Donor-level evidence [P]: kNN disease classification over 2,804 donors: aligned 0.954, zero-shot 0.921 (pseudobulk
  0.893, scPoli 0.729, composition 0.720 per `missing_baselines.md`); external validation 0.862 on 254 donors;
  rheumatoid-arthritis conversion and influenza-vaccine response forecasting. All run by the authors.

### 2.3 scFoundation

- Paper: Hao et al., Nature Methods (2024), `nature.com/articles/s41592-024-02305-7` (link in README [C]).
- Weights, format, input, re-implementation: fm_baselines 4.6. Official host is a SharePoint folder; whether it
  opens without a Microsoft login was **not verified**. HF mirror `genbio-ai/scFoundation` is not gated [API].
- Licence: README [C]: code Apache-2.0, "any use or exploitation of any Model Weights is subject to the Model
  License" (non-commercial research [fb]). No click-through.
- Pickle: `models.ckpt` holds config dicts next to state dicts; `weights_only=True` should load plain dicts but
  this was not tested.
- Pretraining: "over 50 million human single-cell transcriptomics data" [C]; sources (GEO and others) are listed in
  the paper's supplement, not opened. GEO-wide collection makes overlap with GEO cohorts likely.
- Patient-level evidence: baseline in the cancer-outcome benchmark (bioRxiv 10.1101/2025.10.31.685892), MIL2Het and
  the CAR-T preprint (`missing_baselines.md`); also Liu et al., "Leveraging single-cell foundation models for accurate
  survival outcome prediction", Bioinformatics Advances 2026, doi:10.1093/bioadv/vbag076 (Crossref record; described
  in a search listing as scFoundation embeddings of TCGA bulk samples; not opened).

### 2.4 TranscriptFormer (TF-Sapiens)

- Paper: Science (2026) doi:10.1126/science.aec8514 [missing_baselines X]; preprint bioRxiv 10.1101/2025.04.25.650731
  [C]. Code `github.com/czi-ai/transcriptformer`, MIT [fb].
- New today [C]: TF-Sapiens "Trained on 57 million human-only cells", 368M trainable + 61M frozen parameters,
  vocabulary 23,829; "Can also use a GPU with a lower amount of VRAM (16GB) by setting the inference batch size to
  1-4"; package needs Python >= 3.11. The repo ships a CELLxGENE bulk-download tool, i.e. the corpus is CELLxGENE.
- Everything else: fm_baselines 4.7. Speed per cell not stated.
- Donor-level evidence: none verified (the 868-task disease benchmark in `missing_baselines.md` remains unverified).

### 2.5 SCimilarity

- Unchanged from fm_baselines 4.5 and missing_baselines section 5 (Nature 638:1085-1094, doi:10.1038/s41586-024-08411-y).
  Not a transformer; listed because two patient-level studies use it as a baseline and it is not yet integrated.
- CC-BY-SA-4.0 is share-alike, not non-commercial.

### 2.6 Cell2Sentence-Scale (C2S-Scale Gemma-2 2B)

- Paper: bioRxiv doi:10.1101/2025.04.14.648850 [C]. Code `github.com/vandijklab/cell2sentence`.
- Weights: `vandijklab/C2S-Scale-Gemma-2-2B`, `gated: False`, card licence `cc-by-4.0` [API][C]. Whether Google's
  Gemma terms also bind a derivative is **not verified**. Patent notice: fm_baselines 5.1.
- Pretraining [C]: "over 800 datasets from CellxGene and the Human Cell Atlas, totaling over 57 million human and
  mouse cells".
- Input / embedding / dependencies: fm_baselines 5.1. No per-cell speed stated.
- Donor-level evidence: none found. TEDDY's paper includes C2S 410M in a zero-shot embedding comparison only [P].

### 2.7 STATE SE-600M

- Paper: bioRxiv doi:10.1101/2025.06.26.661135 (link in the repository README [C]; Crossref title search did not
  return it, so the title is not quoted here). Code `github.com/ArcInstitute/state`, CC BY-NC-SA 4.0 [C].
- Weights and architecture: fm_baselines 4.8. Card today [C]: only usage instructions and the licence pointer; the
  pretraining corpus is not stated on the card (Arc's Stack card names scBaseCount for Stack; for SE-600M not verified).
- Licence: "Arc Research Institute State Model Non-Commercial License" + acceptable-use policy. See finding 6.
- A smaller `arcinstitute/SE-100M` exists: `model.safetensors` 869.2 MB, 217,284,776 parameters, same licence [API].
- Donor-level evidence: none found.

### 2.8 Tahoe-x1

- Paper: bioRxiv doi:10.1101/2025.10.23.683759 [C]. Apache-2.0 for "Model weights and code" [C].
- Pretraining [C]: "266M single-cell profiles from CellxGene, scBaseCamp, and Tahoe-100M".
- Everything else: fm_baselines 5.2. Dependencies to avoid: llm-foundry, mosaicml-streaming, flash-attn.
- Donor-level evidence: none found.

### 2.9 TEDDY (Merck)

- Paper: Chevalier, Ghosh, Awasthi, et al., arXiv:2503.03485 (ICML 2025 GenBio workshop per two curated lists).
- Weights [API]: `Merck/TEDDY`, not gated, tag `apache-2.0`; three TEDDY-G checkpoints as safetensors: 400M
  (1,577.0 MB), 160M (616.1 MB), 70M (284.9 MB). The repository doubles as the code base (`teddy/`), whose
  `pyproject.toml` says `license = "MIT"` and pins Python 3.11.10 with about a hundred exact versions (anndata 0.10.7,
  datasets 2.19.1, ...). Do not install; rebuild.
- Config, 400M [C]: `TeddyGModel`, 24 layers, `d_model` 1024, 16 heads, `d_hid` 4096, post-norm, GELU,
  `max_position_embeddings` 2048, `ntoken` 43,840. Vocabulary is Ensembl gene ids (`vocab.txt`).
- Input [C][P]: normalise each cell to 10,000 counts, divide each gene by its non-zero median
  (`teddy_gene_medians.json`, 4.9 MB, in the repo), rank genes, keep the top 2,048 (`truncation_method: max`,
  `include_zero_genes: False`, `add_cls: False`, no log). The pretraining tokeniser prepends `<disease>`,
  `<tissue_type>`, `<cell_type>`, `<sex>` tokens; whether they are needed at inference is not stated in the paper [P]
  (`add_disease_annotation: False` in the documented tokeniser settings). Read `teddy/models/teddy_g/model.py` and
  `tutorials/model_tutorial.ipynb` before coding.
- Embedding [P]: zero-shot probes used the mean of output gene embeddings.
- Pretraining [P]: CELLxGENE downloaded 2024-06-11; 116M cells after QC; human and mouse; ontology labels (disease,
  tissue, cell type, sex) used as supervision. **Disease labels of CELLxGENE cohorts were training targets.**
- Donor-related evidence [P]: "held-out donors" = cell-level 14-way classification (13 diseases + normal) on donors
  unseen in training, fine-tuned accuracy 0.72 against Nicheformer 0.64, scGPT 0.64, Geneformer 12L 0.55;
  "held-out diseases" = healthy vs diseased cell. Labels are donor-level but predictions are scored per cell; no
  patient-level aggregation reported.
- 16 GB: 400M parameters at 2,048 tokens fits in fp16; speed not stated.

### 2.10 scConcept (Theis lab)

- Paper: Bahrami, Tejada-Lapuerta, Becker, Hashemi G, Theis. bioRxiv doi:10.1101/2025.10.14.682419 [C].
  Code `github.com/theislab/scConcept`; HF card licence MIT [API].
- Weights [API]: `theislab/scConcept`, not gated. `corpus40M-model30M/model.ckpt` 358.3 MB (recommended default
  [C]); `corpus230M[human]-model170M/model.ckpt` 4,136 MB; `corpus360M[multi-species]-model170M/model.ckpt` 6,665 MB
  (context 20,000 tokens, "with sufficient memory"). Lightning checkpoints (pickle). The 170M folders also hold
  per-species pretrained-vocabulary CSVs of 170-230 MB.
- Config, 40M model [C]: 8 layers, `dim_model` 512, 8 heads, `dim_hid` 1024, pre-norm, `input_encoding:
  rank_encoding`, `normalization: raw`, `gene_sampling_strategy: top-nonzero`, `max_tokens` 1000, `flash_attention:
  true` (README: flash-attn is optional for inference).
- Input [C]: raw counts, Ensembl gene ids (a symbol mapper ships with the package). Output `cls_cell_emb`.
- Dependencies [C]: `requires-python >=3.12,<3.15`, **`torch==2.9`** pinned, lightning, scanpy, anndata,
  `lamin-dataloader`. Installs on 3.13 only in its own environment.
- Pretraining [C]: 40M cells "CellxGene 2023"; the large model "CellxGene 2026 + scBaseCount 2025".
- Donor-level evidence: none found.

### 2.11 Stack (Arc Institute)

- Paper: Dong, Adduri, Gautam, et al., bioRxiv doi:10.64898/2026.01.09.698608 [C]. Code
  `github.com/ArcInstitute/stack`: README says CC BY-NC-SA 4.0, `setup.cfg` says `license = Apache-2.0` (conflict).
- Weights [API]: `arcinstitute/Stack-Large` (`bc_large.ckpt` 2,610 MB, `basecount_1000per_15000max.pkl` 0.9 MB) and
  `arcinstitute/Stack-Large-Aligned` (2,614 MB). Not gated. No safetensors. Model licence: "Arc Research Institute
  Stack Model Non-Commercial License", accepted by downloading [C].
- Size [C]: 217M parameters; "tested on NVIDIA H100 80GB", Python 3.10.18, PyTorch 2.5.1; `python_requires >=3.9`,
  depends on scvi-tools, pytorch-lightning, geomloss, anndata. Memory on 16 GB not stated.
- Input [C]: AnnData with gene symbols (`--gene-name-col`), a fixed gene list (15,000 genes per the file name), cells
  ordered so that a chunk comes from one donor; the tutorial feeds raw CELLxGENE counts. Attention alternates between
  genes and cells, so a cell's embedding depends on its chunk. For this benchmark: one sample per chunk.
- Pretraining [C]: "Full human scBaseCount (~150M cells)". Aligned variant: "CellxGene 45M + Parse 10M PBMC" with
  donor and cell-type columns. Use the non-aligned checkpoint.
- Donor-level evidence: none verified (a claim of disease-classification gains is listed as [S] in
  `missing_baselines.md`).

### 2.12 scPRINT-2

- Paper: bioRxiv doi:10.64898/2025.12.11.693702; scPRINT-1: Nat Commun 2025 doi:10.1038/s41467-025-58699-1 (both
  from a curated list; pages not opened). Code `github.com/cantinilab/scPRINT-2`, GPL-3.0 (LICENSE opened) [C].
- Weights [API]: `jkobject/scPRINT`, not gated, Apache-2.0 tag, 79 files, 28.9 GB in total; use `small-v2.ckpt`
  (889.7 MB) only. `jkobject/scPRINT-2` returns HTTP 401 (private or absent).
- New today [C]: "pretrained on more than 350 million cells from more than 22,000 datasets and 16 species";
  "Direct inference with a checkpoint and an already aligned gene vocabulary can run without creating an instance"
  (LaminDB); `--preprocessed=true` skips registry preprocessing when the matrix holds all checkpoint genes in
  checkpoint order; needs `organism_ontology_term_id` in `obs`. Python 3.10-3.15.
- Remaining risk: Lightning pickle; large model code; parameter count of `small-v2` not verified.

### 2.13 BMFM-RNA (IBM)

- Paper: Dandala et al., arXiv:2506.14861 [C]. Code `github.com/BiomedSciAI/biomed-multi-omic`, Apache-2.0 [C].
- Weights [API]: four BERT 110M checkpoints (`ibm-research/biomed.rna.bert.110m.*.v1`; the WCED + multitask one is
  `last.ckpt`, 3,745.7 MB, i.e. a full Lightning checkpoint) and two "LLaMA" checkpoints (47M: 565.9 MB; 32M). Not
  gated, Apache-2.0.
- Input [C]: "h5ad file with raw counts and gene symbols"; run through `bmfm-targets-run -cn predict`.
- Pretraining [C]: CELLxGENE (dataset tags also list PanglaoDB); multitask stage uses cell type and tissue labels
  and "an adversarial loss to unlearn donor ID".
- Not read: sequence length, embedding definition, speed. Donor-level evidence: none found.

### 2.14 Others kept as optional

- **CellPLM, Nicheformer, AIDO.Cell, scGPT-CP**: nothing new; see fm_baselines. CellPLM remains the one with three
  patient-level papers using it as a baseline (`missing_baselines.md` section 5).
- **MaxToki** (Theodoris lab + NVIDIA; bioRxiv doi:10.64898/2026.03.30.715396): Apache-2.0 safetensors, pretrained on
  175M human transcriptomes [C]. A temporal generative model; the README lines read describe training and
  trajectory generation, not cell embedding. Low priority while four Geneformer variants are already in.
- **scCello** (NeurIPS 2024; arXiv:2408.12373): `katarinayuan/scCello-zeroshot`, `pytorch_model.bin` 44.0 MB (pickle),
  no licence tag on HF, MIT badge in the README without a LICENSE file; "over 22 million cells from the CellxGene
  database" [C][API]. Geneformer-style input. Cheap, little recognition.
- **CancerFoundation** (Boeva lab; bioRxiv doi:10.1101/2024.11.01.621087): MIT; weights on ETH polybox
  (`polybox.ethz.ch/index.php/s/pZR9VH7uEHwO5CL`, size and format not verified); trained on about one million
  malignant cells only [C]. The only candidate whose corpus is not a general atlas; of interest for tumour cohorts.
- **ScDiVa** (arXiv:2602.03477; ICML 2026 per a curated list): `warming666/ScDiVa`, Apache-2.0, ~94.5M parameters,
  59M cells [C][API]. The repo is 19 GB because of fine-tuned `.pt` files; the pretrained file name was not identified.

## 3. Excluded

| Model | Reason | Source |
|---|---|---|
| PULSAR-aligned, Stack-Large-Aligned | Aligned with disease / donor labels of public cohorts that overlap ours | [C] |
| PaSCient (Cell Systems 2026, doi:10.1016/j.cels.2026.101570) | "Model weights are available upon request" (e-mail) | `github.com/Genentech/pascient` README [C] |
| scSet | Repository README (538 bytes) mentions no weights | `github.com/clinicalml/scset` [C] |
| mcBERT | No weights in the README; training instructions only | `github.com/COMSYS/mcBERT` [C] |
| gANCHOR (bioRxiv doi:10.64898/2026.07.11.737994) | CAR-T foundation model, patient response F1 0.87 on 161 patients from five studies; no code or weights link on the page read | [P] |
| "Structured and interpretable patient embeddings from single-cell foundation models" (ICLR 2026 workshop, OpenReview R69blzZXnr) | Not opened; no weights known | curated list only |
| scLong (Nat Commun 2026, doi:10.1038/s41467-026-69102-y) | Weights only in a personal SharePoint folder (login requirement not verified); no LICENSE file; needs a Gene Ontology graph pickle and PyTorch Geometric 2.3; ~1B parameters over ~27k genes per cell | `github.com/BaiDing1234/scLong` [C] |
| scBERT (doi:10.1038/s42256-022-00534-z) | Checkpoint behind a WeChat Work drive link; GPL-3.0; torch 1.8.1 / Python 3.6; built for cell-type annotation | README [C] |
| CellFM, GeneCompass, scMulan | Unchanged: MindSpore + CC-BY-NC-ND; no licence; one cell per generation call | fm_baselines 5.7-5.9 |
| LucaCell | 3.15B parameters, 12.6 GB safetensors, no licence on HF or GitHub | `LucaGroup/LucaCell-v1.0-step6.4M` [API] |
| Lingshu-Cell (arXiv:2603.25240) | CC BY-NC-ND 4.0 code; released files are task-specific generative `.pth` checkpoints | [C][API] |
| Tabula (NeurIPS 2025) | "Non-Commercial License"; torch 1.13.1 + cu117; no weights link in the README lines read | `github.com/aristoteleo/tabula` [C] |
| GREmLN (CZI; bioRxiv doi:10.1101/2025.07.03.663009) | Needs a gene-regulatory graph per dataset; no LICENSE file; no official weights link in the README (an HF upload by an individual exists) | [C][API] |
| CellVQ (Nat Commun 2026) | Weights on ModelScope (`modelscope.cn/models/wj1006/CellVQ`), access not verified; Python 3.9.17 required; no LICENSE file | [C] |
| RegFormer (Nat Commun 2026) | MIT; no download link in the README lines read; little recognition yet | [C] |
| sCellTransformer (InstaDeep) | Input is a bag of 50 cells x ~20k genes (~1M tokens); no licence on the HF repo | [C][API] |
| GeneMamba | Requires `mamba-ssm >= 2.2.0` (custom CUDA extension) | HF card [C] |
| CellMSA, scKITE, CellPatch, Cell-JEPA, CellNet, scRep, scVision, TxFM, scOntoFM, LeCellModel, scDMC, scMomer, scRM | 2026 papers seen in two curated lists; weights either absent, in Git LFS / personal HF uploads without licence, or not checked. None is yet used as a baseline in a patient-level study found. Revisit on reviewer request | lists [C]; individual repos mostly not opened |
| EVA (immunology, bioRxiv 10.1101/2025.05.02.651839) | Reported gated in a search result; not verified | [S] |
| Novae, Nicheformer-spatial variants, InterScale | Spatial transcriptomics models | [API] |
| Tahoe-100M scVI, STATE "ST-*" transition models, Tahoe "Rhaister" | Perturbation / cell-line models, not cell encoders for patient tissue | [API] |
| C2S-Scale Gemma-2 27B, Tahoe-x1 3B, UCE-size models above 16 GB | 54.5 GB / 10.9 GB weights; impractical on one 16 GB GPU at 888k cells | [fb] |
| TissueFormer, scTab | Unchanged from `missing_baselines.md` | - |

## 4. Decisions for the owner

1. **Licences.** scFoundation, STATE SE-600M, Stack and AIDO.Cell are non-commercial; the Arc licences are accepted by
   the act of downloading and exclude commercially sponsored research. Run them or not?
2. **Downloads** (need approval, sizes above): UCE-33l 5.69 GB; PULSAR 0.35 + 0.36 GB; scFoundation 1.43 GB;
   TF-Sapiens 1.82 GB; SCimilarity 30.3 GB (or the 0.12 GB third-party "expanded" encoder, a different model);
   C2S-Scale 5.23 GB; SE-600M 3.27 GB; Tahoe-x1 0.28 / 5.42 GB; TEDDY 1.58 GB; scConcept 0.36 GB.
3. **GPU budget for UCE-33l** (estimated one day or more for the current 24 cohorts). It is the precondition for
   PULSAR. A cheaper first step: run both on the blood cohorts only.
4. **PULSAR scope.** `-pbmc` on blood cohorts and `-all-tissue` everywhere, or `-all-tissue` only?
5. **Fairness reporting.** Flag per model whether its corpus is CELLxGENE / scBaseCount, and treat models trained
   with disease labels (TEDDY; the aligned checkpoints are already excluded) as a separate, marked category or drop
   them. A per-cohort check against a Census release would need the Census dataset table (a metadata download).
6. **Pickle checkpoints.** UCE, scFoundation, scConcept, Stack, scPRINT-2, BMFM-RNA and CellPLM ship no safetensors.
   Lightning `.ckpt` files carry hyper-parameter objects and may not load with `weights_only=True`; if they do not,
   the model is dropped unless the owner allows an allow-listed unpickler (as done for scVI).

## 5. Not verified

- Whether the scFoundation and scLong SharePoint folders and the scBERT WeChat drive open without a login.
- UCE and STATE pretraining corpora (papers not opened today); which Census release contains which benchmark cohort.
- Whether Gemma terms apply to C2S-Scale weights; whether C2S / Gemma-2 loads under transformers 5.x.
- TEDDY: annotation tokens at inference, exact pooling in the released code, the licence mismatch (Apache-2.0 tag
  against MIT in `pyproject.toml`).
- Speed per cell for every model; none of the cards states one. UCE gives only batch sizes for an 80 GB GPU;
  TranscriptFormer only "batch size 1-4" for 16 GB.
- Checkpoint sizes of CellPLM (Dropbox), scMulan, GeneCompass, CancerFoundation, CellVQ; parameter count of scPRINT-2
  `small-v2`; contents of the `.ckpt` files (state dict only, or optimizer state as well).
- Journal DOIs taken from curated lists rather than publisher pages: scLong, CellVQ, RegFormer, scPRINT, Geneformer V2
  (Nat Comput Sci 2026, `nature.com/articles/s43588-026-00972-4`).
- The STATE preprint DOI was read from the repository README; Crossref title search did not return the record.
- Paper statements marked [P] were read through an automatic page summariser.

## 6. Sources opened today

- HF API (`/api/models/<id>?blobs=true`): KuanP/PULSAR-pbmc, -aligned, -all-tissue; minwoosun/uce-650m, uce-100m;
  perturblab/uce-33-layer; theislab/scConcept; arcinstitute/Stack-Large, Stack-Large-Aligned, SE-100M; Merck/TEDDY;
  jkobject/scPRINT; ibm-research/biomed.rna.*; theodoris-lab/MaxToki; katarinayuan/scCello-zeroshot;
  warming666/ScDiVa; LucaGroup/LucaCell-v1.0-step6.4M; mineself2016/GeneMamba; InstaDeepAI/sCellTransformer;
  bibona/lingshu-cell; author listings for arcinstitute, tahoebio, vandijklab, theislab, genbio-ai, Merck.
- Model cards / READMEs: the HF cards of the above; github.com/snap-stanford/PULSAR (README, LICENSE, pyproject,
  `src/pulsar/utils.py`), snap-stanford/UCE, ArcInstitute/stack (README, setup.cfg, `notebooks/tutorial-embed.ipynb`),
  ArcInstitute/state, theislab/scConcept (README, pyproject, `corpus40M-model30M/config.yaml`),
  czi-ai/transcriptformer, biomap-research/scFoundation, cantinilab/scPRINT-2, BiomedSciAI/biomed-multi-omic,
  BaiDing1234/scLong, TencentAILabHealthcare/scBERT, Genentech/pascient, clinicalml/scset, COMSYS/mcBERT,
  A4Bio/CellVQ, BGIResearch/RegFormer, aristoteleo/tabula, czi-ai/GREmLN, BoevaLab/CancerFoundation,
  alibaba-damo-academy/Lingshu-Cell, NVIDIA-Digital-Bio/MaxToki, DeepGraphLearning/scCello, wangmingxuan666/ScDiVa,
  LucaOne/LucaCell, PharMolix/CellMSA, HanwenZhu98/CellPatch.
- Papers: bioRxiv 10.1101/2025.11.24.685470v1 full text (first 100,000 characters); arXiv 2503.03485 (abstract and
  HTML); bioRxiv 10.64898/2026.07.11.737994v1 (abstract page).
- Curated lists used to find 2025-2026 models: github.com/OmicsML/awesome-foundation-model-single-cell-papers,
  github.com/MohammadUsman0/single-cell-foundation-models (raw READMEs).
- Crossref API: Nicheformer (Nat Methods 2025, doi:10.1038/s41592-025-02814-z), AIDO.Cell preprint
  (doi:10.1101/2024.11.28.625303), scMulan (doi:10.1007/978-1-0716-3989-4_57), CellPLM preprint
  (doi:10.1101/2023.10.03.560734), gANCHOR, Liu et al. 2026 (doi:10.1093/bioadv/vbag076).
