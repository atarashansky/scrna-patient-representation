# Zero-shot cell-embedding baselines from single-cell foundation models

Research notes, 2026-12-24. Read-only survey: official GitHub repos, Hugging Face (HF) file listings, figshare/Zenodo/S3 listings and model cards. No weights were downloaded and nothing was run.

Conventions used below:

- **Sizes** are the byte sizes reported by the hosting API on 2026-12-24 (HF `?blobs=true`, figshare API, Zenodo API, S3 `Content-Length`).
- **Parameter counts** marked "(from file size)" are bytes / 4 for fp32 files, not a published figure.
- **GPU memory and throughput are estimates** unless a source is quoted. Nothing was benchmarked on the RTX 5070 Ti.
- **"Not confirmed"** means I could not check it from a primary source in this session.
- Target environment assumed throughout: Python 3.13, torch 2.11 + CUDA, transformers 5.x, no anndata/scanpy, one 16 GB GPU, inputs are a scipy CSR matrix of raw counts with gene symbols.

## 1. Summary table

| Model | Weights (smallest useful set) | Format | Access | Weights licence | Gene ids | Plain-torch re-implementation |
|---|---|---|---|---|---|---|
| Geneformer V2-316M | 1.27 GB | safetensors | open | Apache-2.0 | Ensembl (symbol map shipped) | None needed: existing script |
| Geneformer V2-104M_CLcancer | 0.42 GB | safetensors | open | Apache-2.0 | Ensembl | None needed: existing script |
| scGPT whole-human / CP | 0.21 GB each | `.pt` pickle (safetensors mirror exists) | open | MIT | symbol | Easy |
| UCE 4-layer / 33-layer | 3.40 / 5.69 GB + 0.41 GB assets | torch pickle | open | MIT | symbol | Easy |
| Census scVI | 0.36 GB (2024-02-12) | torch pickle | open | CC-BY-4.0 | Ensembl | Easy (two-layer MLP) |
| SCimilarity v1.1 | 30.3 GB tarball (encoder is ~0.1 GB inside it) | torch pickle | open | CC-BY-SA-4.0 | symbol | Trivial (MLP) |
| scFoundation | 1.43 GB | torch pickle | open | **non-commercial** | symbol | Medium |
| TranscriptFormer TF-Sapiens | 1.82 GB tar.gz | torch state dict | open | MIT | Ensembl | Medium-hard |
| STATE SE-600M | 2.86 GB + 0.41 GB | safetensors (+ `.pt` embeddings) | open | **non-commercial** | symbol | Medium |
| Tahoe-x1 70M / 1.3B / 3B | 0.28 / 5.42 / 10.87 GB | safetensors | open | Apache-2.0 | Ensembl | Medium |
| C2S-Scale Gemma-2 2B | 5.23 GB | safetensors | open | CC-BY-4.0 | symbol (as text) | None needed: `transformers` |
| Nicheformer | 0.20 GB | safetensors | open | MIT | Ensembl | Easy |
| AIDO.Cell (now "GB.Cell") 100M | 0.40 GB | safetensors | open | **non-commercial** | symbol | Medium, slow at inference |
| CellPLM | Dropbox, size not confirmed | `.ckpt` pickle | open | BSD-2 (code) | Ensembl | Medium; batch-dependent output |
| scPRINT / scPRINT-2 | 0.30 – 1.24 GB | Lightning `.ckpt` pickle | open | Apache-2.0 tag (code GPL-3.0) | Ensembl or symbol | Hard |
| scMulan | Tsinghua cloud, size not confirmed | `.pt` pickle | open | MIT (code) | symbol | Medium; one cell at a time |
| CellFM 80M / 800M | 1.03 / 9.66 GB | MindSpore `.ckpt` | open | **CC-BY-NC-ND-4.0** | symbol | Hard (MindSpore, RetNet) |
| GeneCompass | scidb.cn, size not confirmed | `.bin` pickle | open | **no licence stated** | Ensembl, pickled dictionaries | Hard |

## 2. Ranked recommendation

Ranking weighs credibility with a pharma / computational-biology audience against engineering cost.

| Rank | Model | Why | Cost | Download |
|---|---|---|---|---|
| 1 | Geneformer V2-316M and V2-104M_CLcancer | Completes the Geneformer family. CLcancer is the obvious pick for oncology cohorts. | Zero: add two entries to `fm/geneformer_embed.py` | 1.27 + 0.42 GB |
| 2 | scGPT whole-human and continual-pretrained (CP) | The most cited scFM. A benchmark without it will be questioned. The authors recommend CP for zero-shot embeddings. | Low | 0.21 + 0.21 GB |
| 3 | UCE 4-layer, then 33-layer | Published in Nature (2026). Used as the cell encoder of the donor-level model PULSAR. Symbols in, no HVG selection. | Low | 3.40 GB (+5.69 GB for 33-layer) + 0.41 GB assets |
| 4 | Census scVI and SCimilarity | Non-transformer "large pretrained" controls. SCimilarity is from Genentech. Both encoders are small MLPs. | Very low code; SCimilarity has a large download | 0.36 GB + 30.3 GB |
| 5 | scFoundation | Dense 19,264-gene model, widely used in pharma benchmarks. Weights are non-commercial. | Medium | 1.43 GB |
| 6 | TranscriptFormer TF-Sapiens | CZI 2025 flagship, MIT licence. The only top pick with a custom attention mechanism. | Medium-hard | 1.82 GB |
| 7 | STATE SE-600M | Arc Institute 2025, high visibility. UCE-style, so most of the UCE code carries over. Non-commercial. | Medium | 2.86 + 0.41 GB |

**Total download.** Ranks 1–7 without UCE 33-layer and without the SCimilarity tarball: about 15.8 GB. With UCE 33-layer: about 21.5 GB. With the official SCimilarity tarball as well: about 51.8 GB.

**Cheap optional additions.**

- **C2S-Scale Gemma-2 2B** (5.23 GB). It loads with `AutoModelForCausalLM` and takes gene symbols as text, so the engineering cost is close to zero. It is the Yale/Google LLM-style model and adds a different model class to the table.
- **Tahoe-x1 70M** (0.28 GB) or **1.3B** (5.42 GB). Apache-2.0, perturbation-trained, scGPT-like.

**Skip, and why.**

- **GeneCompass**: no licence in the repo, weights on scidb.cn, prior-knowledge embeddings on Google Drive, token dictionaries as pickles, four prior-knowledge embedding inputs to reproduce.
- **CellFM**: official code is MindSpore, licence is CC-BY-NC-ND, the only PyTorch weights are a third-party conversion.
- **scMulan**: embeds one cell at a time through a generation call, checkpoint on a university cloud link, covers seven organs.
- **CellPLM**: cells attend to other cells in the batch, so a cell's embedding depends on which cells are embedded with it. That complicates a per-patient benchmark. Weights are on Dropbox only.
- **scPRINT / scPRINT-2**: the inference path depends on LaminDB/scDataLoader and a 115 KB model file; GPL-3.0 code. Revisit if a reviewer asks.
- **AIDO.Cell**: non-commercial, and every cell is a dense 19,266-token sequence, which is slow on 16 GB. scFoundation covers the same design family at lower cost.
- **Nicheformer**: easy, but its claim is spatial niches. Include only if a spatial audience is expected.

**Licence flag for a pharma audience.** scFoundation, STATE SE-600M, AIDO.Cell and CellFM weights are restricted to non-commercial use. The STATE licence defines research sponsored by a commercial entity as outside "non-commercial purpose"; read `MODEL_LICENSE.md` before running it in an industry-funded setting.

## 3. Published zero-shot evaluations at patient / sample level

I found no published benchmark that takes frozen embeddings from several of these models, pools them per patient, and scores outcome prediction with patient-held-out splits. The nearest work:

- **PULSAR** (Pang et al., bioRxiv 2025.11.24.685470): donor-level PBMC foundation model built on frozen UCE cell embeddings (1,280-d). Reports disease classification and forecasting of clinical events. This is the strongest support for UCE as a patient-level baseline.
- **CAR T product atlas preprint** (Research Square rs-10412263): applies scGPT, scFoundation, CellPLM and UCE zero-shot and fine-tuned to predict clinical response. Seen only as a search result; details not confirmed.
- **TissueFormer** (BMC Bioinformatics 2026): sample-level labels from groups of cells (COVID-19 severity). Reports beating scFMs applied to pseudobulk. Details not confirmed.
- **SCOPE** (ICLR 2026): patient embeddings from a continually pre-trained scFM on a breast cancer atlas, compared with pseudobulk. Details not confirmed.
- **PaSCient** (NeurIPS 2024 workshop, Genentech): patient-level representation model. Baselines not confirmed.
- **Cell-level zero-shot studies** (Kedzierska et al., Genome Biology 2025; two 2026 preprints): scGPT and Geneformer zero-shot embeddings are often matched or beaten by HVG, scVI and Harmony. These are cell-level, but they set the expectation that simple baselines will be competitive.

For every model not named above, I found no patient-level zero-shot evaluation.

## 4. Per-model details: recommended picks

### 4.1 Geneformer V2-316M and V2-104M_CLcancer

1. **Weights.** `https://huggingface.co/ctheodoris/Geneformer`, open, Apache-2.0.
   - `Geneformer-V2-316M/model.safetensors`, 1,265.5 MB (also at the repo root as the default model).
   - `Geneformer-V2-104M_CLcancer/model.safetensors`, 417.6 MB. The card describes it as continual learning on about 14 million cancer cells.
2. **Size.** 316M: 18 layers, hidden 1152, 18 heads, intermediate 4608. CLcancer: 12 layers, hidden 768, 12 heads. Both: `max_position_embeddings` 4096, vocabulary 20,275 for the 316M config. In fp16 the 316M model is about 0.6 GB of weights; 16 GB is enough. Expect roughly a third of the V2-104M throughput and a smaller token budget per batch (estimate).
3. **Input.** Identical to V2-104M: the `gc104M` token, median and name dictionaries already in `raw/geneformer/geneformer/`, `<cls>` + ranked genes + `<eos>`, 4,096 tokens.
4. **Embedding.** Same recipe as the existing script (mean of gene-token states, second-to-last layer). Official code: `geneformer/emb_extractor.py`.
5. **Dependencies.** None beyond the current script. Only the model directory name changes.
6. **Extra assets.** None.
7. **Patient-level evidence.** None found for zero-shot use.

### 4.2 scGPT (whole-human and continual-pretrained)

1. **Weights.**
   - Official: Google Drive folders linked from `https://github.com/bowang-lab/scGPT#pretrained-scgpt-model-zoo`. Whole-human: `drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y`. Continual pretrained ("scGPT_CP"): `drive.google.com/drive/folders/1_GROJTzXiAV8HB4imruOTk6PEGuNOcgB`. Each folder holds `best_model.pt`, `vocab.json`, `args.json`. Sizes on Drive not confirmed.
   - Mirrors on HF with identical file layout (third party, MIT tag): `perturblab/scgpt-human` (`best_model.pt` 205.4 MB, `vocab.json` 1.3 MB, `args.json`) and `perturblab/scgpt-continual-pretrained` (`best_model.pt` 207.9 MB). Byte-identity with the Drive files is not confirmed.
   - Safetensors mirror: `tdc/scGPT` (`model.safetensors` 203.2 MB, plus the original `.bin` at 207.9 MB, which matches the CP file size). Its `config.json` uses a TDC wrapper class, so key names may differ from the official ones; not confirmed.
   - Format of the official file: torch pickle state dict. Load with `torch.load(..., weights_only=True)`.
   - Licence: MIT (repo). Open access.
2. **Size.** About 51M parameters (from file size). `args.json`: 12 layers, `embsize` 512, 8 heads, `d_hid` 512, `n_bins` 51, `max_seq_len` 1200, `pad_value` -2, `ntoken` 60,697. Under 2 GB of GPU memory at batch 64 × 1,200 tokens in fp16 (estimate). Thousands of cells per second are plausible (estimate).
3. **Input.**
   - Gene symbols. `vocab.json` is a plain JSON `{symbol: id}` and includes `<pad>`, `<cls>`, `<eoc>`. Genes not in the vocabulary are dropped.
   - Per cell: keep non-zero genes only, prepend `<cls>` with expression value `pad_value` (-2).
   - Binning (`scgpt/preprocess.py::binning`, called from `scgpt/data_collator.py::DataCollator.__call__` with `n_bins=51`): `bins = np.quantile(nonzero_values, np.linspace(0, 1, 50))`, then `_digitize`, which draws a uniform random bin between `np.digitize(x, bins)` and `np.digitize(x, bins, right=True)` for tied values. Binning is per cell and rank-based, so library-size normalisation does not change it.
   - Length: if a cell has more than 1,199 non-zero genes, the collator samples 1,199 at random (`sampling=True`, `keep_first_n_tokens=1`); it does not take the top genes. Binning happens before sampling.
   - The zero-shot tutorial first applies `normalize_total(1e4)`, `log1p`, and selects 1,800 HVGs (`seurat_v3`) before calling `embed_data`. With HVGs chosen per dataset the embedding depends on the cohort; decide on one rule (all vocabulary genes, or a fixed HVG list) and state it.
   - Both the tie-breaking and the sampling are random. Seed them.
4. **Embedding.** `scgpt/tasks/cell_emb.py::get_batch_cell_embeddings`: run `model._encode(gene_ids, binned_values, src_key_padding_mask)`, take position 0 (`<cls>`) of the last layer, L2-normalise. 512-d.
5. **Dependencies.** `pyproject.toml` (v0.2.5) pins `scvi-tools<1.0`, `datasets<3`, `cell-gears<0.0.3`, `orbax<0.1.8`; the tutorial installs `torch<=2.2.2` and `numpy<2`. Do not install it on Python 3.13. torchtext is no longer imported (replaced by `scgpt/tokenizer/vocab_compat.py`), and flash-attn is optional.
   - Module structure to rebuild:
     - `encoder`: `GeneEncoder` = `embedding` (`nn.Embedding(60697, 512, padding_idx)`) + `enc_norm` (LayerNorm).
     - `value_encoder`: `ContinuousValueEncoder` = clamp to max 512 → `linear1` (1→512) → ReLU → `linear2` (512→512) → `norm` (LayerNorm).
     - Sum of the two, no batch norm for these checkpoints (`domain_spec_batchnorm=False`).
     - `transformer_encoder`: 12 × post-norm `nn.TransformerEncoderLayer(512, 8, 512, batch_first=True)`.
   - Key rename: checkpoints were trained with flash-attn. `scgpt/utils/util.py::load_pretrained` maps `self_attn.Wqkv.` → `self_attn.in_proj_` when loading into `nn.TransformerEncoder`. Decoder keys (`decoder`, `cls_decoder`, `mvc_decoder`) can be ignored.
6. **Extra assets.** None. Symbol-to-Ensembl table if ever needed: `https://github.com/bowang-lab/scGPT/files/13243634/gene_info.csv`.
7. **Patient-level evidence.** CAR T preprint (section 3), not confirmed. Cell-level zero-shot results are mixed.

### 4.3 UCE (4-layer and 33-layer)

1. **Weights.** figshare record 24320806, `https://figshare.com/articles/dataset/Universal_Cell_Embedding_Model_Files/24320806`. Open. Repo licence MIT; the figshare record reports no licence field.
   - `4layer_model.torch`, 3,403.5 MB: `https://ndownloader.figshare.com/files/42706576`
   - `33l_8ep_1024t_1280.torch`, 5,686.3 MB: `https://ndownloader.figshare.com/files/43423236`
   - HF mirrors: `minwoosun/uce-100m` and `minwoosun/uce-650m` (`pytorch_model.bin`, same byte sizes, MIT tag); `perturblab/uce-4-layer`, `perturblab/uce-33-layer` (include the asset files).
   - Format: torch pickle state dict. No safetensors found.
2. **Size.** Each checkpoint contains the frozen 145,469 × 5,120 token-embedding table (2.98 GB). Excluding it: about 106M (4-layer) and 677M (33-layer) parameters (from file size). `d_model` 1280, 20 heads, `d_hid` 5120, output 1280.
   - README guidance: on an 80 GB GPU, batch 25 for 33 layers and batch 100 for 4 layers.
   - On 16 GB: keep only the human rows of the embedding table on the GPU (about 20k × 5,120), use fp16. 4-layer fits at batch 16–32 (estimate). 33-layer fits at batch 2–4 and will be slow, on the order of ten cells per second (estimate).
3. **Input.**
   - Gene symbols, upper-cased, matched to the keys of the human protein-embedding dictionary. Raw counts.
   - Official preprocessing filters genes with `min_cells=10` and cells with `min_genes=25`.
   - Cell sentence (`eval_data.py::sample_cell_sentences`): weights = `log1p(counts)` normalised to sum 1; sample 1,024 genes **with replacement**; group by chromosome, chromosomes in random order, genes within a chromosome sorted by genomic start. Layout: `[CLS=3] [chrom token = chrom_id + 143574] genes… [chrom end = 2] …`, padded with 0 to 1,536.
   - Gene token id = index of the symbol in the species dictionary + species offset (from `species_offsets.pkl`).
   - Sampling is random. Seed it.
4. **Embedding.** `model.py::TransformerModel.forward`: `encoder` (Linear 5120→1280, GELU, LayerNorm) × √1280, sinusoidal positions, `nn.TransformerEncoder`, `decoder` MLP, take position 0 (CLS), L2-normalise. 1,280-d. Written to `obsm["X_uce"]` by `evaluate.py::run_eval`. Embeddings from the 4-layer and 33-layer models are not compatible with each other.
5. **Dependencies.** `requirements.txt` pins `torch==2.1.1`, `numpy==1.26.4`, `scanpy==1.10.2`, `accelerate==0.24.0`. Not installable as-is on 3.13, and not needed.
   - Module structure: `pe_embedding` (frozen `nn.Embedding(145469, 5120)`), `encoder` (`nn.Sequential(Linear, GELU, LayerNorm)`), `pos_encoder` (buffer `pe`), `transformer_encoder` (standard `nn.TransformerEncoder`, sequence-first, post-norm), `decoder` (three `full_block`s of Linear/LayerNorm/GELU/Dropout to 1024 → 1280 → 1280, then Linear), plus unused `binary_decoder` and `gene_embedding_layer`. All standard layers; `load_state_dict(strict=True)` works in the official code.
   - The checkpoint's own `pe_embedding` already holds the trained token table including chromosome tokens, so `all_tokens.torch` is not needed for human data.
6. **Extra assets.**
   - `species_chrom.csv`, 4.1 MB: `https://ndownloader.figshare.com/files/42706558` (gene → chromosome, start).
   - `species_offsets.pkl`, <0.1 MB: `https://ndownloader.figshare.com/files/42706555`. A pickle; read it with an allow-list unpickler or copy the human offset out once.
   - `protein_embeddings.tar.gz`, 2,735.4 MB: `https://ndownloader.figshare.com/files/42715213`. Only the human file is needed, and only for its key order. It is available alone as `protein_embeddings/Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt` (410.9 MB) in `perturblab/uce-4-layer`, and the same-sized `protein_embeddings.pt` in `arcinstitute/SE-600M`. Whether those copies have the same key order as the figshare file is not confirmed.
   - `all_tokens.torch`, 2,979.2 MB: `https://ndownloader.figshare.com/files/42706585`. Not required (see item 5).
7. **Patient-level evidence.** PULSAR uses frozen UCE embeddings for donor-level prediction. CAR T preprint, not confirmed.

### 4.4 CZ CELLxGENE Census scVI

1. **Weights.** Public S3 bucket, no credentials: `https://cellxgene-contrib-public.s3.amazonaws.com/models/scvi/<census>/homo_sapiens/model.pt`.
   - 2023-12-15: 358.5 MB. 2024-02-12: 355.3 MB (the version used in the official tutorial). 2024-07-01: 429.6 MB. 2025-01-30: 606.6 MB. 2025-11-08: 931.5 MB.
   - Model card (2024-02-12, `modelhub/README.md`): licence CC-BY-4.0, scvi-tools 1.0.4.
   - Format: scvi-tools `model.pt`, a torch pickle holding `model_state_dict`, `var_names` and `attr_dict`. It contains numpy arrays, so `weights_only=True` will need numpy reconstructors on the allow-list.
2. **Size.** 2024-02-12 card: `n_hidden` 128, `n_latent` 50, `n_layers` 2, `dropout_rate` 0.1, `dispersion` "gene", `gene_likelihood` "nb", `encode_covariates` false; 8,000 genes, 6,006 batches, 34.5M cells. These values come from the card and were not checked against the state dict. Later versions have no card; their hyperparameters are not confirmed. CPU is enough.
3. **Input.** Ensembl gene ids, the 8,000 genes stored in `var_names` inside `model.pt`, raw counts. Missing genes are zero-filled (`SCVI.prepare_query_anndata`).
4. **Embedding.** Official: `scvi.model.SCVI.load_query_data(adata, model.pt)`, set `is_trained = True`, `get_latent_representation()` (the posterior mean). Tutorial: `https://chanzuckerberg.github.io/cellxgene-census/notebooks/analysis_demo/comp_bio_scvi_model_use.html`. 50-d.
5. **Dependencies.** scvi-tools needs anndata. Re-implementation is realistic: with `encode_covariates=false` the encoder sees only `log1p(counts)`; it is `z_encoder.encoder` (two blocks of Linear → BatchNorm1d → ReLU, in eval mode) followed by `z_encoder.mean_encoder` (Linear → 50). Exact state-dict key names and batch-norm settings should be read from the file; not confirmed here.
6. **Extra assets.** None; the gene list is inside `model.pt`. A symbol → Ensembl map is needed (the Geneformer dictionary already in the repo will do).
7. **Patient-level evidence.** None found for this model. scVI is the standard strong baseline in the cell-level zero-shot studies.

### 4.5 SCimilarity (Genentech)

1. **Weights.** Zenodo record 10685499, `https://zenodo.org/records/10685499`, open, **CC-BY-SA-4.0**. One file: `model_v1.1.tar.gz`, 30,310.8 MB (`https://zenodo.org/api/records/10685499/files/model_v1.1.tar.gz/content`). The tarball bundles kNN indexes and cell metadata; the embedding needs only `encoder.ckpt`, `gene_order.tsv` and `layer_sizes.json`. The archive can be streamed and only those members written to disk, but all 30 GB must still be transferred.
   - A separately trained "expanded" model exists at `sail-mskcc/scimilarity_expanded_model` (HF, Apache-2.0 tag) with a standalone `encoder.ckpt` of 124.6 MB. It is not the Genentech v1.1 model.
   - Code licence: Apache-2.0.
2. **Size.** MLP encoder, about 30M parameters (from the 124.6 MB expanded-model file; v1.1 not confirmed). CPU is enough.
3. **Input.** Gene symbols in the order of `gene_order.tsv`, zero-filled where missing; the official `align_dataset` refuses fewer than 5,000 overlapping genes. Normalisation: `normalize_total(1e4)` then `log1p` (`utils.py::lognorm_counts`).
4. **Embedding.** `cell_embedding.py::CellEmbedding.get_embeddings` → `nn_models.py::Encoder.forward`, output L2-normalised. Latent size is read from `layer_sizes.json` (128 by default).
5. **Dependencies.** The package requires tiledb, tiledb-vector-search, hnswlib, pytorch-lightning, scanpy. Avoid it. The encoder is `network` = ModuleList of `Sequential(Dropout, Linear, BatchNorm1d, PReLU)` blocks (default hidden sizes 1024, 1024) and a final `Linear`. The checkpoint is `{"state_dict": ...}`.
6. **Extra assets.** `gene_order.tsv`, `layer_sizes.json` (inside the tarball).
7. **Patient-level evidence.** None found. The paper's use case is cell search across atlases.

### 4.6 scFoundation

1. **Weights.**
   - Official: SharePoint folder `https://hopebio2020.sharepoint.com/:f:/s/PublicSharedfiles/IgBlEJ72TBE5Q76AmgXbgjXiAR69fzcrgzqgUYdSThPLrqk` (from `model/models/download.txt`). File `models.ckpt`; size there not confirmed.
   - HF mirror: `genbio-ai/scFoundation`, `models.ckpt` 1,432.6 MB. `perturblab/scfoundation-cell`, `model.pt` 477.5 MB (cell-embedding sub-model only, with a `config.json`).
   - Format: torch pickle. `models.ckpt` is a dict with keys `cell`, `gene`, `rde`, each holding a config dict and `model_state_dict`.
   - Licence: code Apache-2.0; **weights under "The scFoundation License", non-commercial research only** (`MODEL_LICENSE`). The perturblab mirror is tagged Apache-2.0, which contradicts the official model licence.
2. **Size.** About 100M parameters (README). Encoder: 12 layers, dim 768, 12 heads. Only non-zero genes enter the encoder, so sequences are a few thousand tokens. Official code runs one cell at a time. 16 GB is enough in fp16; batch and sort by length to get speed (estimate: tens to low hundreds of cells per second).
3. **Input.**
   - Gene symbols, fixed list of 19,264 in `OS_scRNA_gene_index.19264.tsv` (repo root and `model/`, 228 KB, column `gene_name`). Missing genes are zero-filled.
   - Values: `log1p(counts / total * 1e4)`.
   - Two extra tokens appended: T (target depth) and S = `log10(total counts)`. The documented cell-embedding command uses `--tgthighres t4`, meaning T = 4.0. Total length 19,266; position ids are `arange(19266)`.
   - Only positions with value > 0 are kept (`load.py::gatherData`).
4. **Embedding.** `model/get_embedding.py`, `output_type == 'cell'`, `key='cell'` (`--version ce`): `token_emb(values)` + `pos_emb(position ids)` → `encoder` → concatenate [last token (S), second-to-last (T), max over gene tokens, mean over gene tokens] for `pool_type all`. 4 × 768 = 3,072-d.
5. **Dependencies.** Listed: einops, scanpy, local_attention. Not packaged. Re-implementation needs:
   - `token_emb`: `AutoDiscretizationEmbedding2` (`mlp` Linear 1→100, LeakyReLU(0.1), `mlp2` Linear 100→100, `x = bin_alpha*x + mlp2(x)`, softmax, weighted sum of `emb` (100 × 768); plus `emb_mask`, `emb_pad`).
   - `pos_emb`: learned embedding over 19,266 (+pad) positions.
   - `encoder`: the `transformer` module type, built on `nn.TransformerEncoder` (see `pretrainmodels/transformer.py`), 12 layers.
   - The Performer decoder is not needed for embeddings.
6. **Extra assets.** The gene list above.
7. **Patient-level evidence.** CAR T preprint, not confirmed. The paper evaluates bulk drug response (DeepCDR) and single-cell drug sensitivity (SCAD), which is the closest published use to an outcome task.

### 4.7 TranscriptFormer (CZI)

1. **Weights.** Public S3, MIT licence (repo `LICENSE.md`).
   - `https://czi-transcriptformer.s3.amazonaws.com/weights/tf_sapiens.tar.gz`, 1,820.0 MB
   - `.../tf_exemplar.tar.gz`, 4,102.9 MB
   - `.../tf_metazoa.tar.gz`, 6,341.7 MB
   - `.../all_embeddings.tar.gz`, 4,771.8 MB (only for species outside a model's training set)
   - Format: tar.gz containing a torch state dict (loaded with `torch.load(..., weights_only=True)` in `model/inference.py`), JSON vocabularies (`*_vocab.json`) and a config. File names inside the archive not confirmed.
2. **Size.** TF-Sapiens: 368M trainable + 61M frozen parameters, vocabulary 23,829. TF-Exemplar: 542M + 282M. TF-Metazoa: 444M + 633M (README). README: "A100 40GB recommended"; "a GPU with a lower amount of VRAM (16GB) by setting the inference batch size to 1-4". Expect it to be the slowest of the top picks on this machine.
3. **Input.** Ensembl ids (`var["ensembl_id"]`), raw counts, genes outside the vocabulary dropped. Counts clipped at 30. No normalisation by default (`normalize_to_scale: 0`). Genes are **not** sorted by expression (`sort_genes: false`): non-zero genes in their original column order, truncated to `max_len` 2,048, zero-count positions replaced by `[PAD]` (`data/dataloader.py`).
4. **Embedding.** `model/model.py`: mean over non-padded gene positions of the transformer output (`mean_embeddings(gene_output, pad_mask)`), last layer by default (`--embedding-layer-index -1`). CLI: `transcriptformer inference --checkpoint-path ./checkpoints/tf_sapiens --data-file x.h5ad`.
5. **Dependencies.** `pyproject.toml` v0.6.1: `requires-python >=3.11`, classifiers up to 3.12, hard pins including `torch==2.13.0`, `anndata==0.11.4`, `scanpy==1.11.2`, `cellxgene-census==1.17`, `numpy==2.2.6`. The README still says "PyTorch <=2.5.1", which conflicts with the pin. It will not install into the current environment without overriding pins.
   - Re-implementation: gene embeddings are frozen ESM-2-derived vectors (`PretrainedEmbeddings`) plus an MLP; the encoder is `TranscriptEncoder` built from `FlexAttnTransformerLayer`, which uses `torch.nn.attention.flex_attention` with a causal mask and a count-dependent attention score modifier. That score modifier has to be reproduced exactly; plan to copy `model/layers.py` (16 KB) and `model/model.py` (20 KB) rather than rewrite them, and feed tensors directly instead of AnnData.
6. **Extra assets.** None for human with TF-Sapiens (vocabulary and embeddings ship in the archive).
7. **Patient-level evidence.** None found in a primary source. A secondhand report of a low-label benchmark favouring TranscriptFormer appeared in search results; not confirmed.

### 4.8 STATE embedding model SE-600M (Arc Institute)

1. **Weights.** `https://huggingface.co/arcinstitute/SE-600M`, open.
   - `model.safetensors`, 2,860.3 MB (current); `se600m_epoch4.safetensors`, 2,818.3 MB; Lightning checkpoints `se600m_epoch16.ckpt` and `se600m_epoch4.ckpt`, 11,548.3 MB each (not needed).
   - `protein_embeddings.pt`, 410.9 MB; `config.yaml`.
   - A smaller `arcinstitute/SE-100M` exists (`model.safetensors` 869.2 MB).
   - Licence: **Arc Research Institute State Model Non-Commercial License** (`MODEL_LICENSE.md`, plus an acceptable-use policy). Research sponsored by a commercial entity is excluded from "non-commercial purpose".
2. **Size.** About 715M parameters (from file size). `config.yaml`: 16 layers, `emsize` 2048, 16 heads, `d_hid` 2048, `output_dim` 2048, `pad_length` 2048, `token_dim` 5120. In fp16 about 1.4 GB of weights; at 2,048 tokens × 2,048 dims, batch 4–8 on 16 GB (estimate).
3. **Input.** Gene symbols matched to the keys of `protein_embeddings.pt` (19,790 human genes per config). Counts are `log1p`-transformed (the loader detects whether input is raw or already logged). Sentence: CLS, then genes ranked by expression, ties shuffled, filled to `pad_length` 2,048 (unexpressed genes fill the remainder), plus a learned dataset token appended at the end. Each gene token is the L2-normalised ESM-2 vector; a count embedding (soft binning over 10 bins, `count_encoder` + `bin_encoder`) is added. See `src/state/emb/data/loader.py::sample_cell_sentences`.
4. **Embedding.** `src/state/emb/nn/model.py::StateEmbeddingModel.forward`: decoder output at position 0 (CLS), L2-normalised (2,048-d). `src/state/emb/inference.py::encode_adata` concatenates a 10-d dataset embedding (`dataset_embedder` applied to the last-position output), giving 2,058-d in `obsm["X_state"]`. CLI: `state emb --model-folder SE-600M --input x.h5ad --output y.h5ad`.
5. **Dependencies.** `arc-state` 0.11.3: `requires-python >=3.11,<3.13`, so it **cannot be installed on Python 3.13**. Requires `torch>=2.7`, anndata, scanpy, cell-load, geomloss, peft, wandb.
   - Module structure: `cls_token`, `encoder` (Sequential, 5120 → 2048), `transformer_encoder` (`FlashTransformerEncoder`, `nn/flash_transformer.py`, 4 KB), `decoder` (Sequential with `SkipBlock`s), `count_encoder`, `bin_encoder` (`nn.Embedding(10, d_model)`), `dataset_token`, `dataset_embedder`. Architecture is UCE-derived; reuse the UCE re-implementation and add the count embedding and dataset token.
6. **Extra assets.** `protein_embeddings.pt` (410.9 MB, a torch-saved dict; the official code loads it with `weights_only=False`, check whether `weights_only=True` works).
7. **Patient-level evidence.** None found.

## 5. Per-model details: optional and skipped

### 5.1 Cell2Sentence-Scale (C2S)

- **Weights.** HF `vandijklab/`, open, CC-BY-4.0 for weights (the card states this; code is Apache-2.0). The Gemma base model's own terms may also apply; not confirmed. The repo README carries a patent notice (Yale application US 2025/0139386 A1, exclusive licence to CellType Inc.).
  - `C2S-Scale-Gemma-2-2B`: 5.23 GB, safetensors (2 shards).
  - `C2S-Scale-Gemma-2-27B`: 54.5 GB. Does not fit in 16 GB without heavy quantisation; skip.
  - `C2S-Scale-Pythia-1b-pt`: `model.safetensors` 4.05 GB (repo total 12.1 GB because it includes `optimizer.pt`; download the weights file only).
  - `C2S-Pythia-410m-cell-type-prediction`: `model.safetensors` 1.62 GB. `pythia-160m-c2s`: 0.65 GB (legacy).
- **Input.** Text. Normalise to 10,000 counts and log-transform, rank genes by expression, write the top genes as upper-case symbols separated by spaces. The Gemma card example uses up to 1,000 genes and says "use at least 200 genes for inference".
- **Embedding.** `src/cell2sentence/tasks.py::embed_cells` builds the cell-type-prediction prompt with `n_genes=200` ("The following is a list of {num_genes} gene names ordered by descending expression level in a {organism} cell. … Cell sentence: {cell_sentence}.\nThe cell type corresponding to these genes is:"). `csmodel.py::embed_cells_batched` takes `hidden_states[-1]` and averages over the sequence dimension. The official code averages over all positions including padding; mask padding in a re-implementation and note the difference.
- **Dependencies.** Only `transformers`. The `cell2sentence` package (Python 3.8-era, uses `datasets` and anndata) is not needed. Whether Gemma-2 loads unchanged under transformers 5.x is not confirmed.
- **16 GB.** The 2B model in bf16 is about 5 GB; fine. A 200-gene prompt is several hundred tokens.
- **Patient-level evidence.** None found.

### 5.2 Tahoe-x1

- **Weights.** `https://huggingface.co/tahoebio/Tahoe-x1`, open, Apache-2.0. Per model folder: `model.safetensors`, `best-model.pt`, `vocab.json` (1.7 MB), `model_config.yml`, `collator_config.yml`.
  - `70m-model/model.safetensors` 284.0 MB; `1b-model/` 5,415.5 MB; `3b-model/` 10,868.2 MB.
- **Size.** 70M: 12 layers, d 512, 8 heads, context 1,024. 1.3B: context 2,048. 3B: 32 layers, d 2560, 20 heads, context 2,048, pre-norm. 70M and 1.3B fit easily in bf16; 3B is about 5.4 GB of weights in bf16 and should fit at small batch (estimate).
- **Input.** Ensembl ids (`gene_id_key: "ensembl_id"`), `vocab.json`. scGPT-style: 51 bins, `pad_value` -2, random sampling to the context length (`collator_config.yml`). The 3B config includes a drug (`chemical_encoder`) token; how it is set for unperturbed cells should be read from `scripts/inference/predict_embeddings.py`.
- **Embedding.** `cell_emb_style: cls`; `scripts/inference/predict_embeddings.py` returns `out["cell_emb"]`.
- **Dependencies.** `llm-foundry[gpu]>=0.17.1,<1.0`, `mosaicml-streaming`, `flash-attn`, Composer; Docker is the recommended install. Avoid. Re-implementation: `tahoe_x1/model/blocks.py` (`TXBlock` with `self_attn` from llm-foundry grouped-query attention with `kv_nheads == n_heads`, `up_proj`/`down_proj` MLP, pre-norm) and `model.py`. State-dict key names for the attention block follow llm-foundry and were not read.
- **Patient-level evidence.** None found.

### 5.3 Nicheformer

- **Weights.** `https://huggingface.co/theislab/Nicheformer`, MIT: `model.safetensors` 195.9 MB, `vocab.json` 0.6 MB, `model.h5ad` 1.1 MB (reference gene order), remote-code files. Original weights are on Mendeley Data (not checked).
- **Size.** 12 layers, dim 512, 16 heads, feed-forward 1024, context 1,500, about 49M parameters (from file size).
- **Input.** Ensembl ids, gene token = index + 30. Normalise to 10,000, divide by the technology mean vector (`data/model_means/dissociated_mean_script.npy`, 163 KB, in `github.com/theislab/nicheformer`), `log1p`, rank descending, top 1,500. Three context tokens are prepended: species (human = 5), assay (e.g. 10x 3' v3 = 11), modality (dissociated = 3).
- **Embedding.** `modeling_nicheformer.py::get_embeddings(layer=-1, with_context=False)`: drop the three context tokens, mean over positions. The HF port's mean does not mask padding.
- **Dependencies.** The HF tokenizer imports anndata and numba; the model is a standard `nn.TransformerEncoder` and is easy to rebuild.
- **Patient-level evidence.** None found.

### 5.4 AIDO.Cell (renamed GB.Cell on HF)

- **Weights.** `genbio-ai/GB.Cell-3M` (14.6 MB), `GB.Cell-10M` (44.3 MB, `.bin` only), `GB.Cell-100M` (`model.safetensors` 399.5 MB). No 650M repo is listed under the org now. **GenBio AI Community License, non-commercial.**
- **Size.** 100M: 18 layers, hidden 640 (config; the card table says 650), 20 heads, SwiGLU.
- **Input.** The scFoundation 19,264-gene symbol list, all genes dense. `log1p(counts / total * 1e4)`, two depth tokens appended, each `max(log10(total), 5)` as written in `gb_cell/utils/preprocessing.py`, values clipped at 20. Attention mask marks genes absent from the dataset.
- **Embedding.** `huggingface/gb.cell/embed.py`: mask-weighted mean of `last_hidden_state`.
- **Dependencies.** Standalone package in `github.com/genbio-ai/ModelGenerator/huggingface/gb.cell` pins `transformers<5`; `modeling_cellfoundation.py` is 77 KB. Every cell is 19,266 tokens, so it needs flash attention or SDPA with bf16, and will run at a few cells per second on 16 GB (estimate).
- **Patient-level evidence.** None found.

### 5.5 CellPLM

- **Weights.** Dropbox `https://www.dropbox.com/scl/fo/i5rmxgtqzg7iykt2e9uqm/h?rlkey=o8hi0xads9ol07o48jdityzv1&dl=0`, version `20230926_85M` (`.best.ckpt` + `.config.json`). Size not confirmed. Code BSD-2-Clause; no separate weights licence found.
- **Size.** About 85M (name). Encoder: Flowformer, 4 layers, hidden 1024, latent 512 (GMVAE).
- **Input.** Ensembl ids, 19,374 genes listed in `ckpt/20230926_85M.config.json` (in the repo, 369 KB). Raw counts, `log1p` inside the embedder, then a sparse product with the gene-embedding matrix. Tokens are cells, not genes.
- **Embedding.** `CellPLM/pipeline/cell_embedding.py::CellEmbeddingPipeline.predict` → `out_dict['pred']`. By default the whole dataset is one batch, and the transformer attends across cells, so the output depends on batch composition. For patient-level work, embed each sample as its own batch and say so.
- **Dependencies.** `pydance` (DANCE), `mygene`, torch 1.13 in the full install. Avoid.
- **Patient-level evidence.** CAR T preprint, not confirmed.

### 5.6 scPRINT / scPRINT-2

- **Weights.** `https://huggingface.co/jkobject/scPRINT` (Apache-2.0 tag; code GPL-3.0): `small-v2.ckpt` 889.7 MB (scPRINT-2 default), `medium-v1.ckpt` 303.3 MB, `large-v1.ckpt` 1,237.2 MB. Lightning checkpoints (pickle). The README also points to `huggingface.co/jkobject/scPRINT-2`, which the API did not list.
- **Input.** Raw counts, Ensembl ids or HUGO symbols, `organism_ontology_term_id` in `obs`.
- **Embedding.** `scprint2 embed --adata … --ckpt_path small-v2.ckpt --species "NCBITaxon:9606"`; implementation in `scprint2/tasks/cell_emb.py` (32 KB). Which output is the recommended cell embedding was not read; not confirmed.
- **Dependencies.** scPRINT-2 states support for Python 3.10–3.15, so it is the one package here that should install on 3.13, but it pulls scDataLoader, GRnnData, simpler-flash, and LaminDB for most workflows. `model.py` is 115 KB; a faithful minimal re-implementation is not realistic.
- **Patient-level evidence.** None found.

### 5.7 scMulan

- **Weights.** `https://cloud.tsinghua.edu.cn/f/2250c5df51034b2e9a85/?dl=1`. Size not confirmed. Code MIT.
- **Input.** Symbols mapped to a 42,117-gene list (`scMulan/reference/GeneSymbolUniform/`), data normalised to 10,000 and `log1p` (asserts max < 10), expression binned into 10 linear levels per cell.
- **Embedding.** `scMulan/scMulan.py::get_cell_embedding`: `hidden[-1][0, -2, :]` from a `generate_cellGenesis` call, one cell at a time.
- **Dependencies.** Pins `torch==2.0.1`, `transformers==4.30.2`. The model is a minGPT-style decoder and could be rebuilt, but cell-by-cell generation is slow.
- **Patient-level evidence.** None found.

### 5.8 CellFM

- **Weights.** `https://huggingface.co/ShangguanNingyuan/CellFM`: `CellFM_80M_weight.ckpt` 1,034.3 MB, `base_weight.ckpt` 9,659.4 MB (800M model). MindSpore checkpoints. **CC-BY-NC-ND-4.0.** Third-party PyTorch conversions: `perturblab/cellfm-80m` (344.8 MB), `perturblab/cellfm-800m` (3,219.9 MB), no licence stated.
- **Size.** 800M: 40 layers, dim 1536, 48 heads, 2,048 non-zero genes, 24,072-gene vocabulary (perturblab config). RetNet-style retention layers.
- **Dependencies.** Official: `mindspore=2.2.10`, Python 3.9. Not viable here.
- **Patient-level evidence.** None found.

### 5.9 GeneCompass

- **Weights.** `https://www.scidb.cn/en/anonymous/SUZOdk1y` (Small 6-layer, Base 12-layer). Prior-knowledge embeddings on Google Drive (`drive.google.com/drive/folders/1a8jhpyw4jmAifK6Ui6u1RJtRFlbsdx08`). An unofficial HF copy `chenbohao/GeneCompass` has `pytorch_model.bin` 1,152.2 MB. The GitHub repo has **no licence**.
- **Input.** Geneformer-style ranking plus expression values and four prior-knowledge embeddings; token dictionaries are pickles (`human_mouse_tokens.pickle`).
- **Dependencies.** torch 1.13.1, a modified transformers tree. Not viable at reasonable cost.
- **Patient-level evidence.** None found.

## 6. Other 2025–2026 models seen

- **scConcept** (Theis lab): `https://huggingface.co/theislab/scConcept`, MIT, contrastive pre-training. Checkpoints `corpus230M[human]-model170M/model.ckpt` 4,136 MB, `corpus40M-model30M/model.ckpt` 358 MB. Package `sc-concept` requires Python ≥ 3.12; the card says the standard install is enough for extracting embeddings. Worth a look if one more recent model is wanted; details not read.
- **PULSAR** (Stanford, bioRxiv 2025.11.24.685470): a donor-level model on top of UCE embeddings, PBMC only, MIT (`KuanP/PULSAR-aligned` on HF). It is a patient-representation method rather than a cell-embedding baseline; relevant as a comparator for blood cohorts.
- **Tahoe-100M scVI** (`tahoebio/Tahoe-100M-SCVI-v1`, MIT, `model.pt` 1,010 MB): scVI trained on perturbed cell lines; not a general reference.
- **Novae** (`prism-oncology/novae-human-0`): spatial; out of scope.

## 7. Implementation notes common to all

- **Randomness.** scGPT, UCE, STATE and Tahoe-x1 sample or tie-break at random when building the input. Fix the seed and record it; consider averaging two or three draws for UCE if variance matters.
- **Pickles.** scGPT, UCE, scFoundation, scVI and SCimilarity ship torch pickles. Use `torch.load(..., weights_only=True)`; scVI needs numpy types allow-listed. `species_offsets.pkl` (UCE) and the Geneformer `.pkl` dictionaries are plain pickles.
- **Gene identifiers.** Symbol-native: scGPT, UCE, scFoundation, SCimilarity, STATE, C2S, AIDO.Cell. Ensembl-native: Geneformer, scVI, TranscriptFormer, Tahoe-x1, Nicheformer, CellPLM. The Geneformer `gene_name_id_dict_gc104M.json` already in the repo covers the symbol → Ensembl direction.
- **Mirrors.** The `perturblab/*` and `tdc/*` HF repos are third-party re-uploads. They are convenient (HF hosting, sometimes safetensors) but their equivalence to the official files was not verified, and some carry licence tags that differ from the original (scFoundation).

## 8. Sources

- scGPT: `github.com/bowang-lab/scGPT` (README, `pyproject.toml`, `scgpt/tasks/cell_emb.py`, `scgpt/model/model.py`, `scgpt/data_collator.py`, `scgpt/preprocess.py`, `scgpt/utils/util.py`, zero-shot tutorial notebook); HF `perturblab/scgpt-human`, `perturblab/scgpt-continual-pretrained`, `tdc/scGPT`.
- UCE: `github.com/snap-stanford/UCE` (README, `model.py`, `eval_data.py`, `evaluate.py`, `eval_single_anndata.py`, `data_proc/data_utils.py`); figshare record 24320806.
- scFoundation: `github.com/biomap-research/scFoundation` (README, `MODEL_LICENSE`, `model/README.md`, `model/get_embedding.py`, `model/load.py`, `model/pretrainmodels/`); HF `genbio-ai/scFoundation`, `perturblab/scfoundation-cell`.
- CellPLM: `github.com/OmicsML/CellPLM`.
- Geneformer: `huggingface.co/ctheodoris/Geneformer`.
- Nicheformer: `huggingface.co/theislab/Nicheformer`, `github.com/theislab/nicheformer`.
- TranscriptFormer: `github.com/czi-ai/transcriptformer`; S3 `czi-transcriptformer`.
- scMulan: `github.com/SuperBianC/scMulan`. GeneCompass: `github.com/xCompass-AI/GeneCompass`.
- STATE: `github.com/ArcInstitute/state`; `huggingface.co/arcinstitute/SE-600M`.
- CellFM: `github.com/biomed-AI/CellFM`; `huggingface.co/ShangguanNingyuan/CellFM`.
- scPRINT: `github.com/cantinilab/scPRINT`, `github.com/cantinilab/scPRINT-2`; `huggingface.co/jkobject/scPRINT`.
- AIDO.Cell: `huggingface.co/genbio-ai/GB.Cell-100M`; `github.com/genbio-ai/ModelGenerator/tree/main/huggingface/gb.cell`.
- Tahoe-x1: `github.com/tahoebio/tahoe-x1`; `huggingface.co/tahoebio/Tahoe-x1`.
- C2S: `github.com/vandijklab/cell2sentence`; `huggingface.co/vandijklab/C2S-Scale-Gemma-2-2B`.
- SCimilarity: `github.com/Genentech/scimilarity`; Zenodo 10685499.
- Census scVI: `chanzuckerberg.github.io/cellxgene-census/notebooks/analysis_demo/comp_bio_scvi_model_use.html`; S3 `cellxgene-contrib-public/models/scvi/`.
- Patient-level literature: bioRxiv 10.1101/2025.11.24.685470 (PULSAR); Research Square rs-10412263 (CAR T); Genome Biology 10.1186/s13059-025-03574-x (zero-shot limits); ICLR 2026 SCOPE; BMC Bioinformatics 2026 TissueFormer; NeurIPS 2024 PaSCient. Only PULSAR's model card and abstract-level descriptions were read; the others were seen as search results.
