# Foundation-model baselines: audit of input preprocessing and inference

Audit date 2026-12-27. Read-only: no code, result, embedding or page file was changed. Scope: `fm/geneformer_embed.py`,
`fm/geneformer_ft.py`, `fm/scgpt_embed.py`, `fm/uce_embed.py`, `fm/scvi_embed.py`, `fm/gene_map.py`, `spr/genes.py`, the stored
embeddings `runs/emb/<cohort>_<model>.npz` (168 files, 31 cohorts) and the model names in `site/build_data.py:90-98`.

## How this was checked, and what that does and does not prove

- **Authors' reference.** None of the authors' packages (geneformer, scgpt, scvi-tools, UCE) is installed or vendored on this
  machine, so the reference is the authors' source read from the official repositories on 2026-12-27 (URLs in the tables), plus
  the files shipped with the checkpoints (`args.json`, token / median dictionaries, the scVI `attr_dict`, UCE asset files).
  The remote source was read through a fetch tool that returns excerpts; every statement attributed to it below is an excerpt it
  returned, but the files were not read in full line by line.
- **Our side** was read line by line; `file:line` references are to the working tree at commit `0b41195`.
- **Measured, CPU only (one E-core), with the helper scripts in `tools/`:**
  `fm_audit_coverage.py` (count type and vocabulary coverage, all 39 cohorts), `fm_audit_unmapped.py` (which genes are lost),
  `fm_audit_extra.py` (UCE case bug, RNA-only coverage), `fm_audit_embeddings.py` (integrity of the stored embeddings),
  `fm_audit_geneformer_check.py` (independent re-tokenisation and float32 forward pass against the stored embedding).
- **No GPU job was run.** None of the three permitted GPU slots was used.
- **Not proven:** numerical equality of the plain-PyTorch re-implementations of scGPT and UCE with the authors' own packages.
  That needs the authors' package in a separate environment and was out of reach here (see "Could not verify").

Verdicts: **matches**, **deviates-defensible** (state it on the page), **deviates-needs-fix**, **unknown**.

## Summary

| Model | Verdict | Main points |
|---|---|---|
| Geneformer V1-10M / V2-104M / V2-316M / V2-104M_CLcancer (zero-shot) | tokenisation matches; one bug on one cohort; pooling differs from the V2 default | Inverse log uses the wrong base for the one log-scaled cohort. V2 embeddings are mean-pooled; the authors' default for V2 is the `<cls>` token. |
| Geneformer fine-tuning | no leakage; a reduced recipe, not the authors' | Labels, weights and schedule use the training fold only; no early stopping, no checkpoint selection. Top two layers, one epoch, 1,024 tokens, 200 cells per sample, no hyperparameter tuning. The docstring calls it "the published classification recipe"; it is not. |
| scGPT whole-human | matches the embedding code; deviates-defensible on gene selection | All vocabulary genes with random sampling to 1,200, where the authors' zero-shot tutorial first selects 3,000 highly variable genes. |
| UCE 4-layer / 33-layer | one bug (all cohorts, small); one bug on one cohort | 274 protein-coding genes dropped by a case-sensitive lookup (0.2 to 0.6% of counts). Log-scaled cohort is log-transformed twice. |
| scVI Census 2024-02-12 | encoder matches the checkpoint; one bug on one cohort | 38 to 97% of the model's 8,000 genes are present (median 54%). All cells are embedded, not 500 per sample. Wrong inverse-log base on the log-scaled cohort, which is not count data in any case. |

## 1. Geneformer (zero-shot embeddings)

Reference files: `geneformer/tokenizer.py`, `geneformer/emb_extractor.py`, `geneformer/perturber_utils.py` at
`https://huggingface.co/ctheodoris/Geneformer/raw/main/geneformer/<file>`; model card
`https://huggingface.co/ctheodoris/Geneformer/raw/main/README.md`.

| Aspect | Authors' reference | What we do | Verdict |
|---|---|---|---|
| Input values | `tokenizer.py` docstring: "raw counts scRNAseq data without feature selection"; required cell attribute `n_counts`, "total read counts in that cell" | Stored matrix, all genes; `lib = X.sum(1)` over all columns (`fm/geneformer_embed.py:13,18`) | matches for the 38 integer-count cohorts; see section 6 for `sade_feldman_2018` |
| Normalisation | `X_view / n_counts * target_sum` with `target_sum=10_000`, then `/ norm_factor_vector` (gene medians); no log | `X.data / lib * 1e4 / col_med` (`geneformer_embed.py:20`) | matches |
| Rank encoding | `tokenize_cell`: non-zero genes, `np.argsort(-gene_vector)` | non-zero, `np.argsort(-v, kind='stable')` (`:20-21`) | matches (ties may order differently; the official sort is not stable either) |
| Gene identifiers | Ensembl ids required (`ensembl_id`); only genes in the median dictionary are tokenised (`genelist_dict`) | Symbols mapped to Ensembl with the model's own `gene_name_id_dict_<version>.json`, then HGNC previous symbols (`spr/genes.py:66-76`); names that are already `ENSG…` pass through; a gene needs a token and a median (`:15`) | deviates-defensible (deposits carry symbols only). No versioned Ensembl ids occur in any cohort (measured) |
| Duplicate genes | `collapse_gene_ids=True`: counts of columns that map to the same Ensembl id are summed (`sum_ensembl_ids`) | Not summed: each column becomes its own token, so a gene can appear twice in a cell's sequence (`:15,20-21`) | deviates-defensible, small: 0 to 15 duplicate columns in the embedded cohorts (`cart_li_2023` 14 / 11 for V1 / V2, `covid_combat_2022` 15 / 13). Would be 81 in `cart_deng_2020`, which has no embeddings yet |
| Deprecated-id collapse | `gene_mapping_file=ENSEMBL_MAPPING_FILE` (and the 30M one for V1) | Not applied; the file is not in `raw/geneformer/geneformer/` | unknown (file not available locally; effect not measured) |
| Dictionaries, V1 | `model_version == "V1"`: `GENE_MEDIAN_FILE_30M`, `TOKEN_DICTIONARY_FILE_30M`, `model_input_size = 2048`, `special_token = False` | `gc30M` dictionaries, `L = 2048`, no special tokens (`:11,22`). JSON copies verified equal to the shipped pickles (25,426 tokens, 25,424 medians) | matches |
| Dictionaries, V2 | defaults: `model_input_size=4096`, `special_token=True`; truncate to `model_input_size - 2`, insert `<cls>` first and `<eos>` last | `gc104M` dictionaries, `L = 4096`, `[<cls>] + t[:L-2] + [<eos>]` (`:11,22`). JSON verified equal to the pickles (20,275 tokens = `vocab_size` in all three V2 configs; `<cls>` = 2, `<eos>` = 3) | matches |
| Layer | `EmbExtractor(emb_layer=-1)`: "-1: 2nd to last layer"; `layer_to_quant = pu.quant_layers(model) + self.emb_layer`, `outputs.hidden_states[layer_to_quant]` | `hidden_states[-2]` (`:32`) | matches |
| Pooling, V1 | `model_version == "V1"` sets `emb_mode = "cell"`: mean over non-padding positions | mean over non-padding positions (`:33,36`) | matches |
| Pooling, V2 | default `emb_mode="cls"` ("CLS embeddings are cell embeddings derived from the CLS token"). `"cell"` is also supported and then excludes `<cls>` and `<eos>` (`non_cls_embs = embs_i[:, 1:, :]`, `mean_nonpadding_embs(non_cls_embs, original_lens - 2)`) | mean over gene tokens, `<cls>` and `<eos>` excluded (`:34-36`): the official `"cell"` mode, not the default | **deviates-defensible, but it is not the authors' default for V2.** In 8 cells of `icb_pozniak` the mean-pooled and `<cls>` vectors of the same layer have cosine about -0.5, so they are different representations; which one predicts outcomes better was not tested |
| Precision | no half precision or autocast in `emb_extractor.py` / `load_model` | `.half()` (`:24`), stored as float16 | deviates-defensible. Measured: cosine between the stored vector and an independent float32 recomputation is at least 0.9997 (V2-104M, 8 cells; minimum 0.99978) and 0.9998 (V1-10M, 8 cells; minimum 0.99987) on `icb_pozniak` |
| Cells with no token | not applicable | left as a zero vector and still pooled (`:29`) | not triggered: 0 all-zero rows in all 168 stored files |

The independent re-tokenisation in `tools/fm_audit_geneformer_check.py` (dense arithmetic following `tokenizer.py`, float32
`BertModel`) reproduces the stored embeddings (cosine 0.99996 mean for V2-104M, 0.99997 for V1-10M, `icb_pozniak`; 1.0000 on
`sade_feldman_2018` with the script's own inverse). This confirms our tokenisation arithmetic and the stored files; it uses
`transformers`, not the `geneformer` package.

## 2. Geneformer fine-tuning (`fm/geneformer_ft.py`)

Reference: `geneformer/classifier.py`, `geneformer/classifier_utils.py` (same repository), model card.

| Aspect | Authors' reference | What we do | Verdict |
|---|---|---|---|
| Label use | not applicable | Splits from `PR.get_splits` (`:14`); per fold the training cells are `ctr = trs[sid]` (`:43`), class weights from `y[trs]` only and normalised on `w[ctr]` (`:45`); the test fold is only scored (`:50-55`) | no leakage found |
| Early stopping / checkpoint selection | cell classifier default: 10 epochs, `evaluation_strategy = "epoch"`, `load_best_model_at_end = True` on a validation split taken from the training data | none: a fixed single epoch, the final weights are used (`:44-49`) | no leakage (nothing is selected on any held-out data) |
| Tokenisation | as section 1, 4,096 tokens | as section 1 but truncated to 1,024 tokens (`:12,21`), at most 200 cells per sample, seeded (`:17`) | deviates-defensible (cost) |
| Trainable layers | `freeze_layers=0` by default ("no layers will be frozen") | lower 10 of 12 layers frozen, top 2 plus a linear head trained (`:23-34`) | deviates-defensible (cost) |
| Head | `"CellClassifier": BertForSequenceClassification` | mean over all tokens including `<cls>` and `<eos>` -> dropout 0.1 -> `Linear(768, 1)` (`:31-34`) | deviates-defensible. How `BertForSequenceClassification` pools was not re-read here |
| Optimiser | defaults: batch 12, weight decay 0.001; learning rate 5e-5, linear schedule, 500 warm-up steps are set only for 6-layer models; `training_args` docstring: "Hyperparameter tuning is highly recommended, rather than using defaults"; model card: "there are no uniformly applicable default hyperparameters for Geneformer" | AdamW 5e-5, weight decay 1e-3, batch 24, 10% linear warm-up then linear decay, 1 epoch, no tuning (`:40,44`) | deviates-defensible; **must be described as an untuned, reduced fine-tune** |
| Loss | not applicable | class-balanced, each patient equal weight (`:45,49`) | our choice, training fold only |
| Log-scaled cohort | raw counts | `np.expm1` (`:15`) | **deviates-needs-fix** (section 6) |
| Docstring | | "The published classification recipe" (`:2`) | **wording needs fix**: this is not the authors' recipe (frozen layers, 1 epoch, 1,024 tokens, mean-pool head) |

## 3. scGPT

Reference: `scgpt/tasks/cell_emb.py`, `scgpt/data_collator.py` at `https://raw.githubusercontent.com/bowang-lab/scGPT/main/…`;
`README.md`; `tutorials/zero-shot/Tutorial_ZeroShot_Integration.ipynb`; local `raw/scgpt/human/args.json`.

| Aspect | Authors' reference | What we do | Verdict |
|---|---|---|---|
| Input values | `adata.X` used as is in `get_batch_cell_embeddings`; no `normalize_total`, `log1p` or gene selection inside `embed_data` | stored values as is (`fm/scgpt_embed.py:28,32`) | matches |
| Genes | `vocab[gene] if gene in vocab else -1`, genes with -1 dropped; symbols (`gene_col`) | symbols, exact then HGNC previous symbols (`:28`) | matches (the HGNC step adds genes the official exact match would drop) |
| Gene selection | Tutorial: `sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG, flavor='seurat_v3')` with `N_HVG = 3000`, then `embed_data` | all vocabulary genes (`:5,28`) | **deviates-defensible**: a per-cohort gene selection would make the embedding depend on the cohort. Consequence: a cell with more than 1,199 expressed vocabulary genes is represented by a random subset of them (how many cells that is was not counted) |
| Non-zero genes, `<cls>` | `nonzero_idx = np.nonzero(row)[0]`; `<cls>` inserted first with value `pad_value` (-2 in `args.json`) | `v > 0`; `CLS` first with -2.0 (`:32,36`) | matches |
| Binning | collator: `binning(row=expressions[self.keep_first_n_tokens:], n_bins=51)` applied before sampling | `np.quantile(v, np.linspace(0, 1, 50))`, random tie-breaking between left and right digitisation, then sampling (`:34-35`) | matches by reading (the `binning` function body itself was taken from `docs/fm_baselines.md`, not re-fetched) |
| Length | `max_length=1200`, `sampling=True`, `keep_first_n_tokens=1`: `torch.randperm` over the genes | 1,199 genes drawn without replacement plus `<cls>` (`:10,35`), seeded | matches |
| Model | `domain_spec_batchnorm=False`, `pre_norm=False`, `use_batch_labels=False`; 12 layers, 512, 8 heads, `d_hid` 512 (`args.json`) | same; checkpoint keys not loaded are only `decoder.*`, `mvc_decoder.*`, `flag_encoder.*`; no batch-norm keys exist in the file; `load_state_dict(strict=True)` on the rest (`:12-27`) | matches by reading |
| Embedding | `embeddings[:, 0, :]` of `model._encode(...)`, L2-normalised | `[:, 0]` of the last layer, `normalize` (`:18,42`) | matches |
| Precision | `torch.cuda.amp.autocast(enabled=True)` | `torch.autocast('cuda', dtype=torch.float16)` (`:38`) | matches |
| Checkpoint | README: "We recommend using the `whole-human` model for most applications by default"; the tutorial uses `scGPT_human`. The README also lists a continual-pretrained checkpoint "For zero-shot cell embedding related tasks" and a pan-cancer one | whole-human (`raw/scgpt/human/best_model.pt`) | matches the default; an scGPT author may ask for the continual-pretrained checkpoint as well |
| Log-scaled cohort | counts expected | stored log2(TPM+1) values binned directly (no inverse) | matches in effect: binning is by per-cell quantiles of the non-zero values, which a monotone transform does not change |

## 4. UCE (4-layer and 33-layer)

Reference: `eval_data.py`, `evaluate.py`, `model.py`, `eval_single_anndata.py`, `data_proc/data_utils.py`, `README.md` at
`https://raw.githubusercontent.com/snap-stanford/UCE/main/…`; local asset files in `raw/uce/`.

| Aspect | Authors' reference | What we do | Verdict |
|---|---|---|---|
| Input values | README: "The `.X` slot of the file should be scRNA-seq counts"; counts are stored in an `int64` memmap (`data_utils.py`, `eval_data.py`) | stored values as float (`fm/uce_embed.py:27,33`) | matches for integer counts; see section 6 for the log-scaled cohort |
| Gene matching | var names are gene symbols, "not ENSEMBLIDs"; both sides upper-cased: `species_to_pe = {species:{k.upper(): v …}}`, `spec_pe_genes.index(k.upper()) + offset` | the cohort name is upper-cased (`map_genes(..., upper=True)`), the protein-embedding keys are **not** (`pe = {g: i …}`, `:26-27`) | **deviates-needs-fix.** 274 of the 19,790 human keys are mixed case (`C10orf105`, …). They exist upper-cased in `species_chrom.csv`, so the official code keeps them and ours drops them: 205 to 272 genes per cohort, 0.22 to 0.64% of counts (median 0.35%) |
| Token ids | index in the human protein-embedding key list + species offset | `pe[...] + HOFF`, `HOFF = 13466` (`:13,28`). Verified: `human_pe_genes.json` equals the key order of `Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt` (19,790 keys); `species_offsets.pkl` gives human = 13466; upper-casing creates no key collisions, so indices do not shift | matches |
| Chromosome codes, starts | `pd.Categorical(species + "_" + chromosome)` codes over all species; `start` column | same construction (`:26,28`); no duplicate human symbols in the csv | matches |
| Gene / cell filters | `filter=True`: `sc.pp.filter_genes(min_cells=10)`, `sc.pp.filter_cells(min_genes=25)` | not applied (stated in the docstring, `:7-8`) | deviates-defensible (no cell is removed from a patient) |
| Sampling | `weights = torch.log1p(counts)`, normalised; `np.random.choice(..., size=args.sample_size, p=weights, replace=True)` with `sample_size=1024` | `np.log1p(v)`, 1,024 draws with replacement (`:35`) | matches |
| Sentence | CLS (3); per chromosome in shuffled order: `chrom + CHROM_TOKEN_OFFSET` (143574), genes by start, `chrom_token_right_idx` (2); pad 0; `pad_length=1536` | same (`:13,33-37`) | matches |
| Padding and mask | collator returns `batch_sentences[:, :max_len]`; `src_key_padding_mask=(1 - mask)` with a float mask | padded to the batch maximum, float `1 - mask` (`:24,40-42`) | matches, including the float mask (padding is biased, not excluded, as in the official code) |
| Batch size | default 25; README: 25 for the 33-layer model on 80 GB | 25 (4-layer), 8 (33-layer) (`:13`) | deviates-defensible: with the float mask an embedding depends slightly on the padding of its batch, in the official code too; the size of that effect was not measured |
| Model | `TransformerModel(token_dim=5120, d_model=1280, nhead=20, d_hid=5120, nlayers=4 or 33, dropout=0.05, output_dim=1280)`; the checkpoint's own `pe_embedding` is used when it has 145,469 rows; tokens L2-normalised; `encoder(src) * sqrt(d_model)`; CLS = `gene_output[0]`, L2-normalised; `model.eval()`; no mixed precision | same, `strict=True` load apart from the positional buffer, float32 (`:14-25,42`) | matches by reading |
| Randomness | unseeded NumPy global RNG | `default_rng(1)` (`:31`) | matches (seeded where the authors are not) |
| Duplicate columns | not handled (`.index()` returns the same row for both) | first column kept, later ones dropped (`:27`) | deviates-defensible, at most 15 columns in an embedded cohort |
| Empty cell | removed by the cell filter | `[CLS, 2]` sentence (`:34`) | deviates-defensible; whether any embedded cell is empty was not counted |

## 5. scVI (CELLxGENE Census model)

Reference: the checkpoint itself (`raw/scvi_census/model.pt`, read with `fm/safe_pt.py`), and the Census tutorial
`https://chanzuckerberg.github.io/cellxgene-census/notebooks/analysis_demo/comp_bio_scvi_model_use.html`.

| Aspect | Authors' reference | What we do | Verdict |
|---|---|---|---|
| Checkpoint contents | `attr_dict`: scvi-tools 1.0.4, `n_hidden` 128, `n_latent` 50, `n_layers` 2, `dropout_rate` 0.1, `gene_likelihood` nb, `latent_distribution` normal, `encode_covariates` False, `batch_key` "batch" (6,006 categories), 8,000 genes, 34,544,157 cells | encoder weight shape `(128, 8000)`: no covariate enters the encoder | consistent with the script's description |
| Usage | tutorial: var index = Ensembl ids, `obs["batch"] = "unassigned"` ("This could be any dummy value"), `prepare_query_anndata`, `load_query_data`, `is_trained = True`, `get_latent_representation()`; raw matrix, normalisation only afterwards | numpy re-implementation: `log1p` of the summed raw counts of the model genes, two blocks Linear -> BatchNorm (running statistics, eps 1e-3) -> ReLU, then `mean_encoder` (`fm/scvi_embed.py:14-19`) | matches by reading (posterior mean of a normal latent; batch does not enter the encoder). Not compared numerically with scvi-tools |
| Gene mapping | Ensembl ids; the tutorial itself logs "Found 62.2% reference vars in query data" on its example | symbol -> Geneformer V2 dictionary, else HGNC (`:12-13`); missing genes are zero; duplicate columns are summed (`:14`) | deviates-defensible. Measured 3,056 to 7,770 of 8,000 model genes found (median 4,357, 54%) in the 31 embedded cohorts. Adding the CELLxGENE symbol table of `fm/gene_map.py` would recover at most 3 more genes per cohort, so the loss is in the deposits, not in the mapping |
| Unused helper | | `fm/gene_map.py` writes `runs/gene_symbol_ensembl.json`, which `fm/scvi_embed.py` never reads; its docstring describes a fix that is not wired in | wording / dead code (no effect on results, see the row above) |
| Cells embedded | all cells | every cell of the cohort (`idx = np.arange`, `:20`), up to 12,986 per sample | deviates-defensible, **but not the same cells as the other models** (500 per sample); say so on the page |
| Log-scaled cohort | raw counts | `expm1` then `log1p` (`:11,14`) | **deviates-needs-fix** (section 6) |

## 6. Cohorts whose stored matrix is not raw integer counts

Measured on every `data/<cohort>/counts.npz` (5,000,000 sampled non-zero values per cohort; `tools/fm_audit_coverage.py`).

**38 of 39 cohorts hold integer counts** (fraction of non-integer values 0.000, smallest non-zero value 1).

| Cohort | What is stored | Evidence |
|---|---|---|
| `sade_feldman_2018` | **log2(TPM + 1)**, Smart-seq2 (full-length, not UMI). `meta.json` says `normalized: true, logged: true` but not the base | 99.0% of values non-integer, maximum 19.42. `2^x - 1` sums to 994,726 per cell (median; 5th to 95th percentile 989,861 to 997,729), i.e. TPM. `expm1(x)` sums to about 3.5e7 per cell |
| `nsclc_pbmc_zenodo_24585234` | integer counts, but **recovered by us** from the deposit's `log1p(count / total * K)` (`prep/nsclc_pbmc_zenodo_24585234.py:6-8`, checked per cell at conversion) | stored values are integers; the deposit was not |
| `tb_nathan_2021` | integer counts, but the matrix also holds 31 CITE-seq antibody rows (`*_protein`) carrying 24.0% of all counts | `tools/fm_audit_extra.py` |
| `mm_zada_2026` | integer counts, with 92 ERCC spike-in rows carrying 3.4% of counts (no FM embeddings yet) | same |

### `sade_feldman_2018` × model

| Model | What the script does | Defensible? |
|---|---|---|
| Geneformer V1-10M, V2-104M, V2-316M, V2-104M_CLcancer (`geneformer_embed.py:14`) and fine-tuning (`geneformer_ft.py:15`) | `np.expm1(x)`: inverse of a natural log applied to log2 data, giving `(TPM + 1)^1.4427 - 1`. The per-cell total is a constant and does not matter, but dividing by the gene medians and ranking does | **No: needs fix (`2^x - 1`).** Measured on 10 cells: the gene set is the same, 83 to 86 of the top 100 ranked genes agree, about 2% of positions hold the same gene; cosine between the stored and the corrected embedding 0.998 (V2-104M) and 0.945 (V1-10M). After the fix the input is TPM from full-length reads ranked against UMI-derived medians: usable, and a limitation to state |
| scGPT (`scgpt_embed.py:32-34`) | bins the stored values directly | Yes: quantile binning is unchanged by a monotone transform. Limitation: plate data |
| UCE 4-layer (`uce_embed.py:35`); 33-layer not run on this cohort | sampling weight `log1p(x)` = `log1p(log2(TPM + 1))`, a double log | **No: needs fix.** The intended weight `log1p(TPM)` is proportional to the stored value `x`. Total-variation distance between the two sampling distributions: median 0.079 over 100 cells. (The official code would instead truncate the values to integers.) |
| scVI Census (`scvi_embed.py:11,14`) | `log1p(expm1(x))` = `x` = log2(TPM + 1), i.e. 1.44 × ln(TPM + 1), fed to an encoder trained on `log1p` of UMI counts | **No.** With the correct base the input would be `log1p(TPM)` with a million "counts" per cell, still far from the training distribution. There is no author-documented way to use this model on TPM; drop this cell of the table or mark it as outside the model's intended input |

Outside the scope of this audit but the same flag: `spr/samplerep2.py:134` also applies `np.expm1` to `logged` cohorts.

## 7. Vocabulary coverage

Per cohort and model: **% of expressed genes mapped / % of total counts mapped**, with the mapping calls of the scripts
(`tools/fm_audit_coverage.py`). "Expressed" = non-zero column sum. Counts are the stored values (for `sade_feldman_2018`,
log2(TPM+1) units; on the TPM scale its shares are Geneformer 81.6%, scGPT 98.5%, UCE 83.7%). For scVI the share of counts is low
by construction (an 8,000-gene model); the relevant figure is the number of model genes found.

| cohort | genes (expressed) | Geneformer V1 | Geneformer V2 | scGPT | UCE | scVI Census | scVI model genes found (of 8,000) | flag |
|---|---|---|---|---|---|---|---|---|
| ad_dharshini_2026 | 59095 (34248) | 53.3 / 87.5 | 52.7 / 87.6 | 71.9 / 95.5 | 50.8 / 87.0 | 14.6 / 30.2 | 7770 (97.1%) |  |
| aml_gse279904 | 20001 (18559) | 98.5 / 99.8 | 99.9 / 100.0 | 97.1 / 99.8 | 95.7 / 99.5 | 19.0 / 42.5 | 3791 (47.4%) |  |
| breast_griffiths_2021 | 21279 (20685) | 84.9 / 86.4 | 84.5 / 86.5 | 99.6 / 99.8 | 83.7 / 86.1 | 18.3 / 26.7 | 3979 (49.7%) |  |
| cart_deng_2020 (no FM embeddings yet) | 32740 (25557) | 67.2 / 98.6 | 66.6 / 98.6 | 89.9 / 99.6 | 65.5 / 98.1 | 13.0 / 36.9 | 3920 (49.0%) |  |
| cart_li_2023 | 39404 (37215) | 48.7 / 95.9 | 47.4 / 95.9 | 71.3 / 99.5 | 46.4 / 95.6 | 14.9 / 37.8 | 5615 (70.2%) |  |
| cd_li_2024 (no FM embeddings yet) | 25634 (25000) | 67.7 / 85.0 | 67.4 / 85.3 | 93.6 / 93.5 | 66.9 / 85.9 | 14.3 / 48.4 | 3627 (45.3%) |  |
| covid_bost_2021 | 33660 (24741) | 67.0 / 94.7 | 66.7 / 94.9 | 93.7 / 99.7 | 66.8 / 95.2 | 13.9 / 53.5 | 4357 (54.5%) |  |
| covid_combat_2022 | 36306 (27824) | 63.6 / 93.8 | 63.0 / 93.8 | 74.0 / 99.6 | 61.8 / 96.8 | 16.1 / 44.0 | 5705 (71.3%) |  |
| covid_dsm_2021 (no FM embeddings yet) | 30000 (21019) | 76.0 / 96.1 | 74.8 / 96.1 | 84.3 / 99.7 | 73.2 / 95.7 | 15.7 / 40.3 | 4852 (60.7%) |  |
| covid_flu_icu_gse178404 | 47901 (47901) | 39.8 / 92.2 | 38.6 / 92.3 | 66.5 / 98.9 | 38.8 / 93.9 | 11.0 / 34.9 | 5261 (65.8%) |  |
| covid_gse165080 | 48869 (30015) | 55.8 / 90.8 | 55.3 / 90.9 | 78.6 / 99.2 | 55.5 / 91.4 | 13.6 / 46.0 | 5904 (73.8%) |  |
| covid_ifn_2021 | 18006 (18000) | 80.7 / 95.0 | 80.1 / 95.1 | 89.2 / 99.8 | 80.6 / 97.4 | 17.2 / 45.2 | 3093 (38.7%) |  |
| covid_ren_2021 | 27131 (24824) | 69.2 / 94.5 | 68.4 / 94.5 | 80.4 / 99.3 | 68.0 / 95.7 | 17.1 / 41.9 | 4738 (59.2%) |  |
| covid_slowikowski_2026 | 29402 (27434) | 64.5 / 97.2 | 64.3 / 97.2 | 75.4 / 99.7 | 64.6 / 97.6 | 14.3 / 44.1 | 4159 (52.0%) |  |
| covid_stephenson_2021 | 24245 (23466) | 71.6 / 94.1 | 71.0 / 94.1 | 81.9 / 99.7 | 71.4 / 96.8 | 17.7 / 42.9 | 4311 (53.9%) |  |
| escc_zhao_2026 (no FM embeddings yet) | 28139 (28092) | 62.9 / 82.8 | 62.7 / 83.0 | 74.9 / 99.6 | 63.0 / 97.0 | 14.5 / 49.5 | 4073 (50.9%) |  |
| ibd_taurus_thomas_2024 | 33075 (29020) | 63.3 / 81.9 | 63.1 / 82.0 | 75.2 / 99.6 | 63.3 / 95.6 | 14.6 / 59.3 | 4463 (55.8%) |  |
| icb_alvarez_breckenridge | 22779 (19732) | 86.3 / 96.5 | 86.2 / 96.6 | 99.9 / 100.0 | 86.4 / 96.6 | 19.2 / 36.4 | 4182 (52.3%) |  |
| icb_bassez | 22779 (18097) | 88.8 / 97.0 | 88.6 / 97.0 | 99.9 / 100.0 | 88.8 / 97.7 | 19.5 / 43.1 | 4182 (52.3%) |  |
| icb_pozniak | 22779 (16130) | 91.5 / 96.4 | 91.4 / 96.5 | 99.9 / 100.0 | 91.0 / 96.1 | 18.1 / 41.4 | 4182 (52.3%) |  |
| icb_yost | 22779 (16115) | 92.2 / 95.3 | 92.1 / 95.4 | 99.8 / 100.0 | 92.3 / 97.5 | 19.5 / 39.6 | 4182 (52.3%) |  |
| icb_yost_r2 (no FM embeddings yet) | 22779 (16446) | 91.8 / 95.5 | 91.7 / 95.5 | 99.8 / 100.0 | 91.9 / 97.5 | 19.6 / 39.9 | 4182 (52.3%) |  |
| imid_jimenez_gracia_2026 | 22826 (22385) | 69.2 / 90.8 | 68.7 / 90.8 | 80.7 / 99.4 | 69.0 / 91.0 | 16.1 / 47.8 | 3646 (45.6%) |  |
| ipf_adams_2020 | 45947 (43431) | 44.5 / 87.4 | 43.4 / 87.3 | 67.1 / 94.9 | 42.5 / 85.3 | 14.7 / 42.1 | 6606 (82.6%) |  |
| lbcl_cheloni_2025 | 36601 (26593) | 63.1 / 96.4 | 62.9 / 96.5 | 74.4 / 99.5 | 63.3 / 96.3 | 13.5 / 40.1 | 4535 (56.7%) |  |
| lbcl_gurevich_shapiro_2025 | 33660 (29573) | 60.3 / 94.3 | 60.0 / 94.4 | 92.1 / 99.5 | 60.2 / 94.3 | 13.2 / 34.6 | 4357 (54.5%) |  |
| luad_kim_2020 | 29634 (28317) | 63.8 / 92.9 | 63.4 / 93.0 | 92.8 / 99.7 | 63.5 / 95.1 | 14.2 / 49.1 | 4135 (51.7%) |  |
| lupus_perez_2022 (no FM embeddings yet) | 30172 (23923) | 72.1 / 92.9 | 70.8 / 92.8 | 81.4 / 99.7 | 69.2 / 92.6 | 16.3 / 49.1 | 4876 (61.0%) |  |
| meso_chin_2025 | 21906 (20701) | 70.7 / 95.5 | 70.4 / 95.6 | 80.4 / 99.3 | 71.0 / 95.9 | 13.9 / 39.6 | 3056 (38.2%) |  |
| mm_bergiers_2025 (no FM embeddings yet) | 26288 (25793) | 64.4 / 88.2 | 64.2 / 88.3 | 76.0 / 99.4 | 64.5 / 96.7 | 14.2 / 47.2 | 3712 (46.4%) |  |
| mm_idecel_gse277937 | 59473 (36852) | 46.7 / 92.5 | 46.2 / 92.5 | 71.5 / 99.5 | 46.2 / 92.3 | 11.5 / 40.7 | 6049 (75.6%) |  |
| mm_zada_2026 (no FM embeddings yet) | 57874 (49012) | 39.9 / 49.2 | 37.5 / 48.6 | 67.3 / 92.8 | 37.6 / 78.0 | 11.0 / 58.9 | 5820 (72.8%) | **<80% of counts: GF V1, GF V2, UCE** |
| nsclc_liu_2025 | 31831 (29325) | 63.0 / 88.9 | 62.8 / 89.0 | 74.7 / 99.5 | 63.2 / 96.4 | 14.5 / 46.7 | 4404 (55.0%) |  |
| nsclc_pbmc_zenodo_24585234 | 28552 (28531) | 60.2 / 96.7 | 59.9 / 96.7 | 72.8 / 99.4 | 60.4 / 96.9 | 13.6 / 39.6 | 3875 (48.4%) |  |
| nsclc_zhang_2024 | 27693 (26726) | 67.4 / 91.1 | 67.2 / 91.2 | 78.1 / 99.5 | 67.6 / 96.5 | 15.2 / 45.5 | 4143 (51.8%) |  |
| sade_feldman_2018 | 55737 (50513) | 38.2 / 86.0 | 37.6 / 86.0 | 84.2 / 96.3 | 37.6 / 85.9 | 10.2 / 19.2 | 5459 (68.2%) |  |
| tb_nathan_2021 | 33569 (25777) | 66.6 / 69.7 | 66.4 / 69.8 | 76.3 / 75.7 | 66.3 / 69.7 | 13.7 / 35.3 | 4469 (55.9%) | **<80% of counts: GF V1, GF V2, scGPT, UCE** |
| tnbc_comino_mendez_2026 | 38584 (31225) | 56.6 / 90.4 | 56.2 / 90.4 | 69.5 / 96.6 | 56.3 / 90.5 | 15.6 / 38.3 | 5793 (72.4%) |  |
| tnbc_yan_2026 | 32354 (30117) | 63.9 / 90.5 | 63.1 / 90.5 | 76.1 / 99.7 | 62.2 / 94.5 | 17.2 / 47.1 | 5442 (68.0%) |  |

Over the 39 cohorts, share of counts mapped (minimum / median / maximum): Geneformer V1 49.2 / 92.9 / 99.8%; Geneformer V2
48.6 / 93.0 / 100.0%; scGPT 75.7 / 99.5 / 100.0%; UCE 69.7 / 95.7 / 99.5%.

### Outliers (under about 80% of counts)

- **`tb_nathan_2021`: Geneformer 69.7 / 69.8%, scGPT 75.7%, UCE 69.7%.** An artefact of the 31 antibody rows (24.0% of counts),
  which no RNA model can or should map. On RNA features only: Geneformer V2 91.8%, scGPT 99.6%, UCE 91.7%. The embeddings are
  not affected (the antibody rows are dropped by every script, and Geneformer's ranking does not depend on the cell total).
  The antibody rows do reach every method that reads the whole matrix; that is a data-preparation question outside this audit.
- **`mm_zada_2026`: Geneformer 49.2 / 48.6%, UCE 78.0%** (no FM embeddings exist for this cohort yet). Plasma cells:
  immunoglobulin genes carry 31% of counts (`IGK*` 12.4%, `IGL*` 10.5%, `IGH*` 8.2%), `MT-RNR2`/`MT-RNR1` 6.5%, ERCC 3.4%.
  Geneformer's vocabulary holds none of these (protein-coding and miRNA genes with a median); UCE holds the immunoglobulin
  genes but not the mitochondrial rRNAs or `MALAT1`. This is the models' vocabulary, not a mapping error; it should be stated
  when this cohort is added.
- **Between 80 and 90% for Geneformer**, same cause (immunoglobulin genes, `MALAT1`, mitochondrial rRNA): `ibd_taurus_thomas_2024`
  82.0%, `escc_zhao_2026` 83.0%, `cd_li_2024` 85.3%, `breast_griffiths_2021` 86.5% (`MALAT1` alone 9.7%, single-nucleus),
  `ipf_adams_2020` 87.3%, `ad_dharshini_2026` 87.6%, `mm_bergiers_2025` 88.3%, `nsclc_liu_2025` 89.0%.
- **scGPT**: the only loss above 5% apart from the two cohorts above is unnamed genes. CELLxGENE files give genes without a
  symbol an `ENSG…` name, which a symbol vocabulary cannot match: `ipf_adams_2020` 5.0% of counts, `ad_dharshini_2026` 3.6%.
  `cd_li_2024` loses 6.5% to two old clone-style names (`RP5-857K21.4` 3.7%, `LINC00486` 2.3%).
- **scVI**: model genes found range from 3,056 (`meso_chin_2025`, 38%) to 7,770 (`ad_dharshini_2026`, 97%).

## 8. Cell subsampling, truncation, dropped cells (measured on the 168 stored files)

- **Cells per sample.** Geneformer, scGPT and UCE embed at most 500 cells per sample, drawn without replacement with
  `np.random.default_rng(0)` in sample order (`geneformer_embed.py:17`, `scgpt_embed.py:29`, `uce_embed.py:30`). Every stored file
  has a per-sample maximum of exactly 500, every sample with 500 cells or fewer is embedded in full, and within a cohort all
  these models embed the identical cells. scVI embeds all cells (up to 12,986 per sample).
- **Two-stage subsampling.** Many cohorts were already capped at 1,000 to 2,000 cells per sample at conversion (seed 0, see
  each `meta.json`), so the 500 are a draw from a draw.
- **Samples.** No sample is without embedded cells in any file. The smallest sample has 13 cells (`covid_combat_2022`).
- **Zero or non-finite embeddings.** None in any file.
- **Stale files.** No embedding is older than its cohort's `counts.npz`. `icb_yost_r2` (which `meta.json` says supersedes
  `icb_yost`) has no embeddings; the stored ones are for `icb_yost`.
- **Truncation.** Geneformer V1 2,048 genes, V2 4,094 genes plus two special tokens (authors' sizes). scGPT 1,199 randomly
  chosen expressed genes. UCE 1,024 draws with replacement. Fine-tuning 1,022 genes.
- **Coverage of the model list.** UCE 33-layer exists for 12 cohorts, Geneformer V1 / V2-316M / CLcancer for 11, scGPT for 30
  (`ad_dharshini_2026` was being embedded during this audit), the rest for 31. An average rank over models with different cohort
  sets is not like for like.

## 9. Checkpoint identity

| Page name (`site/build_data.py:98`) | File loaded | Identity check | Verdict |
|---|---|---|---|
| Geneformer v1 | `raw/geneformer/Geneformer-V1-10M/model.safetensors` (6 layers, 256, input 2,048) + `gc30M` dictionaries | sha256 `a5e33a75…683f14` = LFS oid on `ctheodoris/Geneformer` | verified |
| Geneformer v2 | `raw/geneformer/Geneformer-V2-104M/model.safetensors` (12 layers, 768, input 4,096) + `gc104M` | sha256 `fff5cba2…780e7f` = LFS oid | verified |
| Geneformer v2 large | `raw/geneformer/Geneformer-V2-316M/model.safetensors` (18 layers, 1,152) + `gc104M` | sha256 `965cecce…1246f3` = LFS oid | verified |
| Geneformer v2 cancer | `raw/geneformer/Geneformer-V2-104M_CLcancer/model.safetensors` + `gc104M` | sha256 `82773813…ba4357` = LFS oid | verified |
| scGPT | `raw/scgpt/human/best_model.pt` (205,385,258 bytes), `vocab.json` (60,697 entries), `args.json` | sha256 `6cb5d451…572b922` equals the LFS oid of `perturblab/scgpt-human` on Hugging Face, a third-party mirror. The official Google Drive folder publishes no hash | **could not verify against the official release**; consistent with the mirror |
| UCE | `raw/uce/4layer_model.torch` | md5 `3e2f59d6…cec08f` = figshare record 24320806 | verified |
| UCE 33-layer | `raw/uce33/33l_8ep_1024t_1280.torch` | md5 `eed62d4f…a07707` = figshare record 24320806 | verified |
| scVI (Census) | `raw/scvi_census/model.pt` (355,338,516 bytes) | no published hash. Size and contents (scvi-tools 1.0.4, 8,000 genes, 34,544,157 cells, 6,006 batches) agree with the 2024-02-12 entry recorded in `docs/fm_baselines.md` | **version not independently verified** |

Also verified: `species_chrom.csv`, `species_offsets.pkl`, `protein_embeddings.tar.gz` md5 = figshare.

Naming: the model card says "The current default model in the main directory of the repository is Geneformer-V2-316M", so
"Geneformer v2" alone is ambiguous. Use the checkpoint names: Geneformer V1-10M, V2-104M, V2-316M, V2-104M_CLcancer; scGPT
(whole-human); UCE 4-layer; UCE 33-layer; scVI (Census 2024-02-12).

## 10. Must-fix, in priority order

1. **Inverse log with the wrong base on `sade_feldman_2018`.** Record the base in `data/sade_feldman_2018/meta.json` (for example
   `"log_base": 2`) and invert with it (`2^x - 1`) in `fm/geneformer_embed.py:14`, `fm/geneformer_ft.py:15`, `fm/scvi_embed.py:11`.
   In `fm/uce_embed.py:35` use the back-transformed value inside `log1p` (equivalently, weights proportional to the stored value).
   Re-embed: `sade_feldman_2018` × Geneformer V1-10M, V2-104M, V2-316M, V2-104M_CLcancer, UCE 4-layer, scVI; re-run its Geneformer
   fine-tune. scGPT needs nothing. Decide separately whether scVI on TPM stays in the table at all (section 6).
2. **UCE drops 274 protein-coding genes by letter case.** In `fm/uce_embed.py:26` build the lookup with upper-cased keys
   (`{g.upper(): i for i, g in enumerate(...)}`); indices are unchanged because no two keys collide. Exact repair means
   re-embedding every UCE file (31 cohorts × 4-layer, 12 × 33-layer). The lost genes carry 0.22 to 0.64% of counts, so the
   expected effect is small but was not measured on embeddings: re-embed one small cohort with the 4-layer model first, compare
   by cosine, and if the change is negligible keep the 33-layer files and state the deviation.
3. **Wording that claims more than was done** (no re-embedding):
   - `fm/geneformer_ft.py:2` "The published classification recipe" and the page's "fine-tuned" label: say top two layers, one
     epoch, 1,024 genes, 200 cells per sample, no hyperparameter tuning.
   - Page names: use the checkpoint names of section 9.
   - scVI: say that all cells are embedded while the other models use 500 per sample.
   - `fm/gene_map.py` docstring describes a mapping that `fm/scvi_embed.py` does not use.
4. **Geneformer V2 pooling is not the authors' default.** Strongly recommended before publication rather than a bug: store the
   `<cls>` vector of the same layer as well (`hidden_states[-2][:, 0]`, same forward pass) and report it, or state the choice.
   Needs a re-run of every Geneformer V2 file (31 × V2-104M, 11 × V2-316M, 11 × V2-104M_CLcancer). V1 is unaffected (mean pooling
   is its official mode).

## 11. Deviates-defensible, with wording for the page's limitations

- **Geneformer V2 pooling.** "Geneformer V2 cell embeddings are the mean of the gene-token states of the second-to-last layer
  (the package's `cell` mode); the package default for V2 is the `<cls>` token."
- **Half precision.** "Geneformer was run in half precision; on a sample of cells the embeddings agree with full precision to a
  cosine of 0.9997 or better."
- **Gene identifiers.** "Deposits carry gene symbols; they were mapped to each model's identifiers with the model's own
  dictionary and HGNC previous symbols. Columns that map to the same gene were not summed for Geneformer."
- **Fine-tuning.** "Geneformer fine-tuning is a reduced, untuned recipe (top two layers, one epoch, 1,024 genes, at most 200
  cells per sample); the authors recommend tuning hyperparameters for each task, which was not done."
- **scGPT gene selection.** "scGPT was given all vocabulary genes (a random 1,199 of the expressed ones per cell), without the
  highly-variable-gene selection of the authors' zero-shot tutorial, so that an embedding does not depend on its cohort. The
  whole-human checkpoint was used; the continual-pretrained checkpoint was not."
- **UCE filters and batches.** "UCE was run without the authors' gene and cell filters; the 33-layer model was run in batches
  of 8, not 25. UCE samples genes at random; one seeded draw per cell was used."
- **scVI gene set and cells.** "Between 38% and 97% of the Census scVI model's 8,000 genes are present in a cohort (median
  54%); absent genes are set to zero. scVI embeds every cell; the transformer models embed at most 500 cells per sample."
- **Cell subsampling.** "At most 500 cells per sample were embedded (seeded draw, identical cells for Geneformer, scGPT and
  UCE), in several cohorts after an earlier cap of 1,000 to 2,000 cells per sample."
- **Plate-based cohort.** "Sade-Feldman 2018 is Smart-seq2 data distributed as log2(TPM + 1); the foundation models were
  trained mainly on UMI counts, so this cohort is outside their intended input."
- **Vocabulary.** "Geneformer does not tokenise immunoglobulin genes, mitochondrial rRNA or lncRNA such as MALAT1; in
  plasma-cell-rich or single-nucleus cohorts 12 to 18% of counts fall outside its vocabulary."
- **Unequal cohort sets.** "UCE 33-layer and the additional Geneformer checkpoints were run on 11 to 12 cohorts only."

## 12. Could not verify

- **Numerical equivalence with the authors' packages.** scGPT and UCE are re-implemented in plain PyTorch and compared with the
  authors' code by reading only. No authors' package is installed and none was installed for this audit. Geneformer was checked
  numerically, but against an independent re-tokenisation run through `transformers`, not through the `geneformer` package.
  scVI was not compared with `scvi-tools` output.
- **scGPT checkpoint provenance.** The hash matches a third-party mirror, not a hash published by the authors.
- **scVI checkpoint version.** No published hash; the 2024-02-12 identification rests on file size and internal metadata. The
  definition of the training batch key and the model card were not re-read.
- **Geneformer deprecated-id collapse** (`ENSEMBL_MAPPING_FILE`): not present locally, effect not measured.
- **Effect sizes on the benchmark.** Not measured: the UCE case fix on embeddings, `<cls>` versus mean pooling on prediction,
  scGPT with 3,000 highly variable genes or the continual-pretrained checkpoint, UCE batch 8 versus 25, draw-to-draw variance of
  UCE and scGPT embeddings.
- **Remote source read through excerpts.** The official files were fetched and queried, not read in full; `scgpt/preprocess.py`
  (`binning`) and `data_proc/gene_embeddings.py` (UCE gene matching) were not fetched. The `BertForSequenceClassification`
  pooling used by the official classifier was not re-read.
- **Empty cells in UCE.** Whether any embedded cell has no usable gene (and so a `[CLS, 2]` sentence) was not counted.

## 13. Applied after the audit (2026-12-27, evening)

Sections 1 to 12 are the audit as written and describe the code at commit `0b41195`. This section records what was changed
afterwards and what was measured. Scripts: `runs/log2fix.sh`, `runs/gfcls_lane.sh` (not tracked: `runs/` is ignored),
`tools/fm_emb_compare.py`.

### 13.1 Must-fix 1: the log base (`sade_feldman_2018`)

- The transform is now declared by the cohort, not guessed: `data/sade_feldman_2018/meta.json` has `"matrix": "log2p1_tpm"`
  (written by `prep/sade_feldman_2018.py`). `spr/data.py` defines the kinds (`counts`, `tpm`, `log1p_tpm`, `log2p1_tpm`),
  `matrix_kind(meta)` and `linear_values(X, meta)`; a cohort flagged `normalized` or `logged` without a `"matrix"` key is refused.
  No code checks a cohort name.
- `fm/geneformer_embed.py` and `fm/uce_embed.py` call `linear_values` (so `2^x - 1` here); count cohorts pass through unchanged.
  `fm/scvi_embed.py` refuses a cohort that does not hold counts and writes nothing.
- Embedded again for this cohort: Geneformer V1-10M, V2-104M, V2-316M, V2-104M_CLcancer, UCE 4-layer, and UCE 33-layer
  (which `runs/fm2_lane.sh` had computed with the old code earlier the same evening). The old files are in
  `runs/emb_old/before_log2fix/`. scGPT was not touched (section 6). **The scVI embedding of this cohort was removed and not
  replaced**, and its rows (`scvi_census_mean`, `_ct`, `_ctfc+f`, `~cellmlp`, `mil_abmil@scvi_census`) were removed:
  `sade_feldman_2018` x scVI is no longer in the table.
- Blocks were rebuilt and every row of the cohort that depends on a changed embedding was scored again, including the
  combinations `fm_all+f`, `baselines_all+f`, `ours_v1_fm+f` (which no longer contain scVI blocks for this cohort). The rows as
  they were are in `results/v2_before_log2fix_sade_feldman_2018.csv`.
- Not done: `fm/geneformer_ft.py` still uses `expm1` (the method is dropped; its three rows for this cohort were set aside with
  the others and not recomputed). `spr/samplerep2.py:134` (scITD) used `expm1` for `logged` cohorts; fixed on 2026-12-28 (it now
  inverts the declared transform), the block was rebuilt and the `scitd` row of this cohort scored again: 0.517 before, 0.578 after.
- After the fix the input is still TPM from full-length reads given to models trained mainly on UMI counts (section 11,
  "Plate-based cohort").

AUROC before and after (mean over repeats; same splits):

| Method | Before | After | Change | Repeats |
|---|---|---|---|---|
| `baselines_all+f` | 0.825 | 0.822 | -0.002 | 20 / 20 |
| `fm_all+f` | 0.821 | 0.819 | -0.002 | 20 / 20 |
| `geneformer_v1_ct` | 0.711 | 0.697 | -0.014 | 20 / 20 |
| `geneformer_v1_ctfc+f` | 0.839 | 0.838 | -0.002 | 20 / 20 |
| `geneformer_v1_mean` | 0.848 | 0.761 | -0.087 | 20 / 20 |
| `geneformer_v1~cellmlp` | 0.813 | 0.801 | -0.012 | 10 / 10 |
| `geneformer_v2_ct` | 0.758 | 0.755 | -0.003 | 20 / 20 |
| `geneformer_v2_ctfc+f` | 0.837 | 0.834 | -0.004 | 20 / 20 |
| `geneformer_v2_mean` | 0.775 | 0.772 | -0.003 | 20 / 20 |
| `geneformer_v2big_ct` | 0.796 | 0.794 | -0.002 | 20 / 20 |
| `geneformer_v2big_ctfc+f` | 0.851 | 0.850 | -0.001 | 20 / 20 |
| `geneformer_v2big_mean` | 0.775 | 0.777 | +0.002 | 20 / 20 |
| `geneformer_v2big~cellmlp` | 0.754 | 0.751 | -0.002 | 10 / 10 |
| `geneformer_v2cancer_ct` | 0.727 | 0.722 | -0.005 | 20 / 20 |
| `geneformer_v2cancer_ctfc+f` | 0.824 | 0.824 | -0.000 | 20 / 20 |
| `geneformer_v2cancer_mean` | 0.754 | 0.753 | -0.001 | 20 / 20 |
| `geneformer_v2cancer~cellmlp` | 0.741 | 0.743 | +0.002 | 10 / 10 |
| `geneformer_v2~cellmlp` | 0.769 | 0.767 | -0.002 | 10 / 10 |
| `geneformer_v2~finetune` | 0.798 | not recomputed (method dropped) | | 3 |
| `mil_abmil@geneformer_v2` | 0.793 | pending: `runs/log2fix.sh sade_feldman_2018 mil` | | 10 |
| `mil_abmil@scvi_census` | 0.772 | removed (scVI refuses non-count input) | | 10 |
| `mil_abmil@uce33` | 0.769 | pending: `runs/log2fix.sh sade_feldman_2018 mil` | | 10 |
| `mil_abmil@uce4` | 0.762 | 0.787 | +0.025 | 10 / 10 |
| `mil_max@uce33` | 0.758 | pending: `runs/log2fix.sh sade_feldman_2018 mil` | | 10 |
| `mil_max@uce4` | 0.757 | pending: `runs/log2fix.sh sade_feldman_2018 mil` | | 10 |
| `ours_v1_fm+f` | 0.833 | 0.832 | -0.000 | 20 / 20 |
| `pulsar_all` | 0.814 | 0.810 | -0.004 | 20 / 20 |
| `pulsar_pbmc` | 0.789 | 0.784 | -0.005 | 20 / 20 |
| `scvi_census_ct` | 0.645 | removed (scVI refuses non-count input) | | 20 |
| `scvi_census_ctfc+f` | 0.837 | removed (scVI refuses non-count input) | | 20 |
| `scvi_census_mean` | 0.760 | removed (scVI refuses non-count input) | | 20 |
| `scvi_census~cellmlp` | 0.804 | removed (scVI refuses non-count input) | | 10 |
| `uce33_ct` | 0.744 | 0.761 | +0.016 | 20 / 20 |
| `uce33_ctfc+f` | 0.843 | 0.845 | +0.001 | 20 / 20 |
| `uce33_mean` | 0.759 | 0.761 | +0.002 | 20 / 20 |
| `uce33~cellmlp` | 0.770 | 0.765 | -0.006 | 10 / 10 |
| `uce4_ct` | 0.752 | 0.764 | +0.012 | 20 / 20 |
| `uce4_ctfc+f` | 0.840 | 0.846 | +0.005 | 20 / 20 |
| `uce4_mean` | 0.769 | 0.770 | +0.001 | 20 / 20 |
| `uce4~cellmlp` | 0.772 | 0.775 | +0.002 | 10 / 10 |

Read from `results/v2_before_log2fix_sade_feldman_2018.csv` and `results/v2.csv` on 2026-12-28. The cohort has 48 samples and the
standard deviation over repeats is 0.02 to 0.05 for these rows, so only two changes stand out: `geneformer_v1_mean` falls from
0.848 to 0.761 (the audit measured the largest input change for V1, cosine 0.945 between old and corrected embeddings), and
`mil_abmil@uce4` rises from 0.762 to 0.787. All other recomputed rows move by 0.016 or less. `fm_all+f`, `baselines_all+f` and
`ours_v1_fm+f` also differ from before by no longer containing the scVI blocks. The PULSAR rows were recomputed by
`runs/pulsar_lane.sh` from the new UCE 33-layer embedding. The bag-network rows marked pending take about 100 minutes each for
this cohort on the shared cores and are scored by `runs/log2fix.sh sade_feldman_2018 mil` after the first rows of the `<cls>` lane.

### 13.2 Must-fix 2: UCE letter case, measured; production path unchanged

Measured on `icb_pozniak` (the smallest UCE file: 6,370 embedded cells, 23 samples), 4-layer model, into
`runs/ucefix_check/` (nothing in `runs/emb` was touched), compared with the stored `runs/emb/icb_pozniak_uce4.npz` by
`tools/fm_emb_compare.py`. The fix (`fm/uce_embed.py --upper-pe-keys`) raises the usable genes from 17,240 to 17,445 (+205).
UCE draws 1,024 genes at random per cell, and a longer gene list changes every draw, so the comparison with the stored file
mixes the effect of the fix with a new random draw. A control was therefore run: the unchanged code with another sampling
seed (`--seed 2`).

| Compared with the stored embedding | Per-cell cosine: median | 5th percentile | minimum | Sample-mean cosine: median | minimum | Shift of a sample mean / median distance between samples: median | maximum |
|---|---|---|---|---|---|---|---|
| case fix (`--upper-pe-keys`, seed 1) | 0.9219 | 0.8361 | 0.5979 | 0.99944 | 0.99720 | 0.067 | 0.154 |
| no fix, other seed (`--seed 2`) | 0.9191 | 0.8359 | 0.5707 | 0.99958 | 0.99804 | 0.058 | 0.123 |

- The pre-set criterion for calling the change negligible (median per-cell cosine of at least 0.995) is **not met: 0.922**.
- The same holds for a re-run that changes nothing but the random seed (0.919). At the level of single cells the case fix is not
  distinguishable from UCE's own sampling variation; a single-cell UCE embedding is reproducible only to a cosine of about 0.92
  from one draw to the next (this also answers "draw-to-draw variance of UCE", listed as unmeasured in section 12, for one
  cohort and the 4-layer model).
- Per-sample means, which the `_mean` rows use, agree to a cosine of 0.9994 (fix) and 0.9996 (other seed); the fix moves a
  sample mean by 6.7% of the median distance between two samples (other seed: 5.8%), at most 15.4% (12.3%).
- Not measured: the 33-layer model, any other cohort, and the effect on AUROC.

Decision: **no stored UCE embedding was recomputed and the default code path is unchanged**, so all UCE files (4-layer and
33-layer) are computed the same way. The official matching is available as `--upper-pe-keys` (off by default; files made with
and without it must not be mixed). Known limitation to state: "UCE gene matching is case-sensitive in our implementation and
drops 205 to 272 protein-coding genes per cohort that the official code keeps (0.22 to 0.64% of counts). On one cohort the
resulting change in the cell embeddings was no larger than the change from re-drawing UCE's random gene sample." Whether to
re-embed all UCE files with the fix is left to the owner; the measurement does not show that it would matter, and it does not
prove that it would not.

### 13.3 Must-fix 4: Geneformer V2 `<cls>` embeddings as an additional tag

- `fm/geneformer_embed.py <cohort> v2 500 --cls` also writes `runs/emb/<cohort>_geneformer_v2cls.npz`: `hidden_states[-2][:, 0]`
  of the same forward pass, same cells (`idx` is asserted equal to the stored mean-pooled file, which is not rewritten).
- Layer, checked against the authors' source on 2026-12-27 (`geneformer/emb_extractor.py`; the fetch tool returns excerpts
  without line numbers, so functions are named): `EmbExtractor.__init__` has `emb_mode="cls"` and `emb_layer=-1`
  ("-1: 2nd to last layer"); `extract_embs` sets `layer_to_quant = pu.quant_layers(model) + self.emb_layer`; in `get_embs`,
  `embs_i = outputs.hidden_states[layer_to_quant]` is taken before the mode branches and the `cls` branch is
  `cls_embs = embs_i[:, 0, :]`. `quant_layers` returns the number of transformer layers, so for the 12-layer V2-104M this is
  `hidden_states[11]` of 13, i.e. `hidden_states[-2]`. This agrees with the audit's statement in section 1 and must-fix 4.
- Tag `geneformer_v2cls` (V2-104M only). `bench.py` needs no change: `_mean`, `_ct`, `_ctfc+f` come from the block file
  `runs/blocks/<cohort>.extra_fm_geneformer_v2cls.npz` written by `fm_extra.py`, and `~cellmlp` and `mil_abmil@` read the
  embedding file by tag. The tag is not in `bench.py`'s `FM` tuple, so `fm_all`, `baselines_all` and `ours_v1_fm` are unchanged
  and no existing row changes.
- Not verified numerically against the `geneformer` package (not installed, section 12) nor against a float32 recomputation.

`runs/gfcls_lane.sh` computes the `<cls>` file for every cohort that has `geneformer_v2`, smallest first, and scores
`geneformer_v2cls_mean`, `_ct`, `_ctfc+f`, `~cellmlp` and `mil_abmil@geneformer_v2cls`. State on 2026-12-28, 05:12: five cohorts
scored, the lane continues (log `runs/gfcls_lane.log`). Mean AUROC over repeats, mean-pooled (existing rows) / `<cls>` (new rows):

| Cohort | `_mean` mean-pooled / `<cls>` | `_ct` mean-pooled / `<cls>` | `_ctfc+f` mean-pooled / `<cls>` | `~cellmlp` mean-pooled / `<cls>` | `mil_abmil@` mean-pooled / `<cls>` |
|---|---|---|---|---|---|
| `icb_pozniak` | 0.720 / 0.558 | 0.720 / 0.558 | 0.732 / 0.562 | 0.698 / 0.728 | 0.706 / 0.580 |
| `icb_alvarez_breckenridge` | 0.359 / 0.410 | 0.470 / 0.480 | 0.501 / 0.558 | 0.632 / 0.695 | 0.420 / 0.532 |
| `covid_bost_2021` | 0.675 / 0.693 | 0.327 / 0.359 | 0.303 / 0.303 | 0.525 / 0.502 | 0.642 / 0.634 |
| `tnbc_comino_mendez_2026` | 0.477 / 0.461 | 0.557 / 0.594 | 0.493 / 0.516 | 0.382 / 0.401 | 0.566 / 0.554 |
| `aml_gse279904` | 0.841 / 0.840 | 0.569 / 0.545 | 0.648 / 0.636 | 0.847 / 0.856 | 0.823 / 0.852 |

- Over these five cohorts (20 to 23 samples each; standard deviation over repeats 0.03 to 0.13 per row) neither pooling is
  consistently better: average AUROC mean-pooled / `<cls>` is 0.614 / 0.592 for `_mean`, 0.529 / 0.507 for `_ct`, 0.536 / 0.515
  for `_ctfc+f`, 0.617 / 0.636 for `~cellmlp` and 0.631 / 0.630 for `mil_abmil@`; `<cls>` is higher in 2, 3, 2, 4 and 2 of the 5.
  The largest single difference is `icb_pozniak` (`_mean` 0.720 / 0.558). Five small cohorts do not settle the question.
- Consistency of the pass that produced the `<cls>` vectors with the stored mean-pooled file (cosine per cell between the
  recomputed and the stored mean): median 1.0000 in four cohorts and 0.9999 in one; minimum 0.991 to 1.000.
- Plausibility: in the first 8 cells of `icb_pozniak` the stored `<cls>` and mean-pooled vectors have cosine -0.39 to -0.57
  (all cells: median -0.57), as the audit's independent float32 recomputation found for the same layer (section 1, "about -0.5").
- For `sade_feldman_2018` the `<cls>` file was written in the same pass as the corrected mean-pooled file (13.1).
- For the page (`site/build_data.py`, not edited here), the tag needs one entry in `FM` and one in `FMMORE`, for example
  `'geneformer_v2cls': 'Geneformer V2-104M (CLS token)'` and `'Geneformer V2-104M (CLS token)': 'The same frozen Geneformer
  V2-104M pass; the cell embedding is the <cls> token of the second-to-last layer, the package default for V2, where the
  other Geneformer rows use the mean of the gene tokens. At most 500 cells per sample.'`

### 13.4 Must-fix 3: wording in the code

`fm/geneformer_ft.py` no longer calls itself the published classification recipe; `fm/gene_map.py` says that no embedding
script reads its table. The page wording (`site/`) is not part of this change.

### 13.5 Non-RNA features in count matrices (found by the audit, verified, NOT fixed)

Verified on 2026-12-27 from `data/<cohort>/genes.txt` and `counts.npz`. The cohort format has no feature-type column, so the
check is by name: all 39 cohorts were scanned for antibody (`*_protein`, ADT, TotalSeq, isotype), hashtag (HTO), ERCC / SIRV
spike-in, reporter and guide names, and for marker-style names (CD3, CD45RO, HLA-DR, TCRab, ...) that are not HGNC symbols.
Two cohorts have such rows; a tag stored under a plain gene symbol would not be found this way.

| Cohort | Rows | Share of all counts | Per-cell share (median; 5th to 95th percentile) | Where |
|---|---|---|---|---|
| `tb_nathan_2021` | 31 CITE-seq antibody rows, names ending `_protein` (30 markers and `MouseIgG_protein`) | 24.0% | 22.9%; 10.6% to 45.3%; every one of the 353,864 cells has antibody counts | the last 31 rows of `genes.txt` (positions 33,538 to 33,568, 0-based) |
| `mm_zada_2026` | 92 ERCC spike-in rows (`ERCC-00002` ...) | 3.4% | 0%; 0% to 15.2%; 20,080 of 50,899 cells have ERCC counts | positions 27,592 to 27,683 |

`tb_nathan_2021`, largest rows: `CD48/SLAMF2_protein` 4.1% of all counts, `CD3_protein` 4.1%, `CD4_protein` 3.7%, `CD5_protein`
2.8%, `CD45RO_protein` 1.9%, `CD27_protein` 1.1%. 14 of the 50 features with the most counts are antibody rows.

What the antibody rows reach in `tb_nathan_2021`:

- **`runs/prep/tb_nathan_2021.npz`** (`spr/core.py`): the library size that every cell is divided by includes the antibody
  counts, so each RNA value is scaled by a cell-specific factor; the antibody rows are candidates for the 2,000 variable genes,
  hence for the principal components, the cell states and everything pooled from them.
- **`runs/blocks/tb_nathan_2021.npz`** and `.extra_gene`, `.extra_samplerep2`, `.extra_tail`: pseudobulk, PCA, composition of
  data-derived states, `ours_*`, the gene table. All 31 antibody rows are among the 10,372 columns of the stored gene table
  (`gene_names`), so they are candidates for `best_gene`, `best10_genes`, `ours_v3` and the other in-fold selections.
- **Bag networks** (`mil_*`, `sc_*`, `pca~cellmlp`): they read the principal components of `runs/prep`.
- **`results/v2.csv`**: every row of the cohort that reads expression values. On 2026-12-27 the cohort had 72 methods; all
  are affected except `composition` (proportions of the authors' cell types) and `geneformer_v2~finetune`. The mixed rows
  `baselines_all+f` and `ours_v1_fm+f` will be affected when they are scored.
- **Not affected: `runs/emb/tb_nathan_2021_<model>.npz`** and the rows computed only from them (`<tag>_mean`, `<tag>~cellmlp`,
  `mil_*@<tag>`, `fm_all+f`; `<tag>_ct` and `_ctfc+f` use the authors' cell types and their proportions). No model vocabulary contains the antibody
  names; Geneformer's ranking does not depend on the cell total, scGPT bins the mapped genes per cell, UCE samples among the
  mapped genes, scVI takes `log1p` of the raw counts of its own genes (section 7, "Outliers").
- The direction of the effect on any row was not measured. The antibody panel is real biology of the same cells, so the rows
  are not noise, but they are not RNA and the page describes the input as scRNA-seq.

`mm_zada_2026`: the same paths, with 3.4% of counts. ERCC rows are also not in any model vocabulary (section 7).

Recommended procedure (not run: the cohort is large and lanes were scoring it):

1. Drop the rows at conversion: in `prep/tb_nathan_2021.py` skip features whose name ends in `_protein` (the deposit's own
   suffix; converter code is where a deposit's conventions belong), in `prep/mm_zada_2026.py` skip `ERCC-` rows, and record
   the number dropped in `meta.json`. The stored matrix can be cut without re-reading the raw table because the rows are
   contiguous; the cells and their order do not change, so the cell draw of the foundation-model scripts and the stored
   embeddings stay valid.
2. Rebuild `runs/prep` (`prep_cache.py`), `runs/blocks` (`build_blocks.py`), and the extra blocks (`gene_extra.py`,
   `samplerep2_extra.py`, `tail_extra.py`, and `ctgene_extra.py`, `hvg_cells.py`, `embed_extra.py` where they were run).
3. Set aside every affected row of the cohort in `results/v2.csv` (and `results/oof/`) under the lock, as
   `runs/reembed.sh` does, and score them again; then `baselines_all+f` and `ours_v1_fm+f`.

Cost for `tb_nathan_2021`, from the logs of the first run: block building 481 s, gene blocks 85 s, `samplerep2_extra.py`
1,788 s (569 + 575 + 644), plus the bag cache; scoring, 54 logged method lines sum to 21,427 s (6.0 h, `mil_acmil` alone
8,827 s), and a further bag-network batch for this cohort had been running for more than 6 h on 2026-12-27 without finishing.
So: under an hour of rebuilding and well over 12 hours of scoring on one pair of E-cores. `mm_zada_2026` is small (50,899
cells) and can be redone in the same pass.
