# Design Notes

Engineering and dataset verification notes logged during implementation.

## Model Registry (Verified via HF Hub API, Phase 0)
- Primary: `Qwen/Qwen2.5-0.5B` (`Apache-2.0`, ungated, 24 layers, `hidden_size=896`, `tie_word_embeddings=true`, `vocab_size=151936`, 151,643 base vocab tokens `0..151642`, 22 special `added_tokens` `151643..151664`).
- Secondary: `Qwen/Qwen2.5-1.5B` (`Apache-2.0`, ungated, 28 layers, `hidden_size=1536`).
- Tiny offline test model: `local/tiny-gpt2` (4-layer random `GPT2LMHeadModel`, `hidden_size=32`, 290-token local ByteLevel BPE).

## Compute & Hardware Constraints
- Local Windows machine: CPU-only, ~2.2 GB free RAM. All real GPU training and model evaluation run on free Colab/Kaggle T4 GPUs (15-16 GB VRAM).
- Fixed token/step budgets are small and explicitly stated as a limitation in `FINAL_STATUS.md`.

## Datasets, Licences & Splits
| Role | Dataset / HF ID | Licence | Gated | Splits Used | Notes |
|---|---|---|---|---|---|
| Monolingual LM & BPE | `wikimedia/wikipedia` (`20231101.{hi,te,ta,en}`) | `CC-BY-SA-3.0` / `GFDL` | No | `train` (char-budgeted), `dev` (200 paras/lang BPC), `test` (200 paras/lang post-freeze) | Streamed, NFKC + Indic normalized, filtered against FLORES & task overlap |
| 4-way parallel (`en, hi, te, ta`) | `google/IndicGenBench_flores_in` | `CC-BY-SA-4.0` | No | `dev` (997 -> `dev_tune=500`, `dev_pivot=497`, seed=42), `devtest` (1,012 post-freeze only) | Verified 0 overlap across `dev_tune`/`dev_pivot` in all 4 languages |
| NLI (`en`) | `facebook/xnli` (`en`) | Research (MNLI/XNLI) | No | `train` (1,500), `validation` -> `dev` (300), `test` (500 post-freeze) | Verbalizers: `entailment`, `neutral`, `contradiction` |
| NLI (`hi, te, ta`) | `Divyanshu/indicxnli` (`forward`) | `CC0-1.0` | No | `train` (1,500/lang), `dev` (300/lang), `test` (500/lang post-freeze) | **Translated data**: `IndicTrans` logged in `meta["translation_source"]` |
| QA (`en` train) | `rajpurkar/squad` (`plain_text`) | `CC-BY-SA-4.0` | No | `train` (1,200, XQuAD-dev contexts filtered out) | Disjoint from XQuAD dev |
| QA (`en, hi, te, ta`) | `google/IndicGenBench_xquad_in` | `CC-BY-SA-4.0` | No | `train` (103/lang), `dev` (111/lang), `test` (300/lang subsample of 1,190 post-freeze) | Translated Indic splits flagged in `meta` |
| Summarization (`en, hi, te, ta`) | `csebuetnlp/xlsum` (`refs/convert/parquet`) | `CC-BY-NC-SA-4.0` | No | `train` (400/lang), `validation` -> `dev` (150/lang), `test` (200/lang post-freeze) | Evaluated with chrF++ (character-level) + ROUGE-L F1 |

## Baseline Tokenizer Fertility & Difficulty Check
Measured on **FLORES `dev_tune` (500 4-way parallel sentences)** with baseline `Qwen/Qwen2.5-0.5B` tokenizer (`devtest` NOT touched):

| Language | Fertility (tok/word) | Tokens / Sent | Bytes / Token | Chars / Token | Parity vs `en` |
|---|---:|---:|---:|---:|---:|
| `en` | 1.256 | 26.10 | 4.77 | 4.76 | 1.00x |
| `hi` | 4.767 | 116.32 | 2.77 | 1.08 | 3.79x |
| `te` | 11.351 | 184.72 | 1.83 | 0.69 | 9.03x |
| `ta` | 9.966 | 159.88 | 2.49 | 0.91 | 7.93x |

- `max_parity_ratio`: **9.034x** (`te` worst, followed closely by `ta` at `7.93x`, `hi` at `3.79x`).
- `check_difficulty`: **PASS (no warnings)** — all three Indic languages are far above the `2.0` fertility threshold.
- Baseline model task-accuracy difficulty check runs on T4 GPU in Stage A Cell 4 (`notebooks/stageA_colab.ipynb`) because local hardware has no GPU and ~2.2 GB free RAM.

## Phase 2 Real Intrinsic Tokenizer Results (`Qwen/Qwen2.5-0.5B`, FLORES `dev`, `devtest` Untouched)
Selected on `dev_tune` via `min max_parity_ratio` with marginal gain threshold `>= 0.08/1k` tokens (`results/phase2_intrinsic/selected_extension_patch.json`):
- **Selected rule & budget**: `fertility_balanced`, **8,000 added tokens** (`600 hi / 4,000 te / 3,400 ta`; `upgrade_indic_marks=true`).
- **`dev_tune` (500 sents)**: `en=1.2565`, `hi=4.7669 -> 2.3629` (`1.88x`, `-50.4%` tok/sent), `te=11.3509 -> 2.4432` (`1.94x`, `-78.5%` tok/sent), `ta=9.9663 -> 2.4355` (`1.94x`, `-75.6%` tok/sent), `max_parity=9.0339x -> 1.9445x`.
- **Unseen `dev_eval` (497 sents)**: `en=1.2519`, `hi=2.3473` (`1.87x`), `te=2.4100` (`1.93x`), `ta=2.4440` (`1.95x`), `max_parity=8.9908x -> 1.9522x`.
- Beats `equal` (`2.1055x` `dev_tune`, `2.0846x` `dev_eval`) and `corpus_proportional` (`2.1056x` `dev_tune`, `2.0847x` `dev_eval`) on worst-language parity at 8,000 tokens.
