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
*(Populated and verified during Phase 1.)*

## Baseline Tokenizer Fertility & Difficulty Check
*(Populated during Phase 1 on `flores_dev_tune` only; baseline model task accuracy runs on T4 in Stage A Cell 3.)*
