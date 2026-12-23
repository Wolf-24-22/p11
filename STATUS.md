# Project Status Log

Chronological phase log (updated after each phase gate passes).

<!-- Entries appended below -->

## 2026-12-24 — Phase 0: Setup & Reproducibility Foundation [PASS]
- Initialized git repository on `main` and Python 3.11.15 `.venv` via `uv` (`UV_LINK_MODE=copy`) with CPU-only PyTorch `2.16.0+cpu`, `transformers==5.27.1`, `tokenizers==0.23.3`, `peft==0.22.0`, `streamlit==1.69.0`, and all project dependencies.
- Created directory layout, `.gitignore`, `pytest.ini`, `config/{models,tiny,full}.yaml`, docs stubs (`docs/RELATED_WORK.md` strictly TODO rows), and `eval/repro.py`.
- Gate: `.venv\Scripts\pytest.exe -q` passed (Phase 0 tests in `tests/test_repro.py`); repo clean.


## 2026-12-24 — Phase 1: Data, Indic Normalization, Leakage Guards & Metrics [PASS]
- Implemented `data/{normalize,splits,parallel,corpora,tasks}.py`, `tokenizer/metrics.py`, `eval/lm_bpc.py` (BPC/BPB only, never token perplexity), and full offline unit tests.
- Verified real ungated FLORES `dev` (`google/IndicGenBench_flores_in`, 997 4-way sentences -> disjoint `dev_tune=500`, `dev_pivot=497`; `devtest` untouched) and measured real baseline `Qwen/Qwen2.5-0.5B` fertility on `dev_tune`: `en=1.256` (1.00x), `hi=4.767` (3.79x), `te=11.351` (9.03x), `ta=9.966` (7.93x). Difficulty check passed with zero warnings.
- Logged all dataset licences, translation sources, and split details in `docs/DESIGN_NOTES.md`.
- Gate: `.venv\Scripts\pytest.exe -q` -> 23 passed.


## 2026-12-24 — Phase 2: Continued BPE Extension & D1 Fertility-Balanced Allocation [PASS]
- Fixed double-ByteLevel pre-tokenization bug in `tokenizer/train_bpe.py` (normalize once, pre-tokenize once, segment directly with `model.tokenize()`) and tightened `tests/test_balance.py` assertion.
- Executed real CPU Phase 2 (`python -m tokenizer.balance --config config/full.yaml` on `Qwen/Qwen2.5-0.5B` + streamed Wikipedia + FLORES `dev`; `devtest` untouched).
- Selected on `dev_tune`: **`fertility_balanced`, 8,000 added tokens** (`600 hi / 4,000 te / 3,400 ta`; `results/phase2_intrinsic/selected_extension_patch.json`, 513 KB).
- Real observed results (`dev_tune` 500 sents): `en=1.2565`; `hi=4.7669 -> 2.3629` (`-50.4%` tok/sent); `te=11.3509 -> 2.4432` (`-78.5%` tok/sent); `ta=9.9663 -> 2.4355` (`-75.6%` tok/sent); `max_parity=9.0339x -> 1.9445x` (beating `equal` `2.1055x` and `corpus_proportional` `2.1056x`).
- Confirmed on unseen `dev_eval` (497 sents): `max_parity=8.9908x -> 1.9522x`.

## 2026-12-24 — Phase 3: Embedding Initialisation & Resumable Warmup / LoRA LM [PASS]
- Implemented `tokenizer/embed_init.py` (`subword_mean` and `random` control; original rows verified bit-for-bit unchanged), `train/warmup.py` (frozen backbone, gradient-masked new rows, `weight_decay=0.0` fix, compact resumable checkpoints), and `train/lora_lm.py` (configurable `english_share`, resumable checkpoints, DEV BPC evaluation).
- Offline tests pass on `tiny_gpt2`.

## 2026-12-24 — Phase 4: Task Adapters & D2 Pivot-Guided Merging [PASS]
- Implemented `train/task_adapters.py` (masked prompt loss, translation-source logging), `merge/methods.py` (`zero_shot_en`, `indic_only`, MAD-X `stacking`, `averaging`, `task_arithmetic`, `ties_dare`, bit-for-bit `apply_merged_deltas` restoration, SVD factorization), `merge/pivot_sim.py` (`linear_cka`, `mean_cosine`, true-derangement `shuffled_pivot` control), and `merge/pivot_guided.py` (D2 layer-wise weighting + exact `gamma=0` uniform ablation + DEV tuning).
- Offline tests pass on `tiny_gpt2`.

## 2026-12-24 — Phase 5: Full 2x7 Factorial Evaluation Protocol, Stats, Audit & One-Shot Test Guards [PASS]
- Implemented `eval/{tasks_eval,retention,efficiency,stats,audit_tool,run_dev,run_test}.py` with chrF++ + ROUGE-L, bootstrap CIs, paired bootstrap/Wilcoxon, D3 interaction analysis, blind dual-rater export/scorer, resumable per-seed DEV runner, and all 5 one-shot TEST freeze guards.
- Switched `_greedy_generate_text` to `model.generate()` to eliminate deprecated `past_key_values` warning overhead.
- Gate: fresh `results_smoke/dev/` verified with all 16 table files (8 CSV + 8 MD stamped `SMOKE - NOT RESULTS`), all 6 PNG figures, and blind audit CSV sheets.

## 2026-12-24 — Phase 6: Stage A Notebook, Bundle Ingestor, Offline Demo & H2+H3 Handoff [PASS — STOPPED AT H2 + H3]
- Implemented `eval/stage_a.py` (compact `<50 MB` SHA-256 bundle packager & verifying ingestor), `demo/app.py` (offline Streamlit tokenizer comparator + Phase 2 curves; verified headless via `AppTest`), `notebooks/{stageA_colab,stageB_colab,analysis}.ipynb` (nbformat + AST validated), updated `README.md`, and wrote `NEEDS_HUMAN.md`.
- Gate: `.venv\Scripts\pytest.exe -q` -> **56 passed, 0 failed in 82.64s**.
- **Status: STOPPED at HUMAN-NEEDED triggers H2 (GPU Stage A on free Colab/Kaggle T4) and H3 (two-rater blind native-speaker evaluation sheets).**
