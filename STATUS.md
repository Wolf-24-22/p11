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

## 2027-01-01 — Phase 7: Stage A DEV Analysis, Audit Ingestion & Protocol FREEZE [PASS — FROZEN]
- Ingested verified Stage A Colab T4 DEV bundle (`git_hash=7ac6294d7bb6`, 39 files SHA-256 verified, `contains_test_split=False`, `h4_alerts=[]`) into `results/dev/`.
- Converted all 6 completed blind rating workbooks (`blind_{gen_eval,label_check}_{hi,te,ta} (1).xlsx`, 100 gen rows/lang + 30 label rows/lang, 0 blanks) to UTF-8 CSVs and scored them into `results/stageA_human_eval_summary.json` with explicit provenance `gemini_sheets_two_pass_llm_judge` (`is_human_native_speaker: false`).
- Key real Stage A DEV findings: English retention **PASSED** (`triggers_h4_collapse=false`); T4 effective context `hi 1.89x`, `te 4.27x`, `ta 3.75x`; D3 interaction `winner_changed=true` (`pivot_guided` `0.2495` on `original` -> `ties_dare` `0.2365` on `extended`, `ties_dare` interaction `+0.0135`, `p_boot=0.006`); honest mixed finding noted on single-seed extended D2 ablation (`uniform_gamma0 0.1867`, `shuffled_pivot 0.1869`, `pivot_guided 0.1746`).
- Real two-pass Gemini LLM-judge audit agreement: pooled fluency weighted kappa `0.9188` / Spearman `0.9027`, adequacy weighted kappa `0.9289` / Spearman `0.9487`; label-check accuracy `hi=0.7333`, `te=0.8667`, `ta=0.9000` (exact agreement `1.00`; note single-model inflation risk). Unblinded top means mirror D3 (`original__pivot_guided` #1 fluency `1.74/1.43`; `extended__ties_dare` #1 adequacy `1.60/1.61`).
- Froze `docs/PROTOCOL.md` (`STATUS: FROZEN`, pure LF enforced by `.gitattributes`) and recorded its SHA-256 in `results/protocol_freeze.json`.

## 2027-01-01 — Phase 8: Stage B One-Shot TEST Pipeline & Colab Notebook Ready [PASS — STOPPED AT H2 STAGE B]
- Upgraded `eval/run_test.py` to run the full frozen `2 x 7` factorial, held-out FLORES `devtest` parity & efficiency, `lm_test` BPC, English retention, D2 controls (`uniform_gamma0`, `shuffled_pivot`), D3 interaction, 8 TEST tables (CSV+MD), and 3 TEST figures (PNG) with zero re-tuning (`frozen_pivot_hparams` loaded from `results/protocol_freeze.json`, pivot similarity strictly on `dev_pivot`), T4-safe fp16 CPU deltas + lazy one-method-at-a-time merging, per-arm Drive checkpoints, and safe incomplete-run resume.
- Added `eval/stage_b.py` + `tests/test_stage_b.py` (compact `< 50 MB` SHA-256 packager/ingestor enforcing `protocol_sha256` match, clean `git_hash`, and mirroring `test_eval_lock.json`).
- Updated `tests/test_run_test.py`, `notebooks/stageB_colab.ipynb` (5 resumable Colab cells), and `NEEDS_HUMAN.md`.
- **Status: STOPPED at HUMAN-NEEDED trigger H2 (one-shot GPU Stage B TEST run on Colab T4 High-RAM). Local `results/test_eval_lock.json` does NOT exist.**

## 2027-01-02 — Phase 8 (Resume): Stage B One-Shot TEST Bundle Ingest [PASS]
- Verified & ingested `stageB_bundle.tar.gz` (`0.131 MB`, `21` files, `git_hash=f537b9be4c6f`, `protocol_sha256=07f30387349c2537f359cdb6d7ee133f87f3d3b33efa758161c0b95466b36613`) into `results/test/` and mirrored `results/test_eval_lock.json` (`completed=true`).
- Key held-out one-shot TEST results:
  - D1 FLORES `devtest` (1,012 sents): `max_parity 9.0408x -> 1.9574x`, `indic_fertility_std 2.8717 -> 0.0468` (`en 1.2621` unchanged).
  - Tesla T4 efficiency (`devtest`): effective context `hi 1.96x`, `te 4.19x`, `ta 3.86x`; latency speedups `hi 1.44x`, `te 2.45x`, `ta 2.34x`.
  - D3 interaction: `winner_changed=true` (`original: stacking 0.2237 -> extended: ties_dare 0.2225`, `spearman_rho=0.6429`, `kendall_tau=0.5238`); 5/6 methods show significant positive interaction (`ties_dare +0.0165 p=0.000`, `task_arithmetic +0.0126 p=0.000`, `averaging +0.0142 p=0.002`, `indic_only +0.0177 p=0.015`, `pivot_guided +0.0094 p=0.033`).
  - LM BPC (`lm_test`): `te` improved (`3.0112 -> 2.9000`); `en 0.9141 -> 0.9470`, `hi 2.0524 -> 2.3854`, `ta 2.2444 -> 2.4008`.
  - English retention: `triggers_h4_collapse=false`; `te` passed strict retention, `hi` (`-4.0 pp` NLI) and `ta` (`-2.2 pp` NLI) slightly exceeded the strict `2.0 pp` drop limit while QA F1 jumped (`0.5323 -> 0.6986–0.7060`).
  - D2 controls (seed 0, extended): `pivot_guided 0.1588`, `uniform_gamma0 0.1650`, `shuffled_pivot 0.1659` (honest mixed/null finding reported transparently).

## 2027-01-02 — Phase 9: Final Analysis, Offline Demo & Documentation [PASS — FINISHED]
- Upgraded & executed all 9 code cells of `notebooks/analysis.ipynb` reading strictly from `results/` (9 PNG figures embedded, protocol-hash assertions passing, `nbformat.validate` OK).
- Refreshed `demo/app.py` (offline Streamlit 1.69 comparator with Held-out TEST / DEV toggle, `alt=` accessibility, zero `use_container_width`).
- Finalized `README.md`, `FINAL_STATUS.md`, `NEEDS_HUMAN.md`, and `STATUS.md`; kept `docs/RELATED_WORK.md` strictly as a student TODO stub.
