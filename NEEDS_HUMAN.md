# NEEDS HUMAN — H2 (GPU Stage A) + H3 (Native-Speaker Blind Evaluation)

> [!IMPORTANT]
> Phases 0–6 are complete locally (including the **real CPU Phase 2** tokenizer extension and D1 fertility-balanced intrinsic results in `results/phase2_intrinsic/`).
> Two human-operated gates are now required before Phase 7 (DEV analysis & protocol freeze) and Phase 8 (one-shot TEST):
> - **H2**: Run **GPU Stage A** (`train` and `dev` ONLY) on a free Colab or Kaggle **T4 GPU** using `notebooks/stageA_colab.ipynb`.
> - **H3**: Complete the **two-native-speaker blind evaluation** sheets exported by Stage A for **Hindi (`hi`)**, **Telugu (`te`)**, and **Tamil (`ta`)**.

---

## Why Stopping Here
1. Local Windows machine has **no usable GPU** and **~2.2 GB free RAM** — training 3-seed LoRA adapters, embedding warmups, and D2/D3 evaluations on `Qwen/Qwen2.5-0.5B` requires a T4 GPU (H2).
2. The project protocol requires human fluency/adequacy scoring (`1–5`) on `100` blinded generation outputs per language and verification of `50` automatic task labels per language by **two native speakers** (H3).
3. Held-out `flores_devtest`, task `test` splits, and `lm_test` remain **strictly untouched** until after H2 + H3 return and Phase 7 freezes `docs/PROTOCOL.md`.

---

## Exact Real Phase 2 Results Already Verified & Ready for Stage A
From `results/phase2_intrinsic/fertility_curve_dev.csv` (`Qwen/Qwen2.5-0.5B`, FLORES `dev_tune=500`, unseen `dev_eval=497`; `devtest` untouched):

| Strategy | Added | Split | `en` fert | `hi` fert | `te` fert | `ta` fert | Max Parity | Allocation (`hi/te/ta`) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `baseline` | 0 | `dev_tune` | 1.256 | 4.767 | 11.351 | 9.966 | 9.034x | `0 / 0 / 0` |
| `equal` | 8,000 | `dev_tune` | 1.256 | 1.781 | 2.645 | 2.551 | 2.106x | `2667 / 2667 / 2666` |
| `fertility_balanced` **(selected)** | **8,000** | `dev_tune` | 1.256 | **2.363** | **2.443** | **2.436** | **1.945x** | **`600 / 4000 / 3400`** |
| `fertility_balanced` **(selected)** | **8,000** | `dev_eval` | 1.252 | **2.347** | **2.410** | **2.444** | **1.952x** | **`600 / 4000 / 3400`** |

- Telugu tokens/sentence dropped from **184.72 → 39.76** (`-78.5%`), Tamil from **159.88 → 39.07** (`-75.6%`), and Hindi from **116.32 → 57.66** (`-50.4%`) on `dev_tune`.
- At 8,000 added tokens, `fertility_balanced` brings all three Indic languages to near-identical fertility (`2.36–2.44` tokens/word) and lowers worst-language parity ratio from `9.034x` → **`1.945x`** (beating `equal`'s `2.106x` and `corpus_proportional`'s `2.106x`).

---

## Step-by-Step Instructions

### Part 1 — H2: Run GPU Stage A on Free Colab or Kaggle T4
1. Push this clean git repository (`main` branch, including `results/phase2_intrinsic/selected_extension_patch.json`) to your GitHub repo.
2. Open **`notebooks/stageA_colab.ipynb`** in Google Colab (`Runtime -> Change runtime type -> T4 GPU`) or Kaggle (`Accelerator -> GPU T4 x2`).
3. In **Cell 2**, set `REPO_URL` to your GitHub repository URL (if private, add `GH_TOKEN` in Colab Secrets).
4. Run **Cells 1 through 6** in order (`Run All` works and resumes cleanly from Google Drive if interrupted):
   - Cell 1 asserts CUDA GPU is active.
   - Cell 2 mounts Drive, clones the repo, verifies clean `git_hash`, installs `requirements.txt`.
   - Cell 3 reconstructs & SHA-256-verifies the frozen Phase 2 extended tokenizer (`fertility_balanced`, 8,000 added tokens).
   - Cell 4 runs the Phase 1f baseline `Qwen/Qwen2.5-0.5B` task-accuracy difficulty check on DEV.
   - Cell 5 runs resumable 3-seed DEV training & `2 x 7` factorial evaluation (`eval.run_dev --config config/full.yaml`), controls (`random_embed_init`, `equal_budget_no_ext`, `shuffled_pivot`), ablations (`english_share`, `uniform_vs_pivot_weights`), English retention, fixed-T4 efficiency, tables, figures, and blind sheet export.
   - Cell 6 creates `< 50 MB` **`stageA_bundle.tar.gz`** and copies the 6 blind CSV sheets into `p11_stageA_out/blind_sheets_FOR_NATIVE_SPEAKERS/`.
5. Download **`stageA_bundle.tar.gz`** locally to:
   `data_cache\stageA_return\stageA_bundle.tar.gz`

### Part 2 — H3: Two-Native-Speaker Blind Evaluation (`hi`, `te`, `ta`)
1. Share **ONLY** the 6 CSV files from `blind_sheets_FOR_NATIVE_SPEAKERS/`:
   - `blind_gen_eval_hi.csv`, `blind_gen_eval_te.csv`, `blind_gen_eval_ta.csv` (100 rows each; rate `rater{1,2}_fluency_1_5` and `rater{1,2}_adequacy_1_5` from `1` to `5`).
   - `blind_label_check_hi.csv`, `blind_label_check_te.csv`, `blind_label_check_ta.csv` (50 rows each; rate `rater{1,2}_label_correct_0_1` as `0` or `1`).
2. Follow the exact rubric in **`docs/LABELING_RULE.md`**.
3. **DO NOT** share or open `audit_key_DO_NOT_SHARE.json`.
4. Save all 6 completed CSVs locally into:
   `data_cache\stageA_return\rated_sheets\`

---

## Exact PowerShell Resume Command
Once both `stageA_bundle.tar.gz` and the 6 completed CSV sheets are in place, run:

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m eval.stage_a --ingest `
  --bundle data_cache\stageA_return\stageA_bundle.tar.gz `
  --sheets data_cache\stageA_return\rated_sheets `
  --results-dir results
```

Then resume the conversation with:
> `Resume Phase 7 (DEV analysis, docs/PROTOCOL.md freeze), Phase 8 (Stage B one-shot TEST notebook), and Phase 9 (final analysis, demo, FINAL_STATUS.md). Stage A bundle and completed H3 blind sheets have been ingested into results/.`
