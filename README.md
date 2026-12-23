# Subword Fertility Alignment and Pivot-Guided Adapter Merging for Low-Resource Indic LLMs

Final-year research project on **Hindi (`hi`)**, **Telugu (`te`)**, **Tamil (`ta`)**, and **English (`en`, pivot & retention check)** built on `Qwen/Qwen2.5-0.5B` (Apache-2.0, ungated; `Qwen/Qwen2.5-1.5B` configurable in `config/models.yaml`).

## Contributions (D1 / D2 / D3)
- **D1**: Fertility-balanced allocation of the new BPE merge budget across Indic languages vs. equal and corpus-proportional allocation, evaluated for parity relative to English on parallel text.
- **D2**: Layer-wise English-pivot representation-similarity-guided merge weights (`linear_cka` / `mean_cosine`) vs. uniform weights (`gamma = 0`), with a shuffled-pivot control.
- **D3**: `2 x 7` factorial analysis (`{original, extended}` tokenizer x `{zero_shot_en, indic_only, stacking, averaging, task_arithmetic, ties_dare, pivot_guided}`), with English retention and fixed-device efficiency accounting under small free-T4 compute budgets.

## Repository Structure
- `config/`: `models.yaml`, `tiny.yaml` (offline CPU smoke), `full.yaml` (real T4 run)
- `data/`: `normalize.py`, `splits.py`, `parallel.py`, `corpora.py`, `tasks.py`
- `tokenizer/`: `metrics.py`, `train_bpe.py`, `extend.py`, `balance.py`, `embed_init.py`
- `train/`: `warmup.py`, `lora_lm.py`, `task_adapters.py`
- `merge/`: `methods.py`, `pivot_sim.py`, `pivot_guided.py`
- `eval/`: `repro.py`, `lm_bpc.py`, `tasks_eval.py`, `retention.py`, `efficiency.py`, `stats.py`, `audit_tool.py`, `run_dev.py`, `run_test.py`, `stage_a.py`
- `demo/`: `app.py` (offline Streamlit tokenization & cached results viewer)
- `notebooks/`: `stageA_colab.ipynb`, `stageB_colab.ipynb`, `analysis.ipynb`
- `docs/`: `PROTOCOL.md`, `DESIGN_NOTES.md`, `DECISIONS.md`, `RELATED_WORK.md`, `LABELING_RULE.md`
- `results/`: committed real outputs (< 50 MB); `results_smoke/`: gitignored smoke outputs stamped `SMOKE - NOT RESULTS`

## Quick Start (Windows PowerShell, Python 3.11 `.venv`)
```powershell
$env:PYTHONUTF8 = "1"
# 1. Run full offline unit test suite (zero network downloads)
.\.venv\Scripts\pytest.exe -q

# 2. Run offline end-to-end tiny smoke suite (writes to results_smoke/ stamped SMOKE - NOT RESULTS)
.\.venv\Scripts\python.exe -m eval.run_dev --config config/tiny.yaml

# 3. Re-run Phase 2 CPU intrinsic tokenizer extension (requires clean git)
.\.venv\Scripts\python.exe -m tokenizer.balance --config config/full.yaml

# 4. Launch offline Streamlit demo
.\.venv\Scripts\streamlit.exe run demo\app.py
```

## GPU Stages (Colab / Kaggle T4)
- **Stage A (train + DEV + blind sheets)**: open `notebooks/stageA_colab.ipynb` on a free T4 GPU. See `NEEDS_HUMAN.md` for exact H2 + H3 instructions.
- **Stage B (one-shot TEST, post-freeze only)**: open `notebooks/stageB_colab.ipynb` after Phase 7 freezes `docs/PROTOCOL.md`.
- **Analysis**: run `notebooks/analysis.ipynb` (reads strictly from `results/`).

## Hard Rules
- Never report token perplexity — language modeling quality is **BPC/BPB** only (`eval/lm_bpc.py`).
- Real runs refuse to start if `git_hash == "uncommitted"`.
- Held-out `flores_devtest`, task `test`, and `lm_test` are locked until after Phase 7 freeze + H3 human audit, and evaluated **once**.
