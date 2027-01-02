# Subword Fertility Alignment and Pivot-Guided Adapter Merging for Low-Resource Indic LLMs

Final-year research project on **Hindi (`hi`)**, **Telugu (`te`)**, **Tamil (`ta`)**, and **English (`en`, pivot & retention check)** built on `Qwen/Qwen2.5-0.5B` (Apache-2.0, ungated; `Qwen/Qwen2.5-1.5B` configurable in `config/models.yaml`).

## Contributions (D1 / D2 / D3)
- **D1**: Fertility-balanced allocation of the new BPE merge budget across Indic languages vs. equal and corpus-proportional allocation, evaluated for parity relative to English on parallel text.
- **D2**: Layer-wise English-pivot representation-similarity-guided merge weights (`linear_cka` / `mean_cosine`) vs. uniform weights (`gamma = 0`), with a shuffled-pivot control.
- **D3**: `2 x 7` factorial analysis (`{original, extended}` tokenizer x `{zero_shot_en, indic_only, stacking, averaging, task_arithmetic, ties_dare, pivot_guided}`), with English retention and fixed-device efficiency accounting under small free-T4 compute budgets.

## Verified Headline Results (Real Held-Out One-Shot TEST)
See `FINAL_STATUS.md` and executed `notebooks/analysis.ipynb` for full tables, CIs, limitations, and transparent LLM-judge provenance.

| Metric (Held-Out FLORES `devtest` / TEST) | Original (`Qwen2.5-0.5B`) | Extended (`fertility_balanced`, +8k) | Change |
|---|---:|---:|---:|
| Max Indic parity ratio vs. EN (`devtest`, 1,012 sents) | `9.0408x` | `1.9574x` | `-78.4%` |
| Fertility (`hi` / `te` / `ta` tokens/word) | `4.77` / `11.41` / `10.09` | `2.36` / `2.42` / `2.47` | `std: 2.87 -> 0.047` |
| Effective context on Tesla T4 (`hi` / `te` / `ta`) | `35.3k` / `23.2k` / `30.7k` | `69.2k` / `97.1k` / `118.3k` | `1.96x` / `4.19x` / `3.86x` |
| Latency on Tesla T4 (`hi` / `te` / `ta`, ms/ex) | `468.9` / `664.7` / `608.8` | `325.8` / `271.1` / `259.8` | `1.44x` / `2.45x` / `2.34x` faster |
| D3 best method (3 seeds, pooled Indic composite) | `stacking` (`0.2237`) | `ties_dare` (`0.2225`) | `winner_changed = True`, `ties_dare` interaction `+0.0165` (`p_boot = 0.000`) |

## Repository Structure
- `config/`: `models.yaml`, `tiny.yaml` (offline CPU smoke), `full.yaml` (real T4 run)
- `data/`: `normalize.py`, `splits.py`, `parallel.py`, `corpora.py`, `tasks.py`
- `tokenizer/`: `metrics.py`, `train_bpe.py`, `extend.py`, `balance.py`, `embed_init.py`
- `train/`: `warmup.py`, `lora_lm.py`, `task_adapters.py`
- `merge/`: `methods.py`, `pivot_sim.py`, `pivot_guided.py`
- `eval/`: `repro.py`, `lm_bpc.py`, `tasks_eval.py`, `retention.py`, `efficiency.py`, `stats.py`, `audit_tool.py`, `run_dev.py`, `run_test.py`, `stage_a.py`, `stage_b.py`
- `demo/`: `app.py` (offline Streamlit tokenization & cached DEV/TEST results viewer)
- `notebooks/`: `stageA_colab.ipynb`, `stageB_colab.ipynb`, `analysis.ipynb` (executed on real `results/`)
- `docs/`: `PROTOCOL.md` (`STATUS: FROZEN`), `DESIGN_NOTES.md`, `DECISIONS.md`, `RELATED_WORK.md` (student TODO stub), `LABELING_RULE.md`
- `results/`: committed real Phase 2, Stage A DEV, audit summary, protocol freeze, and Stage B TEST artifacts (`< 50 MB` each)
- `results_smoke/`: gitignored smoke outputs stamped `SMOKE - NOT RESULTS`

## Exact Reproduction Commands (Windows PowerShell, Python 3.11 `.venv`)
```powershell
$env:PYTHONUTF8 = "1"

# 1. Full offline unit test suite (zero network downloads)
.\.venv\Scripts\pytest.exe -q

# 2. Offline end-to-end tiny smoke suite (writes to results_smoke/ stamped SMOKE - NOT RESULTS)
.\.venv\Scripts\python.exe -m eval.run_dev --config config/tiny.yaml

# 3. Re-run Phase 2 CPU intrinsic tokenizer extension (requires clean git)
.\.venv\Scripts\python.exe -m tokenizer.balance --config config/full.yaml

# 4. Ingest Stage A DEV bundle + rated audit sheets (already committed in results/dev/)
.\.venv\Scripts\python.exe -m eval.stage_a --ingest --bundle data_cache\stageA_return\stageA_bundle.tar.gz --sheets data_cache\stageA_return\rated_sheets --results-dir results --provenance gemini_sheets_two_pass_llm_judge

# 5. Ingest Stage B one-shot TEST bundle (already committed in results/test/ & locked)
.\.venv\Scripts\python.exe -m eval.stage_b --ingest --bundle data_cache\stageB_return\stageB_bundle.tar.gz --results-dir results

# 6. Launch offline Streamlit demo
.\.venv\Scripts\streamlit.exe run demo\app.py
```

Open `notebooks/analysis.ipynb` in VS Code or Jupyter to view all executed tables, protocol-hash assertions, and embedded real figures directly from `results/`.

## Hard Rules Enforced
- Never report token perplexity — language modeling quality is **BPC/BPB** only (`eval/lm_bpc.py`).
- Real runs refuse to start if `git_hash == "uncommitted"`.
- Held-out `flores_devtest`, task `test`, and `lm_test` were locked until Phase 7 freeze (`89a29d3`) and evaluated **ONCE** (`results/test_eval_lock.json`, `completed: true`).
