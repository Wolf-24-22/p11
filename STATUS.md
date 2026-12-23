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

