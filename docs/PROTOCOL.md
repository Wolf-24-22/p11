# Experiment Protocol (PRE-FREEZE DRAFT)

> **STATUS: PRE-FREEZE**
> This document will be finalized and frozen in **Phase 7** after Stage A DEV
> analysis and human evaluation (H3). Once frozen, `STATUS: FROZEN` will replace
> `PRE-FREEZE`, its SHA-256 hash will be saved in `results/protocol_freeze.json`,
> and `eval/run_test.py` will execute the held-out TEST split exactly once.

## Planned Scope (To Be Locked at Freeze)
- **Languages**: Hindi (`hi`), Telugu (`te`), Tamil (`ta`), English (`en` pivot & retention check).
- **Base model**: `Qwen/Qwen2.5-0.5B` (Apache-2.0, ungated; secondary configurable `Qwen/Qwen2.5-1.5B`).
- **Contributions evaluated**:
  - **D1**: Fertility-balanced allocation of new BPE merge budget vs equal and corpus-proportional allocation, measured for parity on parallel text.
  - **D2**: Layer-wise pivot-similarity-guided merge weights vs uniform weights (with shuffled-pivot control).
  - **D3**: `2 x 7` factorial analysis (`{original, extended}` x `{zero_shot_en, indic_only, stacking, averaging, task_arithmetic, ties_dare, pivot_guided}`) with English retention and efficiency accounting under small T4 compute budgets.
- **Selected extension size & allocation rule**: `TBD (selected on FLORES dev_tune only)`
- **Selected merge hyperparameters (`gamma`, `tau`)**: `TBD (selected on DEV only)`
- **Seeds**: `[42, 123, 456]`
- **English retention thresholds**: max NLU drop `2.0` pp, max English BPC increase `0.05`.
- **One-shot TEST rule**: `flores_devtest`, task `test` splits, and `lm_test` are NEVER evaluated before freeze + H3 resume, and are evaluated ONCE.
