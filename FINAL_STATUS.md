# FINAL_STATUS — Project Completion Report

**Project:** Subword Fertility Alignment and Pivot-Guided Adapter Merging for Low-Resource Indic LLMs  
**Status:** **FINISHED** (All autonomous Phases 0–9 `[PASS]`, protocol frozen, real DEV & one-shot TEST ingested and verified, analysis notebook executed on real `results/`, offline demo refreshed)

---

## 1. Provenance & Integrity Ledger
| Milestone | Git Commit / Hash | Notes |
|---|---|---|
| Base model | `Qwen/Qwen2.5-0.5B` | Apache-2.0, ungated (`0.49B` params, 24 layers, hidden 896) |
| Phase 2 selected patch SHA-256 | `b76720dc4b1c1a45ce479dce39372e6cd2339d1220c9e3f2b0a93b0cd70187ba` | `fertility_balanced`, `8,000` tokens (`600 hi / 4,000 te / 3,400 ta`) |
| Stage A DEV GPU run (Colab T4) | `7ac6294d7bb6` | 39 files verified, `contains_test_split=False`, `h4_alerts=[]` |
| Phase 7 freeze commit | `89a29d3` | `docs/PROTOCOL.md` (`STATUS: FROZEN`, LF line endings) |
| Frozen `protocol_sha256` | `07f30387349c2537f359cdb6d7ee133f87f3d3b33efa758161c0b95466b36613` | Verified across `protocol_freeze.json`, `test_summary.json`, `test_eval_lock.json` |
| Stage B one-shot TEST run (Colab T4) | `f537b9be4c6f` | 21 files verified, `lock_mirrored=True`, `completed=True` |
| Frozen pivot hparams (`dev_pivot` CKA) | `hi: (-1.0, 1.0)`, `te: (1.0, 1.4)`, `ta: (-1.0, 1.0)` | Loaded from `results/protocol_freeze.json`; ZERO re-tuning on TEST |

---

## 2. What Ran (Real Results Verbatim from `results/`)

### A. D1 — Fertility-Balanced Vocabulary Extension
- **Phase 2 DEV (`dev_tune`, 500 sents)**: `fertility_balanced` (+8k: `600 hi / 4,000 te / 3,400 ta`) cut `max_parity_ratio` from `9.0339x -> 1.9445x`, beating `equal` (`2.1055x`) and `corpus_proportional` (`2.1056x`). Confirmed on unseen `dev_eval` (`497` sents): `8.9908x -> 1.9522x`.
- **Stage B Held-Out FLORES `devtest` (1,012 4-way sents)**:
  - `en`: `1.2621 -> 1.2621` (`1.0000x` unchanged)
  - `hi`: `4.7655 -> 2.3563` (`120.51 -> 59.58` tok/sent, parity `3.7758x -> 1.8669x`, bytes/tok `2.767 -> 5.596`)
  - `te`: `11.4105 -> 2.4214` (`190.62 -> 40.45` tok/sent, parity `9.0408x -> 1.9186x`, bytes/tok `1.832 -> 8.631`)
  - `ta`: `10.0865 -> 2.4705` (`166.75 -> 40.84` tok/sent, parity `7.9917x -> 1.9574x`, bytes/tok `2.498 -> 10.198`)
  - `max_parity_ratio`: **`9.0408x -> 1.9574x`** | `indic_fertility_std`: **`2.8717 -> 0.0468`**

### B. Fixed-Device Efficiency (Tesla T4, Held-Out `devtest`)
- `hi`: latency `468.86 -> 325.76 ms` (`1.44x` speedup), effective context `35,328 -> 69,150 chars` (`1.96x`)
- `te`: latency `664.65 -> 271.13 ms` (`2.45x` speedup), effective context `23,186 -> 97,127 chars` (`4.19x`)
- `ta`: latency `608.78 -> 259.77 ms` (`2.34x` speedup), effective context `30,678 -> 118,322 chars` (`3.86x`)
- `en`: tokens/sent unchanged (`28.42 -> 28.42`), latency `224.08 -> 229.63 ms`
- Memory overhead for 8k added embedding rows: `~2.0–2.2 GB -> ~2.55–2.58 GB` peak VRAM.

### C. D3 — `2 x 7` Factorial Interaction (3 Seeds `{42, 123, 456}`)
- **DEV**: `winner_changed = True` (`original`: `pivot_guided` `0.2495` -> `extended`: `ties_dare` `0.2365`; `spearman_rho = 0.6429`, `kendall_tau = 0.4286`); significant interaction for `ties_dare` (`+0.0135`, `p_boot = 0.006`) and `task_arithmetic` (`+0.0096`, `p_boot = 0.040`).
- **Held-Out TEST**: `winner_changed = True` (`original`: `stacking` `0.2237` -> `extended`: `ties_dare` `0.2225`; `spearman_rho = 0.6429`, `kendall_tau = 0.5238`). Five of six methods show significant positive interaction (`p_boot < 0.05`):
  - `ties_dare`: `+0.0165`, CI `[+0.0088, +0.0243]`, `p_boot = 0.000`
  - `task_arithmetic`: `+0.0126`, CI `[+0.0059, +0.0195]`, `p_boot = 0.000`
  - `averaging`: `+0.0142`, CI `[+0.0061, +0.0224]`, `p_boot = 0.002`
  - `indic_only`: `+0.0177`, CI `[+0.0034, +0.0314]`, `p_boot = 0.015`
  - `pivot_guided`: `+0.0094`, CI `[+0.0009, +0.0179]`, `p_boot = 0.033`
  - `stacking`: `+0.0063`, CI `[-0.0034, +0.0160]`, `p_boot = 0.206`
- **Generation quality (`summ_chrf_pp`) improved sharply with the extended tokenizer** (e.g., `hi ties_dare`: `5.92 -> 14.78`, `hi task_arithmetic`: `5.48 -> 14.59`, `te task_arithmetic`: `5.84 -> 7.87`, `ta ties_dare`: `8.71 -> 10.50`).

### D. Language Modeling Bits Per Character (`lm_test` BPC, Lower Better) & English Retention
- **LM BPC (`lm_test`)**: `en: 0.9141 -> 0.9470`, `hi: 2.0524 -> 2.3854`, **`te: 3.0112 -> 2.9000` (-0.1112 improved)**, `ta: 2.2444 -> 2.4008`.
- **English retention (TEST, baseline `nli=0.462`, `qa=0.5323`, `chrf++=23.98`, `bpc=0.9141`)**:
  - `triggers_h4_collapse = False` across all three language adapters; `en_qa_f1` improved (`0.6986–0.7060`), `en_summ_chrf_pp` held (`23.49–24.01`), `en_bpc` stayed well within `+0.05` (`0.9200–0.9303`).
  - `te` passed strict retention (`en_nli = 0.486`, `+2.4 pp`), while `hi` (`0.422`, `-4.0 pp`) and `ta` (`0.440`, `-2.2 pp`) slightly exceeded the strict `2.0 pp` NLI drop threshold (`passed_retention = False`).

### E. D2 — Pivot-Guided Merging vs. Controls (Honest Result)
- `ext:pivot_guided` beat `ext:zero_shot_en` significantly on all three languages on TEST (`hi +0.0147 p=0.044`, `te +0.0232 p=0.000`, `ta +0.0189 p=0.041`), and beat `original:pivot_guided` on Tamil (`+0.0186, p=0.025`).
- However, under the small T4 budget, `pivot_guided` did **not** outperform uniform or shuffled-pivot controls on the extended arm:
  - DEV seed-0 ablation: `pivot_guided = 0.1746`, `uniform_gamma0 = 0.1867`, `shuffled_pivot = 0.1869` (while `pivot_guided` ranked #1 on `original` tokenizer `0.2495`).
  - TEST seed-0 control: `pivot_guided = 0.1588`, `uniform_gamma0 = 0.1650`, `shuffled_pivot = 0.1659`.
- **Takeaway**: Under a small compute budget, D1 (vocabulary alignment) + simpler global merging (`ties_dare`) drove the largest gains, while layer-wise pivot-guided weighting showed mixed results vs. uniform weights.

### F. Blind Audit Ratings (`results/stageA_human_eval_summary.json`)
- **Provenance**: `gemini_sheets_two_pass_llm_judge` (`is_human_native_speaker = false`). Two separate Gemini in Google Sheets passes scored 100 generation items/lang and 30 label-check items/lang (0 blanks) using `docs/LABELING_RULE.md`.
- **Pooled agreement (300 gen rows)**: fluency weighted kappa `0.9188` / Spearman `0.9027`; adequacy weighted kappa `0.9289` / Spearman `0.9487`.
- **Label-check accuracy (30 rows/lang)**: `hi = 0.7333`, `te = 0.8667`, `ta = 0.9000` (exact agreement `1.00`, kappa `1.00`; note single-model two-pass inflation risk).
- **Unblinded top ratings (1–5)**: `original__pivot_guided` (`1.74 / 1.43`), `original__ties_dare` (`1.64 / 1.38`), `extended__ties_dare` (`1.60 / 1.61`, highest adequacy overall), `zero_shot_en` lowest (`1.00–1.07`).

---

## 3. What Did Not Run & Honest Limitations
1. **Small T4 compute budgets**: `warmup=200`, `lora_lm=200`, `task=180` steps (effective batch 4, seq len 384). Under these budgets, `hi`/`ta` BPC increased slightly after vocab extension (only `te`, which started at `11.41x`, improved BPC) and extended NLI slightly trailed original NLI.
2. **Single base model**: Experiments ran on `Qwen/Qwen2.5-0.5B` only (`Qwen/Qwen2.5-1.5B` is configured in `config/models.yaml` but not trained).
3. **LLM-judge audit, not human native speakers**: The 6 blind rating sheets were scored by two separate passes of Gemini in Google Sheets (`is_human_native_speaker = false`), opted by the project author. Single-model two-pass rating can inflate inter-rater kappa.
4. **Machine-translated Indic NLI**: `Divyanshu/indicxnli` was translated via `IndicTrans` (Hindi label-check accuracy estimated at `0.7333`).
5. **Mixed D2 result**: Layer-wise linear CKA pivot-guided weighting did not outperform `uniform_gamma0` or `shuffled_pivot` on the extended arm under the small budget.

---

## 4. Human-Only Tasks Remaining (Student Ownership)
1. **Literature review**: Read primary papers and fill the TODO rows in `docs/RELATED_WORK.md` (deliberately kept as a stub).
2. **Optional native-speaker validation**: Before final thesis/publication submission, collect ratings from two independent human native speakers per language on `results/dev/blind_audit/blind_*.csv` to replace/supplement the two-pass Gemini LLM-judge audit.
3. **Write final report**: Draft thesis chapters using exact tables/figures from `results/` and executed `notebooks/analysis.ipynb`.
4. **Viva preparation**: Review inline comments in `tokenizer/balance.py` (D1), `tokenizer/embed_init.py` (`subword_mean`), `merge/pivot_guided.py` (D2 CKA weighting), and `eval/lm_bpc.py` (BPC vs. token perplexity).
