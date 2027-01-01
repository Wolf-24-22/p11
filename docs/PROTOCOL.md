# Experiment Protocol (FROZEN — Phase 7)

> **STATUS: FROZEN**
> Finalized and frozen after Phase 2 intrinsic selection, Stage A DEV factorial
> execution (`git_hash=7ac6294d7bb6`), and dual-pass blind audit ingestion.
> Its SHA-256 hash is recorded in `results/protocol_freeze.json`. Held-out TEST
> splits (`flores_devtest`, task `test`, `lm_test`) MUST be evaluated **ONCE**
> by `eval/run_test.py` with zero hyperparameter re-tuning.

## 1. Scope & Research Contributions
- **Languages**: Hindi (`hi`), Telugu (`te`), Tamil (`ta`), English (`en` pivot & retention check).
- **Base model**: `Qwen/Qwen2.5-0.5B` (Apache-2.0, ungated, 24 layers, hidden size 896, `max_position_embeddings=32768`, `base_vocab_size=151643`, `max_special_id=151664`).
- **Contributions evaluated (only these)**:
  - **D1**: Fertility-balanced allocation of new BPE merge budget across `hi`, `te`, `ta` vs `equal` and `corpus_proportional` allocation, measured for parity vs `en` on parallel text.
  - **D2**: Layer-wise English-pivot representation-similarity-guided merge weights (`linear_cka`) vs uniform weights (`gamma = 0`), with shuffled-pivot control.
  - **D3**: `2 x 7` factorial analysis (`{original, extended}` x `{zero_shot_en, indic_only, stacking, averaging, task_arithmetic, ties_dare, pivot_guided}`) with English retention and fixed-device efficiency accounting under small T4 compute budgets.

## 2. Locked Tokenizer Extension (Selected on FLORES `dev_tune` Only)
- **Strategy**: `fertility_balanced` (D1)
- **Extension size**: `8,000` new BPE tokens (`600 hi / 4,000 te / 3,400 ta`)
- **Pre-tokenizer upgrade**: `upgrade_indic_marks = true` (`\p{L}` -> `[\p{L}\p{M}]`)
- **Patch artifact**: `results/phase2_intrinsic/selected_extension_patch.json`
- **Patch SHA-256**: `b76720dc4b1c1a45ce479dce39372e6cd2339d1220c9e3f2b0a93b0cd70187ba`
- **DEV parity result (`dev_tune`, 500 sents)**: `max_parity 9.0339x -> 1.9445x` (`hi 4.7669 -> 2.3629`, `te 11.3509 -> 2.4432`, `ta 9.9663 -> 2.4355`, `en 1.2565` unchanged); beats `equal` (`2.1055x`) and `corpus_proportional` (`2.1056x`). Confirmed on unseen `dev_eval` (`497` sents): `8.9908x -> 1.9522x`.

## 3. Locked Merge Hyperparameters (Tuned on DEV Only — NO Re-Tuning on TEST)
- **Pivot similarity**: `linear_cka` computed strictly on FLORES `dev_pivot` (497 sents), NEVER on `devtest` or `test`.
- **Weight bounds**: `w_min = 0.15`, `w_max = 0.85`
- **Per-language `(gamma, tau)` for `pivot_guided` (from `results/dev/stageA_summary.json`)**:
  - `hi`: `gamma = -1.0`, `tau = 1.0`
  - `te`: `gamma = 1.0`, `tau = 1.4`
  - `ta`: `gamma = -1.0`, `tau = 1.0`
- **Task arithmetic**: `lambda_lang = 0.7`, `lambda_task = 0.9`
- **TIES / DARE**: `density = 0.5`, `dare_drop_rate = 0.1`
- **MAD-X stacking**: `lang_modules = [gate_proj, up_proj, down_proj]`, `task_modules = [q_proj, k_proj, v_proj, o_proj]`

## 4. Training & Compute Budgets (Small T4 Budget — Limitation)
- **Seeds**: `[42, 123, 456]`
- **Embedding init**: `subword_mean` (original rows frozen bit-for-bit)
- **Warmup**: `warmup_steps = 200`, `warmup_lr = 1e-3`, `weight_decay = 0.0` (frozen backbone, gradient-masked new rows)
- **LoRA language adapter**: `lora_lm_steps = 200`, `lora_lm_lr = 2e-4`, `english_share = 0.10`, `lora_r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`
- **LoRA task adapter**: `task_steps = 180`, `task_lr = 2e-4`, `batch_size = 4`, `grad_accum_steps = 4`, `max_seq_len = 384`
- **Note**: These intentionally small step budgets fit free/Colab T4 GPUs and are documented explicitly as a compute-budget limitation.

## 5. Held-Out TEST Splits & Sizes (One-Shot Only)
- **FLORES `devtest`**: `1,012` 4-way aligned sentences (`en`, `hi`, `te`, `ta`)
- **LM test (`lm_test`)**: `200` paragraphs per language (`hi`, `te`, `ta`, `en`)
- **NLI test (`nli_test`)**: `500` examples per language (`facebook/xnli` for `en`; `Divyanshu/indicxnli` IndicTrans for `hi`, `te`, `ta`)
- **QA test (`qa_test`)**: `300` examples per language (`google/IndicGenBench_xquad_in`)
- **Summarization test (`summ_test`)**: `200` examples per language (`csebuetnlp/xlsum`, `refs/convert/parquet`)
- **Generation caps**: `qa_max_new_tokens = 32`, `summ_max_new_tokens = 64`

## 6. Metrics, Statistical Tests & Retention Thresholds
- **Tokenizer metrics**: fertility (tokens/word), tokens/sentence, bytes/token, parity ratio vs `en`.
- **LM quality**: strictly **Bits Per Character (BPC)** / Bits Per Byte (BPB) — NEVER token perplexity.
- **Task metrics**: NLI accuracy & macro-F1; QA F1 & exact match; summarization chrF++ (character-level) & ROUGE-L.
- **Composite score**: mean of normalized NLI accuracy, QA F1, and `chrF++ / 100`.
- **Uncertainty & tests**: 95% bootstrap CIs (`bootstrap_samples = 2000`), paired bootstrap & Wilcoxon signed-rank tests, D3 interaction difference-in-differences with bootstrap p-value.
- **English retention thresholds**: `max_nlu_drop_pp = 2.0`, `max_bpc_increase = 0.05`.

## 7. Transparent DEV Summary (No H4 Abort Triggered)
- **H4 status**: `triggers_h4_collapse = false` across all three Indic language adapters on English retention (`en_nli 0.5033 -> 0.56–0.62`, `en_qa 0.4820 -> 0.636–0.697`, `en_summ_chrf_pp 24.06 -> 22.92–23.58`, `en_bpc 0.9360 -> 0.9401–0.9543`).
- **T4 efficiency**: tokens/sentence `hi 118.42 -> 62.58`, `te 180.58 -> 42.33`, `ta 160.75 -> 42.83`; effective context `hi 1.89x`, `te 4.27x`, `ta 3.75x`; latency speedups `te 2.36x`, `ta 2.13x`.
- **D3 interaction**: `winner_changed = true` (`spearman_rho = 0.6429`, `kendall_tau = 0.4286`); best method switches from `pivot_guided` (`0.2495`) on `original` tokenizer to `ties_dare` (`0.2365`) on `extended` tokenizer (`ties_dare` interaction `+0.0135`, `p_boot = 0.006`; `task_arithmetic` interaction `+0.0096`, `p_boot = 0.040`).
- **Mixed / honest DEV observations**:
  - Generation `summ_chrf_pp` improved substantially with the extended tokenizer (e.g. `hi ties_dare 6.19 -> 14.14`, `te task_arithmetic 5.66 -> 9.18`, `ta ties_dare 8.36 -> 10.14`), while NLI accuracy trailed slightly on the extended arm under the small 200-step warmup budget.
  - On the seed-0 extended-arm D2 ablation, `uniform_gamma0` (`0.1867`) and `shuffled_pivot` (`0.1869`) slightly exceeded `pivot_guided` (`0.1746`), whereas on the `original` tokenizer `pivot_guided` ranked #1 (`0.2495`). Both outcomes are reported transparently and evaluated once on TEST without post-hoc tuning.

## 8. Blind Audit Provenance & Agreement (Stage A DEV)
- **Evaluator provenance**: `gemini_sheets_two_pass_llm_judge` (`is_human_native_speaker = false`).
  - Two separate Gemini in Google Sheets passes (Rater 1 then Rater 2) scored the shuffled blind sheets using `docs/LABELING_RULE.md`, as opted by the project author.
  - These are **NOT** human native-speaker ratings; single-model two-pass rating can inflate inter-rater kappa. Replacing or supplementing them with independent native speakers remains explicitly listed under limitations and human-only tasks.
- **Pooled generation agreement (300 rows: 100/lang)**:
  - Fluency weighted kappa = `0.9188`, Spearman rho = `0.9027` (`hi 0.9277`, `te 0.7913`, `ta 0.9561`)
  - Adequacy weighted kappa = `0.9289`, Spearman rho = `0.9487` (`hi 0.9123`, `te 0.9436`, `ta 0.9413`)
- **Label-check verification (30 rows/lang)**:
  - Exact agreement = `1.00`, Cohen's kappa = `1.00`
  - Estimated task-label accuracy: `hi = 0.7333`, `te = 0.8667`, `ta = 0.9000`
- **Unblinded top system means (fluency / adequacy, 1–5)**:
  - `original__pivot_guided`: `1.74 / 1.43` (n=46)
  - `original__ties_dare`: `1.64 / 1.38` (n=43)
  - `extended__ties_dare`: `1.60 / 1.61` (n=41, highest adequacy overall)
  - `extended__averaging`: `1.40 / 1.38` (n=47)
  - `original__averaging`: `1.32 / 1.21` (n=33)
  - `extended__pivot_guided`: `1.22 / 1.19` (n=34)
  - `original__zero_shot_en`: `1.07 / 1.04` (n=28)
  - `extended__zero_shot_en`: `1.00 / 1.00` (n=28)

## 9. One-Shot TEST Rule
- Held-out `flores_devtest`, task `test`, and `lm_test` splits are evaluated **ONCE** using `eval/run_test.py` with the frozen parameters in Sections 2–5.
- `eval/run_test.py` enforces 5 guards: clean `git_hash`, `STATUS: FROZEN` + matching `protocol_sha256`, existing `results/stageA_human_eval_summary.json`, absent/incomplete `test_eval_lock.json`, and lock stamping before data access.
- After completion, TEST is never rerun with modified hyperparameters.
