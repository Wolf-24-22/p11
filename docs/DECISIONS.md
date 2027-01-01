# Engineering Decisions Log

Low-stakes reversible decisions made autonomously during execution.

| Date | Decision | Rationale |
|---|---|---|
| 2026-12-24 | Use `Qwen/Qwen2.5-0.5B` as primary base model (`Qwen/Qwen2.5-1.5B` configurable) | Apache-2.0, ungated, strong multilingual base with high Indic fertility (`hi~5.1`, `te~9.1`, `ta~12.0` on sample sentences), fits free T4 GPU comfortably. |
| 2026-12-24 | Use `google/IndicGenBench_flores_in` for 4-way FLORES parallel text | Ungated (`CC-BY-SA-4.0`), direct JSON files with verified 997 4-way aligned `dev` and 1,012 4-way aligned `devtest` sentences across `en`, `hi`, `te`, `ta`. |
| 2026-12-24 | Split `flores_dev` (997) into disjoint `dev_tune` (500) and `dev_pivot` (497) with `seed=42` | Guarantees zero overlap between D1 fertility-balanced allocation tuning and D2 pivot-similarity / unseen-dev intrinsic checks. |
| 2026-12-24 | Upgrade `\p{L}` -> `[\p{L}\p{M}]` in byte-level BPE pre-tokenizer (`upgrade_indic_marks=true`) | Prevents Indic words from splitting at every Unicode vowel matra / virama while keeping ASCII/English pre-tokenization 100% identical. |
| 2026-12-24 | Use `Divyanshu/indicxnli` (`CC0-1.0`) for Indic NLI with translation source `IndicTrans` logged | Ungated, standard benchmark aligned with `facebook/xnli` English splits; machine-translated origin explicitly documented. |
| 2026-12-24 | Use `google/IndicGenBench_xquad_in` (`CC-BY-SA-4.0`) + `rajpurkar/squad` (`en` train, filtered) for QA | Ungated 4-language parallel extractive QA splits (`train=103`, `dev=111`, `test=1190`). |
| 2026-12-24 | Use `csebuetnlp/xlsum` (`revision="refs/convert/parquet"`, `CC-BY-NC-SA-4.0`) for summarization | Ungated Parquet splits for `english`, `hindi`, `telugu`, `tamil`; evaluated with character-level chrF++ plus ROUGE-L F1. |
| 2026-12-24 | Install CPU-only PyTorch locally via `uv` with `UV_LINK_MODE=copy` | Local machine has no GPU and repo lives in OneDrive; avoids hardlink errors and saves disk/RAM. |
| 2026-12-24 | Phase 2 selected extension: `fertility_balanced`, `8,000` added tokens (`600 hi / 4000 te / 3400 ta`) | On FLORES `dev_tune` (500 sents), cuts worst-language parity `9.034x -> 1.945x` (beating `equal` `2.106x` and `corpus_proportional` `2.106x`); confirmed on unseen `dev_eval` (`8.991x -> 1.952x`). |
| 2027-01-01 | Document Stage A blind audit sheets transparently as `gemini_sheets_two_pass_llm_judge` (`is_human_native_speaker: false`) | Project author opted for two-pass Gemini in Google Sheets rating; recorded honestly as LLM-judge agreement/ratings, NOT human native-speaker ratings, with real native-speaker audit kept under limitations. |
| 2027-01-01 | Freeze `docs/PROTOCOL.md` with LF line endings (`.gitattributes` `eol=lf`) and lock DEV hyperparameters for one-shot TEST | Guarantees identical `protocol_sha256` on Windows and Linux Colab; locks `hi:(-1.0,1.0), te:(1.0,1.4), ta:(-1.0,1.0)` with no post-hoc re-tuning on TEST. |
