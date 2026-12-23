# Evaluation & Native-Speaker Labeling Rules

## 1. Automatic Task Metrics

### NLI (`nli` — 3-way classification: entailment, neutral, contradiction)
- Prompt template:
  `Premise: {premise}\nHypothesis: {hypothesis}\nRelationship:`
- Candidate verbalizers: `[" entailment", " neutral", " contradiction"]`.
- Scoring: sum of log-probabilities over verbalizer tokens given the prompt; predicted class = `argmax`.
- Reported metrics: **Accuracy** and **Macro-F1**.

### Extractive QA (`qa`)
- Prompt template:
  `Context: {context}\nQuestion: {question}\nAnswer:`
- Decoding: greedy (`do_sample=False`, `max_new_tokens=32` in full / `12` in tiny), stopping at newline or EOS.
- Normalization: Unicode NFKC, Indic-aware normalization (`data/normalize.py`), lowercasing (ASCII/Latin only), stripping punctuation (preserving Indic combining marks `\p{M}`), collapsing whitespace.
- Reported metrics: **Token F1** (max over reference answers) and **Exact Match (EM)**.

### Summarization (`summarization` — generation)
- Prompt template:
  `Article: {article}\nSummary:`
- Decoding: greedy (`do_sample=False`, `max_new_tokens=64` in full / `16` in tiny).
- Reported metrics (two metrics including character-level):
  1. **chrF++** (character n-grams 1–6 + word n-grams 1–2, `beta=2.0`, 0–100 scale) — primary Indic-reliable metric.
  2. **ROUGE-L F1** (longest common subsequence over normalized word tokens, 0–100 scale).

### Language Modeling Quality
- Reported strictly as **Bits Per Character (BPC)** and **Bits Per Byte (BPB)** — NEVER token perplexity.

## 2. Native-Speaker Blind Evaluation Rubric (1–5)
Two independent native speakers rate each row in `blind_gen_eval_{hi,te,ta}.csv` (100 rows/language; system IDs anonymized as `SYS_xxxx` and shuffled). Do **NOT** view `audit_key_DO_NOT_SHARE.json`.

### Fluency (`rater{1,2}_fluency_1_5`)
- **1**: Unintelligible, broken script/Unicode, or severe repetition loop.
- **2**: Major grammatical or morphological errors; difficult to read.
- **3**: Understandable with noticeable awkwardness or unnatural phrasing.
- **4**: Mostly natural and grammatically correct with minor slips.
- **5**: Fully natural, idiomatic native-language text.

### Adequacy (`rater{1,2}_adequacy_1_5`)
- **1**: Completely irrelevant or factually wrong relative to the source.
- **2**: Captures very little of the key meaning or misses the core answer/summary.
- **3**: Captures some key facts but omits important content or adds minor hallucinations.
- **4**: Captures most key meaning accurately with minor omissions.
- **5**: Fully faithful, accurate, and complete relative to the reference/input.

### Automatic Task Label Verification (`blind_label_check_{hi,te,ta}.csv`, 50 rows/language)
- Rate `rater{1,2}_label_correct_0_1`:
  - **1**: Automatic label / reference answer is correct and unambiguous for the prompt.
  - **0**: Label is wrong, mistranslated, truncated, or ambiguous.
