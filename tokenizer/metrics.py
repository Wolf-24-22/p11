"""Subword fertility, compression, parity, and difficulty-check metrics.

Key metric definitions (viva reference):
- **Fertility** = (total subword tokens) / (total normalized words).
  A value of ~1.0-1.3 means nearly one token per word (typical for English);
  values of 5-12 indicate heavy Indic subword fragmentation.
- **Tokens per sentence** = mean subword token count per parallel sentence.
- **Bytes per token** = (total UTF-8 bytes) / (total subword tokens). Higher
  means each token carries more text information.
- **Fertility parity ratio** relative to English = ``fertility(lang) / fertility(en)``.
  Ideal parity is ``1.0`` (equal tokenization burden per word as English).
"""

from __future__ import annotations

from statistics import pstdev
from typing import Any, Iterable, Sequence

from data.normalize import split_words
from data.parallel import ParallelExample


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    """Encode text to token IDs supporting both ``tokenizers.Tokenizer`` and HF fast tokenizers."""
    enc = tokenizer.encode(text)
    if hasattr(enc, "ids"):
        return list(enc.ids)
    return list(enc)


def compute_fertility(tokenizer: Any, texts: Sequence[str], lang: str = "en") -> dict[str, Any]:
    """Compute corpus-level fertility, tokens/sentence, and bytes/token."""
    total_tokens = 0
    total_words = 0
    total_bytes = 0
    total_chars = 0
    per_sent_fertility: list[float] = []
    per_sent_tokens: list[int] = []

    for text in texts:
        ids = _encode_ids(tokenizer, text)
        words = split_words(text, lang=lang)
        n_tok = len(ids)
        n_word = max(len(words), 1)
        total_tokens += n_tok
        total_words += len(words)
        total_bytes += len(text.encode("utf-8"))
        total_chars += len(text)
        per_sent_tokens.append(n_tok)
        per_sent_fertility.append(n_tok / n_word)

    n_sents = max(len(texts), 1)
    safe_words = max(total_words, 1)
    safe_tokens = max(total_tokens, 1)
    return {
        "lang": lang,
        "num_sentences": len(texts),
        "total_tokens": total_tokens,
        "total_words": total_words,
        "total_chars": total_chars,
        "total_bytes": total_bytes,
        "fertility": total_tokens / safe_words,
        "tokens_per_sentence": total_tokens / n_sents,
        "bytes_per_token": total_bytes / safe_tokens,
        "chars_per_token": total_chars / safe_tokens,
        "mean_sentence_fertility": sum(per_sent_fertility) / n_sents,
        "per_sentence_tokens": per_sent_tokens,
    }


def compute_fertility_parity(
    tokenizer: Any,
    parallel_examples: Sequence[ParallelExample],
    indic_langs: Iterable[str] = ("hi", "te", "ta"),
    pivot_lang: str = "en",
) -> dict[str, Any]:
    """Measure fertility and parity ratio ``fertility(lang) / fertility(en)`` on parallel text."""
    langs = list(indic_langs)
    by_lang: dict[str, dict[str, Any]] = {}
    pivot_stats = compute_fertility(
        tokenizer, [ex.get(pivot_lang) for ex in parallel_examples], lang=pivot_lang
    )
    by_lang[pivot_lang] = {k: v for k, v in pivot_stats.items() if k != "per_sentence_tokens"}
    by_lang[pivot_lang]["parity_ratio"] = 1.0
    pivot_fert = max(pivot_stats["fertility"], 1e-9)

    ratios: list[float] = []
    ferts: list[float] = []
    for lang in langs:
        stats = compute_fertility(tokenizer, [ex.get(lang) for ex in parallel_examples], lang=lang)
        ratio = stats["fertility"] / pivot_fert
        clean = {k: v for k, v in stats.items() if k != "per_sentence_tokens"}
        clean["parity_ratio"] = ratio
        clean["tokens_per_sent_ratio"] = stats["tokens_per_sentence"] / max(
            pivot_stats["tokens_per_sentence"], 1e-9
        )
        by_lang[lang] = clean
        ratios.append(ratio)
        ferts.append(stats["fertility"])

    return {
        "pivot_language": pivot_lang,
        "num_parallel_sentences": len(parallel_examples),
        "by_lang": by_lang,
        "max_parity_ratio": max(ratios) if ratios else 1.0,
        "mean_parity_ratio": (sum(ratios) / len(ratios)) if ratios else 1.0,
        "indic_fertility_std": pstdev(ferts) if len(ferts) > 1 else 0.0,
    }


def check_difficulty(
    fertility_by_lang: dict[str, float],
    baseline_task_scores: dict[str, float] | None = None,
    *,
    indic_langs: Iterable[str] = ("hi", "te", "ta"),
    min_fertility_threshold: float = 2.0,
    ceiling_task_score: float = 0.85,
) -> dict[str, Any]:
    """Run Phase 1f difficulty checks and emit explicit warnings if problem is too easy."""
    warnings: list[str] = []
    indic_ferts = [fertility_by_lang[l] for l in indic_langs if l in fertility_by_lang]
    low_fertility_all = bool(indic_ferts) and all(f < min_fertility_threshold for f in indic_ferts)
    if low_fertility_all:
        warnings.append(
            f"WARN: Baseline fertility is already below {min_fertility_threshold:.1f} for all "
            f"Indic languages ({ {l: round(fertility_by_lang[l], 2) for l in indic_langs if l in fertility_by_lang} })."
        )

    ceiling_tasks: list[str] = []
    if baseline_task_scores:
        for task_key, score in baseline_task_scores.items():
            if score >= ceiling_task_score:
                ceiling_tasks.append(task_key)
                warnings.append(
                    f"WARN: Baseline model already scores near ceiling on {task_key} ({score:.3f} >= {ceiling_task_score:.2f})."
                )

    return {
        "fertility_by_lang": dict(fertility_by_lang),
        "low_fertility_all_indic": low_fertility_all,
        "ceiling_tasks": ceiling_tasks,
        "warnings": warnings,
        "passed_without_warnings": len(warnings) == 0,
    }
