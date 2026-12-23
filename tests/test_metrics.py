"""Offline unit tests for tokenizer.metrics."""

from __future__ import annotations

from data.parallel import build_tiny_parallel
from tokenizer.metrics import check_difficulty, compute_fertility, compute_fertility_parity


class _WhitespaceCharTokenizer:
    """Toy offline tokenizer splitting English by word and non-ASCII by char."""

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            if word.isascii():
                ids.append(1)
            else:
                ids.extend([2] * len(word))
        return ids


def test_fertility_and_parity() -> None:
    tok = _WhitespaceCharTokenizer()
    stats = compute_fertility(tok, ["one two three four"], lang="en")
    assert stats["fertility"] == 1.0
    assert stats["tokens_per_sentence"] == 4.0
    assert stats["bytes_per_token"] > 0.0

    parallel = build_tiny_parallel(dev_tune_size=6, dev_pivot_size=6, devtest_size=6)["dev_tune"]
    parity = compute_fertility_parity(tok, parallel, indic_langs=("hi", "te", "ta"), pivot_lang="en")
    assert parity["by_lang"]["en"]["parity_ratio"] == 1.0
    for lang in ("hi", "te", "ta"):
        assert parity["by_lang"][lang]["fertility"] > 2.0
        assert parity["by_lang"][lang]["parity_ratio"] > 2.0


def test_difficulty_check_warns_when_easy() -> None:
    easy = check_difficulty({"hi": 1.3, "te": 1.5, "ta": 1.8}, {"nli_hi": 0.90})
    assert easy["low_fertility_all_indic"] is True
    assert "nli_hi" in easy["ceiling_tasks"]
    assert len(easy["warnings"]) == 2

    hard = check_difficulty({"hi": 4.2, "te": 7.5, "ta": 9.8}, {"nli_hi": 0.35})
    assert hard["passed_without_warnings"] is True
