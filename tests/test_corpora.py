"""Offline unit tests for data.corpora."""

from __future__ import annotations

from data.corpora import build_tiny_corpora
from data.splits import assert_no_leakage


def test_tiny_corpora_disjoint() -> None:
    corpora = build_tiny_corpora(train_paras=16, dev_paras=6, test_paras=6)
    for lang in ("en", "hi", "te", "ta"):
        assert len(corpora["train"][lang]) == 16
        assert len(corpora["dev"][lang]) == 6
        assert len(corpora["test"][lang]) == 6
        assert_no_leakage(
            {
                "lm_train": corpora["train"][lang],
                "lm_dev": corpora["dev"][lang],
                "lm_test": corpora["test"][lang],
            }
        )
