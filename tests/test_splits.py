"""Offline unit tests for data.splits."""

from __future__ import annotations

import pytest

from data.splits import LeakageError, assert_no_leakage, deduplicate_texts, fixed_subsample


def test_assert_no_leakage_passes_clean_splits() -> None:
    summary = assert_no_leakage(
        {
            "train": ["Alpha sentence one here.", "Beta sentence two here."],
            "dev": ["Gamma sentence three here."],
            "dev_pivot": ["Delta pivot four here."],
            "test": ["Epsilon test five here."],
        }
    )
    assert summary["train"] == 2
    assert summary["dev_pivot"] == 1


def test_assert_no_leakage_catches_train_test_overlap() -> None:
    with pytest.raises(LeakageError, match="train.*test|test.*train"):
        assert_no_leakage(
            {
                "train": ["This exact sentence leaks across splits!"],
                "test": ["this exact sentence leaks across splits"],
            }
        )


def test_assert_no_leakage_catches_pivot_eval_overlap() -> None:
    with pytest.raises(LeakageError, match="dev_pivot"):
        assert_no_leakage(
            {
                "dev_pivot": ["శాస్త్రవేత్త సూర్యగ్రహణాన్ని అధ్యయనం చేశారు."],
                "task_test": ["శాస్త్రవేత్త సూర్యగ్రహణాన్ని అధ్యయనం చేశారు"],
            }
        )


def test_fixed_subsample_deterministic() -> None:
    items = list(range(50))
    assert fixed_subsample(items, 10, seed=42) == fixed_subsample(items, 10, seed=42)
    assert len(fixed_subsample(items, 10, seed=42)) == 10
    assert fixed_subsample(items, 100, seed=42) == items


def test_deduplicate_texts() -> None:
    rows = ["Hello, world sentence.", "hello world sentence!", "Distinct second sentence."]
    out = deduplicate_texts(rows)
    assert len(out) == 2
