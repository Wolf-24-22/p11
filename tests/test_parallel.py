"""Offline unit tests for data.parallel."""

from __future__ import annotations

import pytest

from data.parallel import build_tiny_parallel, load_flores_devtest
from data.splits import assert_no_leakage


def test_tiny_parallel_disjoint_across_all_languages() -> None:
    splits = build_tiny_parallel(dev_tune_size=12, dev_pivot_size=12, devtest_size=12)
    assert len(splits["dev_tune"]) == 12
    assert len(splits["dev_pivot"]) == 12
    assert len(splits["devtest"]) == 12

    for lang in ("en", "hi", "te", "ta"):
        assert_no_leakage(
            {
                "dev_tune": [ex.get(lang) for ex in splits["dev_tune"]],
                "dev_pivot": [ex.get(lang) for ex in splits["dev_pivot"]],
                "devtest": [ex.get(lang) for ex in splits["devtest"]],
            }
        )


def test_devtest_guard_refuses_without_flag() -> None:
    with pytest.raises(PermissionError, match="held out"):
        load_flores_devtest(allow_heldout_devtest=False)
