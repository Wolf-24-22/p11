"""Offline unit tests for data.tasks."""

from __future__ import annotations

import pytest

from data.parallel import build_tiny_parallel
from data.splits import assert_no_leakage
from data.tasks import build_tiny_tasks, load_nli_split, load_qa_split, load_summarization_split


def test_tiny_tasks_disjoint_and_no_pivot_overlap() -> None:
    tasks = build_tiny_tasks(train_per_lang=12, dev_per_lang=8, test_per_lang=8)
    parallel = build_tiny_parallel(dev_tune_size=8, dev_pivot_size=8, devtest_size=8)

    for task_name in ("nli", "qa", "summarization"):
        for lang in ("en", "hi", "te", "ta"):
            assert_no_leakage(
                {
                    "task_train": [ex.input_text for ex in tasks[task_name]["train"][lang]],
                    "task_dev": [ex.input_text for ex in tasks[task_name]["dev"][lang]],
                    "task_test": [ex.input_text for ex in tasks[task_name]["test"][lang]],
                    "dev_pivot": [ex.get(lang) for ex in parallel["dev_pivot"]],
                }
            )


def test_real_task_test_split_guards() -> None:
    with pytest.raises(PermissionError):
        load_nli_split("hi", "test", allow_test=False)
    with pytest.raises(PermissionError):
        load_qa_split("te", "test", allow_test=False)
    with pytest.raises(PermissionError):
        load_summarization_split("ta", "test", allow_test=False)
