"""Offline unit tests for eval.run_dev."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.repro import SMOKE_BANNER
from eval.run_dev import run_dev_evaluation


def test_run_dev_refuses_test_split() -> None:
    with pytest.raises(PermissionError, match="refuses split"):
        run_dev_evaluation("config/tiny.yaml", split="test")
    with pytest.raises(PermissionError, match="refuses split"):
        run_dev_evaluation("config/tiny.yaml", split="devtest")


def test_run_dev_tiny_produces_all_tables_and_figures() -> None:
    summary = run_dev_evaluation("config/tiny.yaml", split="dev")
    assert summary["test_split_touched"] is False

    out_dir = Path("results_smoke/dev")
    expected_tables = [
        "table_fertility_parity",
        "table_factorial_main",
        "table_paired_tests",
        "table_d3_interaction",
        "table_retention_efficiency",
        "table_controls_ablations",
        "table_failure_samples",
    ]
    for name in expected_tables:
        csv_p = out_dir / "tables" / f"{name}.csv"
        md_p = out_dir / "tables" / f"{name}.md"
        assert csv_p.exists() and md_p.exists()
        assert SMOKE_BANNER in md_p.read_text(encoding="utf-8")

    expected_figs = [
        "fig_fertility_vs_vocab.png",
        "fig_pivot_similarity_layers.png",
        "fig_merge_weights_layers.png",
        "fig_factorial_interaction.png",
        "fig_efficiency_context.png",
        "fig_ablations.png",
    ]
    for fn in expected_figs:
        assert (out_dir / "figures" / fn).exists()
    assert (out_dir / "blind_audit" / "blind_gen_eval_hi.csv").exists()
