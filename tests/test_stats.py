"""Offline unit tests for eval.stats."""

from __future__ import annotations

import pytest

from eval.stats import aggregate_seed_metrics, bootstrap_ci, compute_d3_interaction, paired_bootstrap_test


def test_bootstrap_and_paired_tests() -> None:
    ci = bootstrap_ci([0.2, 0.4, 0.6, 0.8], n_boot=200, seed=42)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    same = paired_bootstrap_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_boot=200, seed=42)
    assert same["mean_diff"] == 0.0
    assert same["p_boot"] == 1.0

    diff = paired_bootstrap_test([10.0] * 12, [2.0] * 12, n_boot=200, seed=42)
    assert diff["mean_diff"] == 8.0
    assert diff["p_boot"] < 0.05


def test_aggregate_seeds_and_d3_interaction_winner_flip() -> None:
    agg = aggregate_seed_metrics([[0.1, 0.3], [0.2, 0.4], [0.3, 0.5]], n_boot=200, seed=42)
    assert agg["num_seeds"] == 3
    assert agg["mean_vector"][0] == pytest.approx(0.2)
    assert agg["mean_vector"][1] == pytest.approx(0.4)

    scores = {
        "original": {
            "zero_shot_en": [0.2, 0.2, 0.2, 0.2],
            "averaging": [0.5, 0.5, 0.5, 0.5],
            "pivot_guided": [0.3, 0.3, 0.3, 0.3],
        },
        "extended": {
            "zero_shot_en": [0.2, 0.2, 0.2, 0.2],
            "averaging": [0.4, 0.4, 0.4, 0.4],
            "pivot_guided": [0.8, 0.8, 0.8, 0.8],
        },
    }
    d3 = compute_d3_interaction(scores, baseline_method="zero_shot_en", n_boot=200, seed=42)
    assert d3["winner_changed"] is True
    assert d3["best_method_original"] == "averaging"
    assert d3["best_method_extended"] == "pivot_guided"
