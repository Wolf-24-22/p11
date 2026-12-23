"""Offline unit tests for tokenizer.balance (D1 fertility-balanced allocation)."""

from __future__ import annotations

from pathlib import Path

from data.corpora import build_tiny_corpora
from data.parallel import build_tiny_parallel
from tokenizer.balance import allocate_merges, run_phase2_intrinsic, select_best_extension
from tokenizer.extend import extend_bpe_tokenizer
from tokenizer.metrics import compute_fertility
from tokenizer.train_bpe import build_tiny_base_tokenizer_json, learn_continued_bpe_merges


def test_allocate_merges_strategies_and_fertility_reduction() -> None:
    base_json = build_tiny_base_tokenizer_json()
    corpora = build_tiny_corpora(train_paras=16, dev_paras=4, test_paras=4)
    dev_tune = build_tiny_parallel(dev_tune_size=8, dev_pivot_size=8, devtest_size=8)["dev_tune"]
    merges_by_lang = {
        lang: learn_continued_bpe_merges(base_json, corpora["train"][lang], num_merges=30)
        for lang in ("hi", "te", "ta")
    }

    base_tok, _, _ = extend_bpe_tokenizer(base_json, [], upgrade_indic_marks=False)
    base_hi = compute_fertility(base_tok, [ex.hi for ex in dev_tune], "hi")["fertility"]

    eq_m, eq_r = allocate_merges(
        base_json, merges_by_lang, dev_tune, budget=18, strategy="equal"
    )
    assert len(eq_m) == 18
    assert eq_r["per_lang_counts"] == {"hi": 6, "te": 6, "ta": 6}

    cp_m, cp_r = allocate_merges(
        base_json,
        merges_by_lang,
        dev_tune,
        budget=18,
        strategy="corpus_proportional",
        corpus_sizes={"hi": 10, "te": 60, "ta": 30},
    )
    assert len(cp_m) == 18
    assert cp_r["per_lang_counts"]["te"] > cp_r["per_lang_counts"]["hi"]

    fb_m, fb_r = allocate_merges(
        base_json, merges_by_lang, dev_tune, budget=18, strategy="fertility_balanced", batch_size=6
    )
    assert len(fb_m) == 18
    assert len(fb_r["trajectory"]) == 3
    ext_tok, _, _ = extend_bpe_tokenizer(base_json, fb_m, upgrade_indic_marks=True)
    ext_hi = compute_fertility(ext_tok, [ex.hi for ex in dev_tune], "hi")["fertility"]
    assert ext_hi <= base_hi


def test_select_best_extension_on_dev_tune() -> None:
    rows = [
        {"split": "dev_tune", "strategy": "baseline", "extension_size": 0, "max_parity_ratio": 8.0, "mean_parity_ratio": 6.0, "max_indic_fertility": 10.0},
        {"split": "dev_tune", "strategy": "equal", "extension_size": 1000, "max_parity_ratio": 4.0, "mean_parity_ratio": 3.0, "max_indic_fertility": 5.0},
        {"split": "dev_tune", "strategy": "equal", "extension_size": 2000, "max_parity_ratio": 3.8, "mean_parity_ratio": 2.9, "max_indic_fertility": 4.8},
        {"split": "dev_tune", "strategy": "fertility_balanced", "extension_size": 1000, "max_parity_ratio": 3.2, "mean_parity_ratio": 2.6, "max_indic_fertility": 4.0},
        {"split": "dev_tune", "strategy": "fertility_balanced", "extension_size": 2000, "max_parity_ratio": 3.19, "mean_parity_ratio": 2.59, "max_indic_fertility": 3.99},
    ]
    sel = select_best_extension(rows, min_marginal_gain_per_1k=0.08)
    assert sel["selected_strategy"] == "fertility_balanced"
    assert sel["selected_extension_size"] == 1000


def test_run_phase2_intrinsic_tiny_smoke(tmp_path: Path) -> None:
    summary = run_phase2_intrinsic("config/tiny.yaml")
    assert summary["devtest_touched"] is False
    out_dir = Path("results_smoke/phase2_intrinsic")
    assert (out_dir / "fertility_curve_dev.csv").exists()
    assert (out_dir / "parity_dev.json").exists()
    assert (out_dir / "selected_extension_patch.json").exists()
