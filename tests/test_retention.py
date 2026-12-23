"""Offline unit tests for eval.retention."""

from __future__ import annotations

from eval.retention import evaluate_english_retention


def test_english_retention_pass_and_collapse_detection() -> None:
    base = {"nli_acc": 0.80, "qa_f1": 0.75, "summ_chrf_pp": 30.0, "en_bpc": 1.10}
    good = {"nli_acc": 0.79, "qa_f1": 0.74, "summ_chrf_pp": 29.0, "en_bpc": 1.12}
    r_ok = evaluate_english_retention(base, good, max_nlu_drop_pp=2.0, max_bpc_increase=0.05)
    assert r_ok["passed_retention"] is True
    assert r_ok["triggers_h4_collapse"] is False

    bad = {"nli_acc": 0.65, "qa_f1": 0.60, "summ_chrf_pp": 15.0, "en_bpc": 1.50}
    r_bad = evaluate_english_retention(base, bad, max_nlu_drop_pp=2.0, max_bpc_increase=0.05)
    assert r_bad["passed_retention"] is False
    assert r_bad["triggers_h4_collapse"] is True
