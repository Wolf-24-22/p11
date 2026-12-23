"""Offline unit tests for eval.audit_tool."""

from __future__ import annotations

import csv
from pathlib import Path

from eval.audit_tool import export_blind_sheets, score_human_audit


def test_export_and_score_blind_audit_sheets(tmp_path: Path) -> None:
    gen_data = {
        "hi": {
            "sys_a": [{"example_id": f"e{i}", "input_text": "प्रश्न", "pred": "उत्तर"} for i in range(6)],
            "sys_b": [{"example_id": f"e{i}", "input_text": "प्रश्न", "pred": "बेहतर उत्तर"} for i in range(6)],
        }
    }
    checks = {
        "hi": [{"task": "nli", "example_id": f"c{i}", "input_text": "prem", "gold": "entailment"} for i in range(6)]
    }
    exp = export_blind_sheets(gen_data, checks, tmp_path, gen_rows_per_lang=8, label_rows_per_lang=4, seed=42)
    assert exp["row_counts"]["gen_hi"] == 8
    assert exp["row_counts"]["label_hi"] == 4

    # Fill simulated ratings for both raters to test kappa/Spearman scoring math.
    gp = tmp_path / "blind_gen_eval_hi.csv"
    rows = list(csv.DictReader(gp.open("r", encoding="utf-8")))
    for i, r in enumerate(rows):
        v = 2 + (i % 4)
        r["rater1_fluency_1_5"] = str(v)
        r["rater2_fluency_1_5"] = str(v)
        r["rater1_adequacy_1_5"] = str(min(5, v + 1))
        r["rater2_adequacy_1_5"] = str(min(5, v + 1))
    with gp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lp = tmp_path / "blind_label_check_hi.csv"
    lrows = list(csv.DictReader(lp.open("r", encoding="utf-8")))
    for i, r in enumerate(lrows):
        v = str(i % 2)
        r["rater1_label_correct_0_1"] = v
        r["rater2_label_correct_0_1"] = v
    with lp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lrows[0].keys()))
        w.writeheader()
        w.writerows(lrows)

    scored = score_human_audit(tmp_path, exp["key_path"], langs=("hi",), n_boot=100, seed=42)
    assert scored["generation_agreement_by_lang"]["hi"]["fluency_weighted_kappa"] == 1.0
    assert scored["label_check_by_lang"]["hi"]["percent_agreement"] == 1.0
    assert set(scored["unblinded_system_ratings"].keys()) == {"sys_a", "sys_b"}
