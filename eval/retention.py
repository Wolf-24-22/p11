"""English retention check and H4 collapse detection."""

from __future__ import annotations

from typing import Any, Mapping


def evaluate_english_retention(
    baseline_en: Mapping[str, float],
    candidate_en: Mapping[str, float],
    *,
    max_nlu_drop_pp: float = 2.0,
    max_bpc_increase: float = 0.05,
    collapse_multiplier: float = 3.0,
) -> dict[str, Any]:
    """Check whether English task scores and English BPC stay within regression thresholds.

    Args:
        baseline_en: Dict containing optional keys ``nli_acc`` (0..1), ``qa_f1``
            (0..1), ``summ_chrf_pp`` (0..100), and ``en_bpc`` (lower is better).
        candidate_en: Same keys for the adapted/merged candidate model.
        max_nlu_drop_pp: Allowed drop in percentage points for NLU tasks.
        max_bpc_increase: Allowed increase in English bits per character.
        collapse_multiplier: Multiplier beyond which regression triggers H4 stop.
    """
    deltas: dict[str, float] = {}
    violations: list[str] = []
    collapse_flags: list[str] = []

    for key, scale in [("nli_acc", 100.0), ("qa_f1", 100.0), ("summ_chrf_pp", 1.0)]:
        if key in baseline_en and key in candidate_en:
            # Positive drop_pp means candidate is worse than baseline.
            drop_pp = (float(baseline_en[key]) - float(candidate_en[key])) * scale
            deltas[f"{key}_drop_pp"] = drop_pp
            if drop_pp > max_nlu_drop_pp:
                violations.append(f"{key} dropped by {drop_pp:.2f} pp (> {max_nlu_drop_pp:.2f} pp)")
            if drop_pp > max_nlu_drop_pp * collapse_multiplier:
                collapse_flags.append(f"H4_COLLAPSE: {key} dropped {drop_pp:.2f} pp")

    if "en_bpc" in baseline_en and "en_bpc" in candidate_en:
        bpc_inc = float(candidate_en["en_bpc"]) - float(baseline_en["en_bpc"])
        deltas["en_bpc_increase"] = bpc_inc
        if bpc_inc > max_bpc_increase:
            violations.append(f"en_bpc increased by {bpc_inc:.4f} (> {max_bpc_increase:.4f})")
        if bpc_inc > max(0.25, max_bpc_increase * collapse_multiplier):
            collapse_flags.append(f"H4_COLLAPSE: en_bpc jumped +{bpc_inc:.4f}")

    return {
        "deltas": deltas,
        "max_nlu_drop_pp": max_nlu_drop_pp,
        "max_bpc_increase": max_bpc_increase,
        "passed_retention": len(violations) == 0,
        "violations": violations,
        "triggers_h4_collapse": len(collapse_flags) > 0,
        "collapse_flags": collapse_flags,
    }
