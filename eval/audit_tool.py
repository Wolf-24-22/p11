"""Blind native-speaker evaluation sheet exporter and dual-rater agreement scorer."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from eval.stats import bootstrap_ci


def export_blind_sheets(
    gen_outputs_by_lang_system: Mapping[str, Mapping[str, Sequence[dict[str, Any]]]],
    task_checks_by_lang: Mapping[str, Sequence[dict[str, Any]]],
    out_dir: str | Path,
    *,
    gen_rows_per_lang: int = 100,
    label_rows_per_lang: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Export shuffled blind CSV sheets for two native speakers per language.

    System names are replaced by opaque codes (``SYS_01``, ``SYS_02``, ...) and
    the mapping is written ONLY to ``audit_key_DO_NOT_SHARE.json``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Collect all systems across languages and assign randomized opaque codes.
    all_systems = sorted({s for lang_map in gen_outputs_by_lang_system.values() for s in lang_map.keys()})
    shuffled_sys = list(all_systems)
    rng.shuffle(shuffled_sys)
    system_to_code = {s: f"SYS_{i + 1:02d}" for i, s in enumerate(shuffled_sys)}
    code_to_system = {v: k for k, v in system_to_code.items()}

    exported_files: dict[str, str] = {}
    row_counts: dict[str, int] = {}

    for lang, sys_map in sorted(gen_outputs_by_lang_system.items()):
        pool: list[dict[str, Any]] = []
        for sys_name, preds in sorted(sys_map.items()):
            code = system_to_code[sys_name]
            for p in preds:
                pool.append(
                    {
                        "lang": lang,
                        "system_code": code,
                        "example_id": str(p.get("example_id", "")),
                        "input_snippet": str(p.get("input_text", ""))[:300].replace("\n", " "),
                        "system_output": str(p.get("pred", "")).replace("\n", " "),
                    }
                )
        rng.shuffle(pool)
        selected = pool[:gen_rows_per_lang]
        gen_path = out / f"blind_gen_eval_{lang}.csv"
        fieldnames = [
            "item_id", "lang", "system_code", "example_id", "input_snippet",
            "system_output", "rater1_fluency_1_5", "rater1_adequacy_1_5",
            "rater2_fluency_1_5", "rater2_adequacy_1_5", "notes",
        ]
        with gen_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for idx, item in enumerate(selected, start=1):
                writer.writerow(
                    {
                        "item_id": f"{lang}_gen_{idx:03d}",
                        **item,
                        "rater1_fluency_1_5": "",
                        "rater1_adequacy_1_5": "",
                        "rater2_fluency_1_5": "",
                        "rater2_adequacy_1_5": "",
                        "notes": "",
                    }
                )
        exported_files[f"gen_{lang}"] = str(gen_path)
        row_counts[f"gen_{lang}"] = len(selected)

    for lang, items in sorted(task_checks_by_lang.items()):
        pool_l = list(items)
        rng.shuffle(pool_l)
        selected_l = pool_l[:label_rows_per_lang]
        lbl_path = out / f"blind_label_check_{lang}.csv"
        fieldnames_l = [
            "check_id", "lang", "task", "example_id", "input_snippet",
            "gold_reference", "rater1_label_correct_0_1", "rater2_label_correct_0_1", "notes",
        ]
        with lbl_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames_l)
            writer.writeheader()
            for idx, ex in enumerate(selected_l, start=1):
                writer.writerow(
                    {
                        "check_id": f"{lang}_lbl_{idx:03d}",
                        "lang": lang,
                        "task": str(ex.get("task", "")),
                        "example_id": str(ex.get("example_id", "")),
                        "input_snippet": str(ex.get("input_text", ""))[:300].replace("\n", " "),
                        "gold_reference": str(ex.get("gold", "")).replace("\n", " "),
                        "rater1_label_correct_0_1": "",
                        "rater2_label_correct_0_1": "",
                        "notes": "",
                    }
                )
        exported_files[f"label_{lang}"] = str(lbl_path)
        row_counts[f"label_{lang}"] = len(selected_l)

    key_path = out / "audit_key_DO_NOT_SHARE.json"
    with key_path.open("w", encoding="utf-8") as f:
        json.dump({"code_to_system": code_to_system, "system_to_code": system_to_code}, f, indent=2, ensure_ascii=False)

    return {
        "key_path": str(key_path),
        "exported_files": exported_files,
        "row_counts": row_counts,
        "num_systems": len(all_systems),
    }


def _safe_weighted_kappa(r1: Sequence[int], r2: Sequence[int]) -> float:
    if len(r1) < 2:
        return 0.0
    if len(set(r1)) == 1 and len(set(r2)) == 1 and r1[0] == r2[0]:
        return 1.0
    val = cohen_kappa_score(r1, r2, weights="quadratic")
    return 0.0 if np.isnan(val) else float(val)


def _safe_spearman(r1: Sequence[int], r2: Sequence[int]) -> float:
    if len(r1) < 2 or np.std(r1) == 0 or np.std(r2) == 0:
        return 1.0 if list(r1) == list(r2) and len(r1) > 0 else 0.0
    val = spearmanr(r1, r2).statistic
    return 0.0 if np.isnan(val) else float(val)


def _safe_binary_kappa(r1: Sequence[int], r2: Sequence[int]) -> float:
    if len(r1) < 2:
        return 0.0
    if len(set(r1)) == 1 and len(set(r2)) == 1 and r1[0] == r2[0]:
        return 1.0
    val = cohen_kappa_score(r1, r2)
    return 0.0 if np.isnan(val) else float(val)


def _parse_int_in_range(raw: str, lo: int, hi: int, col: str, path: Path, row_id: str) -> int:
    s = raw.strip()
    if s == "":
        raise ValueError(f"Missing rating in {path.name} row={row_id} col={col}")
    val = int(float(s))
    if not (lo <= val <= hi):
        raise ValueError(f"Rating {val} out of [{lo}, {hi}] in {path.name} row={row_id} col={col}")
    return val


def score_human_audit(
    sheets_dir: str | Path,
    key_path: str | Path,
    *,
    langs: Sequence[str] = ("hi", "te", "ta"),
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate completed dual-rater blind sheets, compute agreement, and unblind scores."""
    sdir = Path(sheets_dir)
    with Path(key_path).open("r", encoding="utf-8") as f:
        code_to_system: dict[str, str] = json.load(f)["code_to_system"]

    gen_summary: dict[str, Any] = {}
    label_summary: dict[str, Any] = {}
    per_system_flu: dict[str, list[float]] = {}
    per_system_adq: dict[str, list[float]] = {}
    all_f1, all_f2, all_a1, all_a2 = [], [], [], []

    for lang in langs:
        gp = sdir / f"blind_gen_eval_{lang}.csv"
        if gp.exists():
            f1, f2, a1, a2 = [], [], [], []
            with gp.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    rid = row["item_id"]
                    rf1 = _parse_int_in_range(row["rater1_fluency_1_5"], 1, 5, "rater1_fluency_1_5", gp, rid)
                    rf2 = _parse_int_in_range(row["rater2_fluency_1_5"], 1, 5, "rater2_fluency_1_5", gp, rid)
                    ra1 = _parse_int_in_range(row["rater1_adequacy_1_5"], 1, 5, "rater1_adequacy_1_5", gp, rid)
                    ra2 = _parse_int_in_range(row["rater2_adequacy_1_5"], 1, 5, "rater2_adequacy_1_5", gp, rid)
                    f1.append(rf1); f2.append(rf2); a1.append(ra1); a2.append(ra2)
                    all_f1.append(rf1); all_f2.append(rf2); all_a1.append(ra1); all_a2.append(ra2)
                    sys_name = code_to_system.get(row["system_code"], row["system_code"])
                    per_system_flu.setdefault(sys_name, []).append(0.5 * (rf1 + rf2))
                    per_system_adq.setdefault(sys_name, []).append(0.5 * (ra1 + ra2))
            gen_summary[lang] = {
                "n_rows": len(f1),
                "fluency_weighted_kappa": _safe_weighted_kappa(f1, f2),
                "fluency_spearman": _safe_spearman(f1, f2),
                "adequacy_weighted_kappa": _safe_weighted_kappa(a1, a2),
                "adequacy_spearman": _safe_spearman(a1, a2),
            }

        lp = sdir / f"blind_label_check_{lang}.csv"
        if lp.exists():
            l1, l2 = [], []
            with lp.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    rid = row["check_id"]
                    l1.append(_parse_int_in_range(row["rater1_label_correct_0_1"], 0, 1, "rater1_label_correct_0_1", lp, rid))
                    l2.append(_parse_int_in_range(row["rater2_label_correct_0_1"], 0, 1, "rater2_label_correct_0_1", lp, rid))
            exact = sum(1 for x, y in zip(l1, l2) if x == y) / max(len(l1), 1)
            est_acc = (sum(l1) + sum(l2)) / max(2 * len(l1), 1)
            label_summary[lang] = {
                "n_rows": len(l1),
                "cohen_kappa": _safe_binary_kappa(l1, l2),
                "percent_agreement": exact,
                "estimated_label_accuracy": est_acc,
            }

    unblinded: dict[str, Any] = {}
    for sys_name in sorted(per_system_flu.keys()):
        unblinded[sys_name] = {
            "n_ratings": len(per_system_flu[sys_name]),
            "fluency": bootstrap_ci(per_system_flu[sys_name], n_boot=n_boot, seed=seed),
            "adequacy": bootstrap_ci(per_system_adq[sys_name], n_boot=n_boot, seed=seed),
        }

    return {
        "generation_agreement_by_lang": gen_summary,
        "pooled_generation_agreement": {
            "n_rows": len(all_f1),
            "fluency_weighted_kappa": _safe_weighted_kappa(all_f1, all_f2),
            "fluency_spearman": _safe_spearman(all_f1, all_f2),
            "adequacy_weighted_kappa": _safe_weighted_kappa(all_a1, all_a2),
            "adequacy_spearman": _safe_spearman(all_a1, all_a2),
        },
        "label_check_by_lang": label_summary,
        "unblinded_system_ratings": unblinded,
    }
