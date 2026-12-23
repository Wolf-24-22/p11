"""Offline unit tests for eval.stage_a bundle packager, integrity checks, and notebook validity."""

from __future__ import annotations

import ast
import csv
import json
import tarfile
from pathlib import Path

import nbformat
import pytest

from eval.audit_tool import export_blind_sheets
from eval.stage_a import ingest_stage_a_bundle, package_stage_a_bundle


def _populate_fake_stage_dir(stage_dir: Path, git_hash: str = "abc123def456") -> dict[str, str]:
    (stage_dir / "tables").mkdir(parents=True, exist_ok=True)
    (stage_dir / "figures").mkdir(parents=True, exist_ok=True)
    (stage_dir / "tables" / "table_factorial_main.csv").write_text("col\n1\n", encoding="utf-8")
    (stage_dir / "figures" / "fig_test.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (stage_dir / "stageA_summary.json").write_text(
        json.dumps({"mode": "real", "git_hash": git_hash, "test_split_touched": False, "triggers_h4_collapse": False}),
        encoding="utf-8",
    )
    gen = {
        l: {"sys_a": [{"example_id": "e1", "input_text": "q", "pred": "a"}]}
        for l in ("hi", "te", "ta")
    }
    checks = {
        l: [{"task": "nli", "example_id": "c1", "input_text": "p", "gold": "entailment"}]
        for l in ("hi", "te", "ta")
    }
    exp = export_blind_sheets(gen, checks, stage_dir / "blind_audit", gen_rows_per_lang=1, label_rows_per_lang=1, seed=42)
    return exp["exported_files"]


def test_package_and_ingest_round_trip_and_tamper_guards(tmp_path: Path) -> None:
    stage_dir = tmp_path / "stage_out"
    _populate_fake_stage_dir(stage_dir, git_hash="abc123def456")
    bundle = tmp_path / "stageA_bundle.tar.gz"
    info = package_stage_a_bundle(stage_dir, bundle)
    assert info["size_mb"] < 5.0

    # Fill ratings in a separate dir to test H3 scoring during ingest.
    rated_dir = tmp_path / "rated"
    rated_dir.mkdir()
    for l in ("hi", "te", "ta"):
        gp = stage_dir / "blind_audit" / f"blind_gen_eval_{l}.csv"
        rows = list(csv.DictReader(gp.open("r", encoding="utf-8")))
        for r in rows:
            r["rater1_fluency_1_5"] = "4"
            r["rater2_fluency_1_5"] = "4"
            r["rater1_adequacy_1_5"] = "5"
            r["rater2_adequacy_1_5"] = "5"
        with (rated_dir / f"blind_gen_eval_{l}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        lp = stage_dir / "blind_audit" / f"blind_label_check_{l}.csv"
        lrows = list(csv.DictReader(lp.open("r", encoding="utf-8")))
        for r in lrows:
            r["rater1_label_correct_0_1"] = "1"
            r["rater2_label_correct_0_1"] = "1"
        with (rated_dir / f"blind_label_check_{l}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lrows[0].keys()))
            w.writeheader()
            w.writerows(lrows)

    res_dir = tmp_path / "results"
    ing = ingest_stage_a_bundle(bundle, res_dir, rated_sheets_dir=rated_dir)
    assert ing["human_eval_scored"] is True
    assert (res_dir / "stageA_human_eval_summary.json").exists()

    # Uncommitted bundle must be rejected in real mode.
    bad_stage = tmp_path / "bad_stage"
    _populate_fake_stage_dir(bad_stage, git_hash="uncommitted")
    bad_bundle = tmp_path / "bad.tar.gz"
    package_stage_a_bundle(bad_stage, bad_bundle)
    with pytest.raises(RuntimeError, match="uncommitted"):
        ingest_stage_a_bundle(bad_bundle, tmp_path / "res2")

    # Tampered file checksum inside archive must be rejected.
    tampered = tmp_path / "tampered.tar.gz"
    with tarfile.open(bundle, "r:gz") as src, tarfile.open(tampered, "w:gz") as dst:
        for m in src.getmembers():
            data = src.extractfile(m).read()
            if m.name == "tables/table_factorial_main.csv":
                data = b"TAMPERED\n"
            import io
            m.size = len(data)
            dst.addfile(m, io.BytesIO(data))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ingest_stage_a_bundle(tampered, tmp_path / "res3")


def test_notebooks_valid_nbformat_and_ast() -> None:
    for nb_name in ("stageA_colab.ipynb", "stageB_colab.ipynb", "analysis.ipynb"):
        nb_path = Path("notebooks") / nb_name
        if not nb_path.exists():
            continue
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                # Strip notebook magic/shell lines starting with ! or %
                cleaned_lines = [
                    line for line in cell.source.splitlines()
                    if not line.lstrip().startswith(("!", "%"))
                ]
                ast.parse("\n".join(cleaned_lines), filename=f"{nb_name}:cell_{idx}")
