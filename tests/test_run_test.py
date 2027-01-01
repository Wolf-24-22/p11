"""Offline unit tests for eval.run_test one-shot freeze guards and full-factorial TEST outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.repro import load_config, sha256_file
from eval.run_test import run_one_shot_test, verify_test_guards


def test_run_test_guards_and_one_shot_lock(tmp_path: Path) -> None:
    cfg = load_config("config/tiny.yaml")
    proto = tmp_path / "PROTOCOL.md"
    freeze = tmp_path / "protocol_freeze.json"
    human = tmp_path / "human.json"
    lock = tmp_path / "test_eval_lock.json"

    # Unfrozen protocol fails
    proto.write_text("# Protocol\nSTATUS: PRE-FREEZE\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="not frozen"):
        verify_test_guards(cfg, protocol_path=proto, freeze_path=freeze, human_eval_path=human, test_lock_path=lock)

    # Frozen but missing freeze JSON fails
    proto.write_text("# Protocol\nSTATUS: FROZEN\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="freeze record missing"):
        verify_test_guards(cfg, protocol_path=proto, freeze_path=freeze, human_eval_path=human, test_lock_path=lock)

    # Hash mismatch fails
    freeze.write_text(json.dumps({"protocol_sha256": "wrong"}), encoding="utf-8")
    with pytest.raises(PermissionError, match="SHA-256 mismatch"):
        verify_test_guards(cfg, protocol_path=proto, freeze_path=freeze, human_eval_path=human, test_lock_path=lock)

    # Valid freeze succeeds once, writes lock, then refuses second run!
    real_hash = sha256_file(proto)
    freeze.write_text(
        json.dumps(
            {
                "protocol_sha256": real_hash,
                "frozen_pivot_hparams": {
                    "hi": {"gamma": -1.0, "tau": 1.0},
                    "te": {"gamma": 1.0, "tau": 1.2},
                    "ta": {"gamma": -1.0, "tau": 1.0},
                },
            }
        ),
        encoding="utf-8",
    )
    human.write_text(json.dumps({"ok": True}), encoding="utf-8")

    # Ensure Phase 2 smoke patch exists
    from tokenizer.balance import run_phase2_intrinsic
    if not Path("results_smoke/phase2_intrinsic/selected_extension_patch.json").exists():
        run_phase2_intrinsic("config/tiny.yaml")

    test_out = tmp_path / "test_out"
    res = run_one_shot_test(
        "config/tiny.yaml",
        protocol_path=proto,
        freeze_path=freeze,
        human_eval_path=human,
        test_lock_path=lock,
        output_dir=test_out,
    )
    assert res["split"] == "test"
    assert lock.exists()
    assert "d3_interaction_test" in res
    assert len(res["tables"]) == 8
    assert len(res["figures"]) == 3
    summary_disk = json.loads((test_out / "test_summary.json").read_text(encoding="utf-8"))
    assert summary_disk["protocol_sha256"] == real_hash

    lock_disk = json.loads(lock.read_text(encoding="utf-8"))
    assert lock_disk["completed"] is True

    with pytest.raises(PermissionError, match="ONCE"):
        run_one_shot_test(
            "config/tiny.yaml",
            protocol_path=proto,
            freeze_path=freeze,
            human_eval_path=human,
            test_lock_path=lock,
            output_dir=test_out,
        )

    # Even resume_incomplete=True must refuse after completed == True.
    with pytest.raises(PermissionError, match="ONCE"):
        run_one_shot_test(
            "config/tiny.yaml",
            protocol_path=proto,
            freeze_path=freeze,
            human_eval_path=human,
            test_lock_path=lock,
            output_dir=test_out,
            resume_incomplete=True,
        )
