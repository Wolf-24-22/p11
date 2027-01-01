"""Offline unit tests for eval.stage_b bundle packager and integrity/protocol checks."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from eval.stage_b import ingest_stage_b_bundle, package_stage_b_bundle


def _populate_fake_stage_b_dir(
    stage_dir: Path,
    *,
    git_hash: str = "abc123def456",
    protocol_sha256: str = "deadbeef" * 8,
    mode: str = "real",
) -> None:
    (stage_dir / "tables").mkdir(parents=True, exist_ok=True)
    (stage_dir / "figures").mkdir(parents=True, exist_ok=True)
    (stage_dir / "tables" / "table_test_factorial_main.csv").write_text("col\n1\n", encoding="utf-8")
    (stage_dir / "figures" / "fig_test_factorial_interaction.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (stage_dir / "seed_42_arm_original_cache.json").write_text('{"huge": true}\n', encoding="utf-8")
    (stage_dir / "test_summary.json").write_text(
        json.dumps(
            {
                "mode": mode,
                "git_hash": git_hash,
                "protocol_sha256": protocol_sha256,
                "split": "test",
            }
        ),
        encoding="utf-8",
    )
    (stage_dir / "test_eval_lock.json").write_text(
        json.dumps(
            {
                "locked": True,
                "completed": True,
                "git_hash": git_hash,
                "protocol_sha256": protocol_sha256,
            }
        ),
        encoding="utf-8",
    )


def test_stage_b_package_ingest_and_guards(tmp_path: Path) -> None:
    proto_hash = "0123456789abcdef" * 4
    freeze_path = tmp_path / "protocol_freeze.json"
    freeze_path.write_text(json.dumps({"protocol_sha256": proto_hash}), encoding="utf-8")

    stage_dir = tmp_path / "stageB_out"
    _populate_fake_stage_b_dir(stage_dir, git_hash="abc123def456", protocol_sha256=proto_hash)
    bundle = tmp_path / "stageB_bundle.tar.gz"
    info = package_stage_b_bundle(stage_dir, bundle)
    assert info["size_mb"] < 5.0
    assert info["protocol_sha256"] == proto_hash

    # Raw per-seed cache must be excluded from bundle.
    with tarfile.open(bundle, "r:gz") as tf:
        assert "seed_42_arm_original_cache.json" not in tf.getnames()
        assert "test_eval_lock.json" in tf.getnames()

    res_dir = tmp_path / "results"
    ing = ingest_stage_b_bundle(bundle, res_dir, freeze_path=freeze_path)
    assert ing["protocol_sha256"] == proto_hash
    assert ing["lock_mirrored"] is True
    assert (res_dir / "test" / "test_summary.json").exists()
    assert (res_dir / "test_eval_lock.json").exists()

    # Wrong protocol_sha256 must be rejected.
    wrong_proto = tmp_path / "wrong_proto"
    _populate_fake_stage_b_dir(wrong_proto, git_hash="abc123def456", protocol_sha256="f" * 64)
    wrong_bundle = tmp_path / "wrong_proto.tar.gz"
    package_stage_b_bundle(wrong_proto, wrong_bundle)
    with pytest.raises(PermissionError, match="SHA-256 mismatch"):
        ingest_stage_b_bundle(wrong_bundle, tmp_path / "res2", freeze_path=freeze_path)

    # Uncommitted git_hash must be rejected in real mode.
    bad_git = tmp_path / "bad_git"
    _populate_fake_stage_b_dir(bad_git, git_hash="uncommitted", protocol_sha256=proto_hash)
    bad_bundle = tmp_path / "bad_git.tar.gz"
    package_stage_b_bundle(bad_git, bad_bundle)
    with pytest.raises(RuntimeError, match="uncommitted"):
        ingest_stage_b_bundle(bad_bundle, tmp_path / "res3", freeze_path=freeze_path)

    # Tampered file checksum inside archive must be rejected.
    tampered = tmp_path / "tampered.tar.gz"
    with tarfile.open(bundle, "r:gz") as src, tarfile.open(tampered, "w:gz") as dst:
        for m in src.getmembers():
            data = src.extractfile(m).read()
            if m.name == "tables/table_test_factorial_main.csv":
                data = b"TAMPERED\n"
            m.size = len(data)
            dst.addfile(m, io.BytesIO(data))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ingest_stage_b_bundle(tampered, tmp_path / "res4", freeze_path=freeze_path)
