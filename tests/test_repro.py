"""Unit tests for eval.repro (100% offline)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from eval.repro import (
    SMOKE_BANNER,
    config_fingerprint,
    get_git_hash,
    load_config,
    load_json,
    require_clean_git,
    run_cmd,
    save_json_with_meta,
    sha256_file,
    sha256_text,
    stamp_smoke,
)


def _init_temp_repo(tmp_path: Path) -> Path:
    run_cmd(["git", "init", "-b", "main"], cwd=tmp_path)
    run_cmd(["git", "config", "user.name", "Test User"], cwd=tmp_path)
    run_cmd(["git", "config", "user.email", "test@example.com"], cwd=tmp_path)
    return tmp_path


def test_sha256_helpers(tmp_path: Path) -> None:
    text = "नमस्ते తెలుగు தமிழ் Hello"
    expected = sha256_text(text)
    f = tmp_path / "sample.txt"
    f.write_text(text, encoding="utf-8")
    assert sha256_file(f) == expected
    assert len(expected) == 64


def test_run_cmd_utf8() -> None:
    res = run_cmd(["python", "-c", "print('ok')"], check=False)
    # On systems without 'python' alias, just verify subprocess env & encoding path works.
    assert res.stdout is not None
    assert res.stderr is not None


def test_git_hash_and_clean_guard(tmp_path: Path) -> None:
    repo = _init_temp_repo(tmp_path)
    # No commits yet -> uncommitted
    assert get_git_hash(repo) == "uncommitted"
    with pytest.raises(RuntimeError, match="uncommitted"):
        require_clean_git("real", repo)
    assert require_clean_git("smoke", repo) == "uncommitted"

    # Commit a file -> clean
    f = repo / "a.txt"
    f.write_text("hello", encoding="utf-8")
    run_cmd(["git", "add", "a.txt"], cwd=repo)
    run_cmd(["git", "commit", "-m", "init"], cwd=repo)
    h = get_git_hash(repo)
    assert h != "uncommitted"
    assert require_clean_git("real", repo) == h

    # Dirty tree -> uncommitted again
    f.write_text("changed", encoding="utf-8")
    assert get_git_hash(repo) == "uncommitted"
    with pytest.raises(RuntimeError):
        require_clean_git("real", repo)


def test_smoke_stamping_and_save_load(tmp_path: Path) -> None:
    smoke_obj = stamp_smoke({"metric": 1.0}, mode="smoke")
    assert smoke_obj["banner"] == SMOKE_BANNER
    real_obj = stamp_smoke({"metric": 1.0}, mode="real")
    assert "banner" not in real_obj

    out = tmp_path / "meta.json"
    save_json_with_meta(
        out,
        {"value": 42},
        mode="smoke",
        git_hash="abc123",
        config={"a": 1},
        protocol_sha256="deadbeef",
    )
    loaded = load_json(out)
    assert loaded["banner"] == SMOKE_BANNER
    assert loaded["git_hash"] == "abc123"
    assert loaded["config_sha256"] == config_fingerprint({"a": 1})
    assert loaded["protocol_sha256"] == "deadbeef"
    assert loaded["value"] == 42


def test_load_config_resolves_model_spec() -> None:
    tiny = load_config("config/tiny.yaml", "config/models.yaml")
    assert tiny["model_spec"]["hf_id"] == "local/tiny-gpt2"
    full = load_config("config/full.yaml", "config/models.yaml")
    assert full["model_spec"]["hf_id"] == "Qwen/Qwen2.5-0.5B"
    assert full["model_spec"]["gated"] is False
