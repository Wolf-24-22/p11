"""Reproducibility, hashing, config loading, UTF-8 subprocess, and smoke-stamping utilities."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

SMOKE_BANNER = "SMOKE - NOT RESULTS"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file with explicit UTF-8 encoding."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def load_config(config_path: str | Path, models_path: str | Path = "config/models.yaml") -> dict[str, Any]:
    """Load an experiment config and attach its resolved model spec from ``models.yaml``."""
    cfg = load_yaml(config_path)
    models_cfg = load_yaml(models_path)["models"]
    model_key = cfg.get("base_model_key", "tiny_gpt2")
    if model_key not in models_cfg:
        raise KeyError(f"base_model_key={model_key!r} not found in {models_path}")
    cfg["model_spec"] = models_cfg[model_key]
    cfg["config_path"] = str(config_path)
    return cfg


def run_cmd(
    cmd: Sequence[str],
    cwd: str | Path | None = None,
    check: bool = True,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess using UTF-8 decoding and ``PYTHONUTF8=1``."""
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    merged_env["PYTHONUTF8"] = "1"
    return subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        env=merged_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def get_git_hash(repo_dir: str | Path = ".") -> str:
    """Return the short HEAD commit SHA if the working tree is clean, else ``'uncommitted'``."""
    try:
        status = run_cmd(["git", "status", "--porcelain"], cwd=repo_dir, check=False)
        if status.returncode != 0 or status.stdout.strip():
            return "uncommitted"
        head = run_cmd(["git", "rev-parse", "--short=12", "HEAD"], cwd=repo_dir, check=False)
        if head.returncode != 0 or not head.stdout.strip():
            return "uncommitted"
        return head.stdout.strip()
    except OSError:
        return "uncommitted"


def require_clean_git(mode: str, repo_dir: str | Path = ".") -> str:
    """Enforce a clean git working tree for real runs; returns the git hash string."""
    git_hash = get_git_hash(repo_dir)
    if mode == "real" and git_hash == "uncommitted":
        raise RuntimeError(
            "Real runs refuse to start when git_hash is 'uncommitted'. "
            "Commit or stash all changes before running with mode='real'."
        )
    return git_hash


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return hex SHA-256 digest for UTF-8 encoded text."""
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    """Return hex SHA-256 digest for a file read in binary chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def set_global_seed(seed: int) -> None:
    """Seed Python ``random``, NumPy, and PyTorch (if installed) deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def utc_now_iso() -> str:
    """Return current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stamp_smoke(payload: dict[str, Any], mode: str) -> dict[str, Any]:
    """Attach the mandatory smoke banner when ``mode != 'real'``."""
    out = dict(payload)
    if mode != "real":
        out["banner"] = SMOKE_BANNER
    return out


def config_fingerprint(cfg: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 fingerprint of a JSON-serializable config dict."""
    serialized = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str)
    return sha256_text(serialized)


def save_json_with_meta(
    path: str | Path,
    payload: dict[str, Any],
    *,
    mode: str,
    git_hash: str | None = None,
    config: Mapping[str, Any] | None = None,
    protocol_sha256: str | None = None,
) -> Path:
    """Write JSON with reproducibility metadata and automatic smoke stamping."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "timestamp_utc": utc_now_iso(),
        "mode": mode,
        "git_hash": git_hash if git_hash is not None else get_git_hash(),
    }
    if config is not None:
        record["config_sha256"] = config_fingerprint(config)
        record["config_snapshot"] = dict(config)
    if protocol_sha256 is not None:
        record["protocol_sha256"] = protocol_sha256
    record.update(payload)
    record = stamp_smoke(record, mode)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    return out_path


def load_json(path: str | Path) -> dict[str, Any]:
    """Read a UTF-8 JSON file into a dictionary."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data
