"""Stage B (one-shot TEST) compact bundle packager and integrity-verifying ingestor.

Hard rules enforced:
- Bundle size strictly capped under 50 MB (default ``max_mb=48.0``); heavy
  model weights/checkpoints and raw per-seed caches are excluded.
- Every archived file is SHA-256 checksummed in ``manifest.json``.
- Ingestion refuses ``git_hash == "uncommitted"`` for real bundles, checks
  every checksum, confirms ``manifest["protocol_sha256"]`` matches the local
  frozen ``results/protocol_freeze.json``, and mirrors ``test_eval_lock.json``
  into ``results/test_eval_lock.json`` so the local repo is also locked.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path
from typing import Any

from eval.repro import sha256_bytes, sha256_file

ALLOWED_SUFFIXES = {".json", ".csv", ".md", ".png", ".txt"}


def _is_raw_cache(rel: str) -> bool:
    name = Path(rel).name
    return name.startswith("seed_") and name.endswith("_cache.json")


def package_stage_b_bundle(
    stage_dir: str | Path,
    bundle_path: str | Path,
    *,
    lock_path: str | Path | None = None,
    max_mb: float = 48.0,
) -> dict[str, Any]:
    """Package Stage B one-shot TEST artifacts into a compact checksummed ``.tar.gz`` bundle."""
    sdir = Path(stage_dir)
    if not sdir.exists():
        raise FileNotFoundError(f"Stage B directory does not exist: {sdir}")
    bpath = Path(bundle_path)
    bpath.parent.mkdir(parents=True, exist_ok=True)

    summary_path = sdir / "test_summary.json"
    git_hash = "unknown"
    mode = "real"
    protocol_sha256 = "unknown"
    if summary_path.exists():
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
        git_hash = str(meta.get("git_hash", "unknown"))
        mode = str(meta.get("mode", "real"))
        protocol_sha256 = str(meta.get("protocol_sha256", "unknown"))

    files_to_pack: list[tuple[str, Path]] = []
    seen_arcs: set[str] = set()
    for p in sorted(sdir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(sdir).as_posix()
        if p.suffix.lower() not in ALLOWED_SUFFIXES:
            continue
        if _is_raw_cache(rel):
            continue
        files_to_pack.append((rel, p))
        seen_arcs.add(rel)

    # Include test_eval_lock.json from explicit lock_path or parent dir if not already inside sdir.
    if "test_eval_lock.json" not in seen_arcs:
        candidates = [Path(lock_path)] if lock_path is not None else [sdir.parent / "test_eval_lock.json"]
        for cand in candidates:
            if cand.exists() and cand.is_file():
                files_to_pack.append(("test_eval_lock.json", cand))
                seen_arcs.add("test_eval_lock.json")
                if protocol_sha256 == "unknown":
                    ldata = json.loads(cand.read_text(encoding="utf-8"))
                    protocol_sha256 = str(ldata.get("protocol_sha256", "unknown"))
                break

    file_hashes: dict[str, str] = {rel: sha256_file(p) for rel, p in files_to_pack}

    manifest = {
        "bundle_type": "stageB_test",
        "mode": mode,
        "git_hash": git_hash,
        "protocol_sha256": protocol_sha256,
        "num_files": len(files_to_pack),
        "sha256": file_hashes,
        "contains_test_split": True,
    }
    manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")

    with tarfile.open(bpath, "w:gz") as tf:
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_bytes)
        tf.addfile(info, io.BytesIO(manifest_bytes))
        for rel, p in files_to_pack:
            tf.add(p, arcname=rel)

    size_mb = bpath.stat().st_size / (1024.0 * 1024.0)
    if size_mb > max_mb:
        bpath.unlink(missing_ok=True)
        raise ValueError(f"Stage B bundle exceeded size cap: {size_mb:.2f} MB > {max_mb:.2f} MB")

    return {
        "bundle_path": str(bpath),
        "bundle_sha256": sha256_file(bpath),
        "size_mb": round(size_mb, 3),
        "num_files": len(files_to_pack),
        "git_hash": git_hash,
        "protocol_sha256": protocol_sha256,
    }


def ingest_stage_b_bundle(
    bundle_path: str | Path,
    results_dir: str | Path = "results",
    *,
    freeze_path: str | Path | None = None,
    allow_uncommitted_for_test: bool = False,
) -> dict[str, Any]:
    """Verify integrity, clean git_hash, and frozen protocol_sha256 on a Stage B TEST bundle."""
    bpath = Path(bundle_path)
    res_root = Path(results_dir)
    out_test = res_root / "test"
    out_test.mkdir(parents=True, exist_ok=True)
    fpath = Path(freeze_path) if freeze_path is not None else res_root / "protocol_freeze.json"

    if not fpath.exists():
        raise FileNotFoundError(f"Protocol freeze record missing: {fpath}")
    expected_proto_hash = json.loads(fpath.read_text(encoding="utf-8")).get("protocol_sha256")
    if not expected_proto_hash:
        raise ValueError(f"Missing protocol_sha256 in freeze record: {fpath}")

    with tarfile.open(bpath, "r:gz") as tf:
        names = tf.getnames()
        if "manifest.json" not in names:
            raise ValueError("Stage B bundle is missing manifest.json")
        manifest_file = tf.extractfile("manifest.json")
        assert manifest_file is not None
        manifest = json.loads(manifest_file.read().decode("utf-8"))

        if manifest.get("bundle_type") != "stageB_test":
            raise ValueError(f"Unexpected bundle_type: {manifest.get('bundle_type')!r}")

        if manifest.get("mode") == "real" and not allow_uncommitted_for_test:
            if manifest.get("git_hash") in {None, "", "uncommitted", "unknown"}:
                raise RuntimeError(
                    f"Refusing Stage B bundle with invalid/uncommitted git_hash: {manifest.get('git_hash')!r}"
                )

        bundle_proto_hash = manifest.get("protocol_sha256")
        if bundle_proto_hash != expected_proto_hash:
            raise PermissionError(
                f"Protocol SHA-256 mismatch! bundle={bundle_proto_hash}, freeze={expected_proto_hash}"
            )

        expected_hashes: dict[str, str] = manifest["sha256"]
        for rel, exp_hash in expected_hashes.items():
            if rel.startswith("/") or ".." in Path(rel).parts:
                raise ValueError(f"Unsafe archive member path: {rel}")
            member = tf.extractfile(rel)
            if member is None:
                raise ValueError(f"Missing expected file in bundle: {rel}")
            raw = member.read()
            got_hash = sha256_bytes(raw)
            if got_hash != exp_hash:
                raise ValueError(f"SHA-256 mismatch for {rel}: expected={exp_hash}, got={got_hash}")
            dest = out_test / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)

    # Mirror lock file to results/test_eval_lock.json so local repo records one-shot completion.
    lock_src = out_test / "test_eval_lock.json"
    lock_mirrored = False
    if lock_src.exists():
        (res_root / "test_eval_lock.json").write_bytes(lock_src.read_bytes())
        lock_mirrored = True

    return {
        "ingested_dir": str(out_test),
        "git_hash": manifest.get("git_hash"),
        "protocol_sha256": bundle_proto_hash,
        "num_files_verified": len(manifest["sha256"]),
        "lock_mirrored": lock_mirrored,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Package or ingest Stage B TEST bundle.")
    parser.add_argument("--package", action="store_true", help="Package Stage B directory to tar.gz.")
    parser.add_argument("--ingest", action="store_true", help="Verify and ingest Stage B bundle.")
    parser.add_argument("--stage-dir", default="results/test", help="Stage B directory to package.")
    parser.add_argument("--lock-path", default=None, help="Optional explicit test_eval_lock.json path.")
    parser.add_argument("--bundle", default="stageB_bundle.tar.gz", help="Bundle tar.gz path.")
    parser.add_argument("--freeze-path", default=None, help="Optional override protocol_freeze.json path.")
    parser.add_argument("--results-dir", default="results", help="Destination results/ directory.")
    args = parser.parse_args()

    if args.package:
        print(json.dumps(package_stage_b_bundle(args.stage_dir, args.bundle, lock_path=args.lock_path), indent=2))
    elif args.ingest:
        print(
            json.dumps(
                ingest_stage_b_bundle(args.bundle, args.results_dir, freeze_path=args.freeze_path),
                indent=2,
            )
        )
    else:
        parser.error("Specify either --package or --ingest.")


if __name__ == "__main__":
    main()
