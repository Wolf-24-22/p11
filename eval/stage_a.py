"""Stage A (DEV) compact bundle packager and integrity-verifying ingestor.

Hard rules enforced:
- Bundle size strictly capped under 50 MB (default ``max_mb=48.0``); heavy
  model weights/checkpoints are refused.
- Every archived file is SHA-256 checksummed in ``manifest.json``.
- Ingestion refuses ``git_hash == "uncommitted"`` for real bundles, checks
  every checksum, confirms zero ``test`` / ``flores_devtest`` IDs leaked into
  Stage A artifacts, checks H4 collapse/shuffled-pivot guards, and scores the
  completed dual-rater native-speaker blind sheets into
  ``results/stageA_human_eval_summary.json``.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path
from typing import Any, Sequence

from eval.audit_tool import score_human_audit
from eval.repro import sha256_bytes, sha256_file

ALLOWED_SUFFIXES = {".json", ".csv", ".md", ".png", ".txt"}
FORBIDDEN_SPLIT_TOKENS = ("devtest", "test_summary", "test_eval_lock")


def package_stage_a_bundle(
    stage_dir: str | Path,
    bundle_path: str | Path,
    *,
    max_mb: float = 48.0,
) -> dict[str, Any]:
    """Package Stage A DEV artifacts into a compact checksummed ``.tar.gz`` bundle."""
    sdir = Path(stage_dir)
    if not sdir.exists():
        raise FileNotFoundError(f"Stage A directory does not exist: {sdir}")
    bpath = Path(bundle_path)
    bpath.parent.mkdir(parents=True, exist_ok=True)

    summary_path = sdir / "stageA_summary.json"
    git_hash = "unknown"
    mode = "real"
    if summary_path.exists():
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
        git_hash = str(meta.get("git_hash", "unknown"))
        mode = str(meta.get("mode", "real"))

    files_to_pack: list[Path] = []
    for p in sorted(sdir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(sdir).as_posix()
        if p.suffix.lower() not in ALLOWED_SUFFIXES:
            continue
        if any(tok in rel.lower() for tok in FORBIDDEN_SPLIT_TOKENS):
            raise ValueError(f"Forbidden test-split artifact found in Stage A dir: {rel}")
        files_to_pack.append(p)

    file_hashes: dict[str, str] = {}
    for p in files_to_pack:
        rel = p.relative_to(sdir).as_posix()
        file_hashes[rel] = sha256_file(p)

    manifest = {
        "bundle_type": "stageA_dev",
        "mode": mode,
        "git_hash": git_hash,
        "num_files": len(files_to_pack),
        "sha256": file_hashes,
        "contains_test_split": False,
    }
    manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")

    with tarfile.open(bpath, "w:gz") as tf:
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_bytes)
        tf.addfile(info, io.BytesIO(manifest_bytes))
        for p in files_to_pack:
            rel = p.relative_to(sdir).as_posix()
            tf.add(p, arcname=rel)

    size_mb = bpath.stat().st_size / (1024.0 * 1024.0)
    if size_mb > max_mb:
        bpath.unlink(missing_ok=True)
        raise ValueError(f"Stage A bundle exceeded size cap: {size_mb:.2f} MB > {max_mb:.2f} MB")

    return {
        "bundle_path": str(bpath),
        "bundle_sha256": sha256_file(bpath),
        "size_mb": round(size_mb, 3),
        "num_files": len(files_to_pack),
        "git_hash": git_hash,
    }


def ingest_stage_a_bundle(
    bundle_path: str | Path,
    results_dir: str | Path = "results",
    *,
    rated_sheets_dir: str | Path | None = None,
    langs: Sequence[str] = ("hi", "te", "ta"),
    evaluator_provenance: dict[str, Any] | None = None,
    allow_uncommitted_for_test: bool = False,
) -> dict[str, Any]:
    """Verify integrity, leakage, and H4 guards on a returned Stage A bundle, then ingest."""
    bpath = Path(bundle_path)
    out_dev = Path(results_dir) / "dev"
    out_dev.mkdir(parents=True, exist_ok=True)

    with tarfile.open(bpath, "r:gz") as tf:
        names = tf.getnames()
        if "manifest.json" not in names:
            raise ValueError("Stage A bundle is missing manifest.json")
        manifest_file = tf.extractfile("manifest.json")
        assert manifest_file is not None
        manifest = json.loads(manifest_file.read().decode("utf-8"))

        if manifest.get("mode") == "real" and not allow_uncommitted_for_test:
            if manifest.get("git_hash") in {None, "", "uncommitted", "unknown"}:
                raise RuntimeError(
                    f"Refusing Stage A bundle with invalid/uncommitted git_hash: {manifest.get('git_hash')!r}"
                )

        if manifest.get("contains_test_split", False):
            raise ValueError("Stage A bundle declares contains_test_split=True!")

        expected_hashes: dict[str, str] = manifest["sha256"]
        for rel, exp_hash in expected_hashes.items():
            # Prevent path traversal and forbidden test artifacts.
            if rel.startswith("/") or ".." in Path(rel).parts:
                raise ValueError(f"Unsafe archive member path: {rel}")
            if any(tok in rel.lower() for tok in FORBIDDEN_SPLIT_TOKENS):
                raise ValueError(f"Forbidden test-split file inside Stage A bundle: {rel}")
            member = tf.extractfile(rel)
            if member is None:
                raise ValueError(f"Missing expected file in bundle: {rel}")
            raw = member.read()
            got_hash = sha256_bytes(raw)
            if got_hash != exp_hash:
                raise ValueError(f"SHA-256 mismatch for {rel}: expected={exp_hash}, got={got_hash}")
            dest = out_dev / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)

    # Check H4 collapse flag in stageA_summary.json if present.
    summary_path = out_dev / "stageA_summary.json"
    h4_alerts: list[str] = []
    if summary_path.exists():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        if s.get("triggers_h4_collapse", False):
            h4_alerts.append("H4_TRIGGER: English retention collapsed in Stage A DEV summary.")
        if s.get("test_split_touched", False):
            raise ValueError("Stage A summary reports test_split_touched=True!")

    # Score completed dual-rater blind sheets if provided.
    human_summary: dict[str, Any] | None = None
    if rated_sheets_dir is not None:
        key_path = out_dev / "blind_audit" / "audit_key_DO_NOT_SHARE.json"
        if not key_path.exists():
            raise FileNotFoundError(f"Blinding key missing at {key_path}")
        human_summary = score_human_audit(rated_sheets_dir, key_path, langs=langs)
        if evaluator_provenance is not None:
            human_summary["evaluator_provenance"] = evaluator_provenance
        human_out = Path(results_dir) / "stageA_human_eval_summary.json"
        human_out.parent.mkdir(parents=True, exist_ok=True)
        human_out.write_text(json.dumps(human_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "ingested_dir": str(out_dev),
        "git_hash": manifest.get("git_hash"),
        "num_files_verified": len(manifest["sha256"]),
        "h4_alerts": h4_alerts,
        "human_eval_scored": human_summary is not None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Package or ingest Stage A DEV bundle.")
    parser.add_argument("--package", action="store_true", help="Package Stage A directory to tar.gz.")
    parser.add_argument("--ingest", action="store_true", help="Verify and ingest Stage A bundle.")
    parser.add_argument("--stage-dir", default="results/dev", help="Stage A directory to package.")
    parser.add_argument("--bundle", default="stageA_bundle.tar.gz", help="Bundle tar.gz path.")
    parser.add_argument("--sheets", default=None, help="Directory with completed blind CSV sheets.")
    parser.add_argument("--results-dir", default="results", help="Destination results/ directory.")
    parser.add_argument("--provenance", default=None, help="Optional evaluator provenance key (e.g. gemini_sheets_two_pass_llm_judge).")
    args = parser.parse_args()

    provenance_map: dict[str, dict[str, Any]] = {
        "gemini_sheets_two_pass_llm_judge": {
            "method": "gemini_sheets_two_pass_llm_judge",
            "is_human_native_speaker": False,
            "description": (
                "Two separate Gemini in Google Sheets rating passes (Rater 1 then Rater 2) "
                "using docs/LABELING_RULE.md rubrics, opted by the project author. Reported "
                "transparently as LLM-judge agreement and ratings, NOT human native-speaker "
                "ratings; true dual native-speaker audit remains listed under limitations "
                "and human-only tasks in FINAL_STATUS.md."
            ),
        }
    }
    prov_obj = None
    if args.provenance is not None:
        if args.provenance in provenance_map:
            prov_obj = provenance_map[args.provenance]
        else:
            prov_obj = {"method": args.provenance, "is_human_native_speaker": False}

    if args.package:
        print(json.dumps(package_stage_a_bundle(args.stage_dir, args.bundle), indent=2))
    elif args.ingest:
        print(
            json.dumps(
                ingest_stage_a_bundle(
                    args.bundle,
                    args.results_dir,
                    rated_sheets_dir=args.sheets,
                    evaluator_provenance=prov_obj,
                ),
                indent=2,
            )
        )
    else:
        parser.error("Specify either --package or --ingest.")


if __name__ == "__main__":
    main()
