"""One-shot held-out TEST evaluation runner with 5 mandatory freeze guards.

Guards enforced before touching ANY ``test`` or ``flores_devtest`` split:
  1. Clean git working tree (``git_hash != "uncommitted"``) when ``mode == "real"``.
  2. ``docs/PROTOCOL.md`` contains ``STATUS: FROZEN`` AND its SHA-256 matches
     ``results/protocol_freeze.json["protocol_sha256"]``.
  3. Native-speaker audit summary (``results/stageA_human_eval_summary.json``)
     exists when ``mode == "real"``.
  4. One-shot lock file (``results/test_eval_lock.json``) does NOT already exist
     — Test is evaluated ONCE and never rerun with changed settings.
  5. Writes the lock file immediately before evaluating held-out splits and
     stamps ``protocol_sha256`` and ``git_hash`` into every saved test artifact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from data.corpora import build_tiny_corpora, load_monolingual_corpora
from data.parallel import build_tiny_parallel, load_flores_devtest
from data.tasks import build_tiny_tasks, load_nli_split, load_qa_split, load_summarization_split
from eval.lm_bpc import evaluate_bpc
from eval.repro import load_config, require_clean_git, save_json_with_meta, sha256_file
from eval.tasks_eval import evaluate_nli, evaluate_qa, evaluate_summarization
from tokenizer.embed_init import build_tiny_gpt2_model, initialize_extended_embeddings
from tokenizer.extend import reconstruct_extended_tokenizer, to_hf_fast_tokenizer
from tokenizer.metrics import compute_fertility_parity
from tokenizer.train_bpe import build_tiny_base_tokenizer, build_tiny_base_tokenizer_json


def verify_test_guards(
    cfg: dict[str, Any],
    *,
    protocol_path: str | Path | None = None,
    freeze_path: str | Path | None = None,
    human_eval_path: str | Path | None = None,
    test_lock_path: str | Path | None = None,
) -> dict[str, str]:
    """Validate all pre-TEST freeze guards; raise ``RuntimeError`` / ``PermissionError`` on failure."""
    mode = cfg["mode"]
    eval_cfg = cfg["eval"]
    p_path = Path(protocol_path or eval_cfg["protocol_path"])
    f_path = Path(freeze_path or eval_cfg["freeze_path"])
    h_path = Path(human_eval_path or eval_cfg["human_eval_path"])
    l_path = Path(test_lock_path or eval_cfg["test_lock_path"])

    # Guard 1: clean git hash for real runs.
    git_hash = require_clean_git(mode)

    # Guard 2: protocol frozen & SHA-256 hash matches protocol_freeze.json.
    if not p_path.exists():
        raise PermissionError(f"Protocol file missing: {p_path}")
    proto_text = p_path.read_text(encoding="utf-8")
    if "STATUS: FROZEN" not in proto_text:
        raise PermissionError(f"Protocol {p_path} is not frozen (missing 'STATUS: FROZEN').")
    if not f_path.exists():
        raise PermissionError(f"Protocol freeze record missing: {f_path}")
    freeze_data = json.loads(f_path.read_text(encoding="utf-8"))
    proto_hash = sha256_file(p_path)
    if proto_hash != freeze_data.get("protocol_sha256"):
        raise PermissionError(
            f"Protocol SHA-256 mismatch! file={proto_hash}, freeze={freeze_data.get('protocol_sha256')}"
        )

    # Guard 3: human evaluation summary required in real mode.
    if mode == "real" and not h_path.exists():
        raise PermissionError(f"Human evaluation summary missing: {h_path} (complete H3 first).")

    # Guard 4: one-shot lock refuses repeat execution.
    if l_path.exists():
        raise PermissionError(
            f"One-shot TEST lock already exists at {l_path}. Test is evaluated ONCE."
        )

    return {
        "git_hash": git_hash,
        "protocol_sha256": proto_hash,
        "lock_path": str(l_path),
    }


def run_one_shot_test(
    config_path: str | Path,
    *,
    protocol_path: str | Path | None = None,
    freeze_path: str | Path | None = None,
    human_eval_path: str | Path | None = None,
    test_lock_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one-shot evaluation on held-out ``flores_devtest``, task ``test``, and ``lm_test``."""
    cfg = load_config(config_path)
    mode = cfg["mode"]
    guards = verify_test_guards(
        cfg,
        protocol_path=protocol_path,
        freeze_path=freeze_path,
        human_eval_path=human_eval_path,
        test_lock_path=test_lock_path,
    )

    out_root = Path(output_dir) if output_dir is not None else Path(cfg["output_dir"]) / "test"
    out_root.mkdir(parents=True, exist_ok=True)
    lock_path = Path(guards["lock_path"])

    # Guard 5: write one-shot lock BEFORE accessing test data.
    save_json_with_meta(
        lock_path,
        {"locked": True, "reason": "One-shot TEST evaluation initiated."},
        mode=mode,
        git_hash=guards["git_hash"],
        protocol_sha256=guards["protocol_sha256"],
    )

    langs = tuple(cfg["languages"])
    pivot_lang = cfg["pivot_language"]
    device = torch.device("cuda" if torch.cuda.is_available() and not cfg.get("offline", False) else "cpu")
    patch_path = Path(cfg["output_dir"]) / "phase2_intrinsic" / "selected_extension_patch.json"

    if cfg.get("offline", False):
        dc = cfg["data"]
        devtest = build_tiny_parallel(
            int(dc["tiny_dev_tune_size"]), int(dc["tiny_pivot_size"]), int(dc["tiny_devtest_size"])
        )["devtest"]
        corpora_test = build_tiny_corpora(
            int(dc["tiny_corpus_paras_train"]), int(dc["tiny_corpus_paras_dev"]), int(dc["tiny_corpus_paras_test"])
        )["test"]
        raw_tasks = build_tiny_tasks(
            int(dc["tiny_train_per_lang"]), int(dc["tiny_dev_per_lang"]), int(dc["tiny_test_per_lang"])
        )
        tasks_test = {t: raw_tasks[t]["test"] for t in raw_tasks}
        base_fast = build_tiny_base_tokenizer()
        base_json = build_tiny_base_tokenizer_json()
        model_orig = build_tiny_gpt2_model(vocab_size=int(cfg["model_spec"]["vocab_size_config"]), seed=42).to(device)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dc = cfg["data"]
        devtest = load_flores_devtest(cfg["cache_dir"], allow_heldout_devtest=True)
        corpora_test = load_monolingual_corpora(
            list(langs) + [pivot_lang],
            cfg["cache_dir"],
            train_chars_per_lang=cfg["tokenizer"].get("corpus_chars_per_lang"),
            dev_paras_per_lang=int(dc["corpus_dev_paras_per_lang"]),
            test_paras_per_lang=int(dc["corpus_test_paras_per_lang"]),
            include_test=True,
            seed=int(cfg["seeds"][0]),
        )["test"]
        tasks_test = {
            "nli": {l: load_nli_split(l, "test", cfg["cache_dir"], max_examples=int(dc["nli_test_per_lang"]), seed=int(cfg["seeds"][0]), allow_test=True) for l in (pivot_lang,) + langs},
            "qa": {l: load_qa_split(l, "test", cfg["cache_dir"], max_examples=int(dc["qa_test_per_lang"]), seed=int(cfg["seeds"][0]), allow_test=True) for l in (pivot_lang,) + langs},
            "summarization": {l: load_summarization_split(l, "test", max_examples=int(dc["summ_test_per_lang"]), seed=int(cfg["seeds"][0]), allow_test=True) for l in (pivot_lang,) + langs},
        }
        hf_id = cfg["model_spec"]["hf_id"]
        base_fast = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
        tok_cache = Path(cfg["cache_dir"]) / "tokenizers" / f"{cfg['base_model_key']}_tokenizer.json"
        base_json = json.loads(tok_cache.read_text(encoding="utf-8"))
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        try:
            model_orig = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype, device_map={"": str(device)})
        except TypeError:
            model_orig = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=dtype, device_map={"": str(device)})

    ext_tok, _, added_ids, _ = reconstruct_extended_tokenizer(base_json, patch_path)
    ext_fast = to_hf_fast_tokenizer(ext_tok, base_fast)

    parity_orig = compute_fertility_parity(base_fast, devtest, indic_langs=langs, pivot_lang=pivot_lang)
    parity_ext = compute_fertility_parity(ext_fast, devtest, indic_langs=langs, pivot_lang=pivot_lang)

    bpc_orig = {
        l: evaluate_bpc(model_orig, base_fast, corpora_test[l], max_seq_len=int(cfg["train"]["max_seq_len"]), device=device)["bpc"]
        for l in (pivot_lang,) + langs
    }
    task_results: dict[str, dict[str, float]] = {}
    for l in (pivot_lang,) + langs:
        nli = evaluate_nli(model_orig, base_fast, tasks_test["nli"][l], max_seq_len=int(cfg["train"]["max_seq_len"]), device=device)
        qa = evaluate_qa(model_orig, base_fast, tasks_test["qa"][l], max_new_tokens=int(cfg["eval"]["qa_max_new_tokens"]), max_seq_len=int(cfg["train"]["max_seq_len"]), device=device)
        summ = evaluate_summarization(model_orig, base_fast, tasks_test["summarization"][l], max_new_tokens=int(cfg["eval"]["summ_max_new_tokens"]), max_seq_len=int(cfg["train"]["max_seq_len"]), device=device)
        task_results[l] = {
            "nli_acc": nli["accuracy"],
            "qa_f1": qa["f1"],
            "summ_chrf_pp": summ["chrf_pp"],
            "summ_rouge_l": summ["rouge_l"],
        }

    # Verify extended tokenizer loads cleanly onto model without modifying original rows.
    initialize_extended_embeddings(model_orig, base_fast, ext_fast, added_ids, method="subword_mean", seed=int(cfg["seeds"][0]))

    payload = {
        "split": "test",
        "devtest_size": len(devtest),
        "intrinsic_parity_devtest": {"original": parity_orig, "extended": parity_ext},
        "lm_bpc_test_baseline": bpc_orig,
        "baseline_task_test": task_results,
        "one_shot_lock_path": str(lock_path),
    }
    save_json_with_meta(
        out_root / "test_summary.json",
        payload,
        mode=mode,
        git_hash=guards["git_hash"],
        config=cfg,
        protocol_sha256=guards["protocol_sha256"],
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot held-out TEST runner (post-freeze only).")
    parser.add_argument("--config", required=True, help="Config YAML path.")
    args = parser.parse_args()
    run_one_shot_test(args.config)


if __name__ == "__main__":
    main()
