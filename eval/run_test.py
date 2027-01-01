"""One-shot held-out TEST evaluation runner with 5 mandatory freeze guards.

Guards enforced before touching ANY ``test`` or ``flores_devtest`` split:
  1. Clean git working tree (``git_hash != "uncommitted"``) when ``mode == "real"``.
  2. ``docs/PROTOCOL.md`` contains ``STATUS: FROZEN`` AND its SHA-256 matches
     ``results/protocol_freeze.json["protocol_sha256"]``.
  3. Dual-rater audit summary (``results/stageA_human_eval_summary.json``)
     exists when ``mode == "real"``.
  4. One-shot lock file (``results/test_eval_lock.json``) does NOT already exist
     — unless ``resume_incomplete=True`` and the existing lock explicitly has
     ``completed == False`` with the EXACT same ``protocol_sha256`` and
     ``git_hash`` (so a disconnected Colab run can finish without changing settings).
  5. Writes the lock file immediately before evaluating held-out splits, marks
     ``completed=True`` once finished, and stamps ``protocol_sha256`` and
     ``git_hash`` into every saved test artifact.

No hyperparameters are tuned on TEST: pivot ``(gamma, tau)`` per language are
loaded directly from ``results/protocol_freeze.json["frozen_pivot_hparams"]``
and pivot similarity is computed strictly on FLORES ``dev_pivot``.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data.corpora import build_tiny_corpora, load_monolingual_corpora
from data.parallel import build_tiny_parallel, load_flores_dev, load_flores_devtest
from data.tasks import build_tiny_tasks, load_nli_split, load_qa_split, load_summarization_split
from eval.efficiency import measure_efficiency
from eval.lm_bpc import evaluate_bpc
from eval.repro import load_config, require_clean_git, save_json_with_meta, set_global_seed, sha256_file
from eval.retention import evaluate_english_retention
from eval.run_dev import (
    FACTORIAL_METHODS,
    _eval_bundle,
    _fmt_title,
    _load_real_base_tok,
    _load_real_model_and_base_tok,
    _write_table,
)
from eval.stats import aggregate_seed_metrics, bootstrap_ci, compute_d3_interaction, paired_bootstrap_test
from merge.methods import (
    apply_merged_deltas,
    extract_lora_deltas,
    merge_averaging,
    merge_stacking,
    merge_task_arithmetic,
    merge_ties_dare,
)
from merge.pivot_guided import merge_pivot_guided, uniform_pivot_ablation
from merge.pivot_sim import compute_pivot_similarity_by_layer
from tokenizer.embed_init import build_tiny_gpt2_model, initialize_extended_embeddings
from tokenizer.extend import reconstruct_extended_tokenizer, to_hf_fast_tokenizer
from tokenizer.metrics import compute_fertility_parity
from tokenizer.train_bpe import build_tiny_base_tokenizer, build_tiny_base_tokenizer_json
from train.lora_lm import train_lora_language_adapter
from train.task_adapters import train_task_adapter
from train.warmup import run_embedding_warmup


def verify_test_guards(
    cfg: dict[str, Any],
    *,
    protocol_path: str | Path | None = None,
    freeze_path: str | Path | None = None,
    human_eval_path: str | Path | None = None,
    test_lock_path: str | Path | None = None,
    resume_incomplete: bool = False,
) -> dict[str, Any]:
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

    # Guard 3: audit summary required in real mode.
    if mode == "real" and not h_path.exists():
        raise PermissionError(f"Human evaluation summary missing: {h_path} (complete H3 first).")

    # Guard 4: one-shot lock refuses repeat execution (allows resume ONLY for incomplete same-hash run).
    resuming = False
    if l_path.exists():
        if not resume_incomplete:
            raise PermissionError(
                f"One-shot TEST lock already exists at {l_path}. Test is evaluated ONCE."
            )
        lock_data = json.loads(l_path.read_text(encoding="utf-8"))
        if (
            lock_data.get("completed") is False
            and lock_data.get("protocol_sha256") == proto_hash
            and lock_data.get("git_hash") == git_hash
        ):
            resuming = True
        else:
            raise PermissionError(
                f"One-shot TEST lock already exists at {l_path} and cannot be resumed "
                f"(completed={lock_data.get('completed')!r}). Test is evaluated ONCE."
            )

    return {
        "git_hash": git_hash,
        "protocol_sha256": proto_hash,
        "lock_path": str(l_path),
        "resuming": resuming,
        "frozen_pivot_hparams": freeze_data.get("frozen_pivot_hparams", {}),
    }


def _generate_test_figures(
    fig_dir: Path,
    *,
    mode: str,
    parity_orig: Mapping[str, Any],
    parity_ext: Mapping[str, Any],
    factorial_rows: Sequence[dict[str, Any]],
    eff_rows: Sequence[dict[str, Any]],
    langs: Sequence[str],
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Held-out FLORES devtest fertility parity (original vs extended)
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    lx = np.arange(len(langs))
    orig_f = [float(parity_orig["by_lang"].get(l, {}).get("fertility", 0.0)) for l in langs]
    ext_f = [float(parity_ext["by_lang"].get(l, {}).get("fertility", 0.0)) for l in langs]
    ax.bar(lx - 0.18, orig_f, 0.35, label="original tokenizer")
    ax.bar(lx + 0.18, ext_f, 0.35, label="extended tokenizer (frozen)")
    en_f = float(parity_orig["by_lang"].get("en", {}).get("fertility", 0.0))
    if en_f > 0:
        ax.axhline(en_f, color="gray", linestyle=":", label=f"en pivot ({en_f:.2f})")
    ax.set_xticks(lx)
    ax.set_xticklabels([l.upper() for l in langs])
    ax.set_ylabel("Fertility (tokens / word)")
    ax.set_title(_fmt_title("FLORES devtest Fertility (Held-Out One-Shot)", mode))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p1 = fig_dir / "fig_test_parity_devtest.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    saved.append(str(p1))

    # 2. 2x7 Factorial interaction chart on held-out TEST
    methods = list(FACTORIAL_METHODS)
    orig_means, ext_means = [], []
    for m in methods:
        om = [r["composite_mean"] for r in factorial_rows if r["tokenizer_arm"] == "original" and r["method"] == m]
        em = [r["composite_mean"] for r in factorial_rows if r["tokenizer_arm"] == "extended" and r["method"] == m]
        orig_means.append(float(np.mean(om)) if om else 0.0)
        ext_means.append(float(np.mean(em)) if em else 0.0)
    x = np.arange(len(methods))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.bar(x - width / 2, orig_means, width, label="original tokenizer")
    ax.bar(x + width / 2, ext_means, width, label="extended tokenizer (frozen)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Mean composite score (0-1)")
    ax.set_title(_fmt_title("D3 2x7 Factorial: Tokenizer x Merge Method (TEST)", mode))
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p2 = fig_dir / "fig_test_factorial_interaction.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Efficiency & effective context savings on held-out devtest
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.8))
    orig_tps = [next((r["tokens_per_sentence"] for r in eff_rows if r["lang"] == l and r["tokenizer_arm"] == "original"), 0.0) for l in langs]
    ext_tps = [next((r["tokens_per_sentence"] for r in eff_rows if r["lang"] == l and r["tokenizer_arm"] == "extended"), 0.0) for l in langs]
    ax1.bar(lx - 0.18, orig_tps, 0.35, label="original")
    ax1.bar(lx + 0.18, ext_tps, 0.35, label="extended")
    ax1.set_xticks(lx)
    ax1.set_xticklabels([l.upper() for l in langs])
    ax1.set_ylabel("Tokens / sentence")
    ax1.set_title("Tokens per sentence (devtest)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    orig_ctx = [next((r["effective_context_chars"] for r in eff_rows if r["lang"] == l and r["tokenizer_arm"] == "original"), 0.0) for l in langs]
    ext_ctx = [next((r["effective_context_chars"] for r in eff_rows if r["lang"] == l and r["tokenizer_arm"] == "extended"), 0.0) for l in langs]
    ax2.bar(lx - 0.18, orig_ctx, 0.35, label="original")
    ax2.bar(lx + 0.18, ext_ctx, 0.35, label="extended")
    ax2.set_xticks(lx)
    ax2.set_xticklabels([l.upper() for l in langs])
    ax2.set_ylabel("Effective context (chars)")
    ax2.set_title("Effective context capacity (devtest)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle(_fmt_title("Efficiency & Context-Length Savings (TEST)", mode))
    fig.tight_layout()
    p3 = fig_dir / "fig_test_efficiency_context.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def _build_parity_rows(
    parity_orig: Mapping[str, Any],
    parity_ext: Mapping[str, Any],
    langs: Sequence[str],
    pivot_lang: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm, pdata in [("original", parity_orig), ("extended", parity_ext)]:
        by_l = pdata.get("by_lang", {})
        for l in (pivot_lang,) + tuple(langs):
            ld = by_l.get(l, {})
            rows.append(
                {
                    "tokenizer_arm": arm,
                    "lang": l,
                    "fertility_tokens_per_word": round(float(ld.get("fertility", 0.0)), 4),
                    "tokens_per_sentence": round(float(ld.get("tokens_per_sentence", 0.0)), 2),
                    "bytes_per_token": round(float(ld.get("bytes_per_token", 0.0)), 3),
                    "parity_ratio_vs_en": round(float(ld.get("parity_ratio", 1.0)), 4),
                }
            )
    return rows


def run_one_shot_test(
    config_path: str | Path,
    *,
    protocol_path: str | Path | None = None,
    freeze_path: str | Path | None = None,
    human_eval_path: str | Path | None = None,
    test_lock_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    resume_incomplete: bool = False,
) -> dict[str, Any]:
    """Execute one-shot frozen evaluation on held-out ``flores_devtest``, task ``test``, and ``lm_test``."""
    cfg = load_config(config_path)
    mode = cfg["mode"]
    guards = verify_test_guards(
        cfg,
        protocol_path=protocol_path,
        freeze_path=freeze_path,
        human_eval_path=human_eval_path,
        test_lock_path=test_lock_path,
        resume_incomplete=resume_incomplete,
    )

    out_root = Path(output_dir) if output_dir is not None else Path(cfg["output_dir"]) / "test"
    out_root.mkdir(parents=True, exist_ok=True)
    tables_dir = out_root / "tables"
    figs_dir = out_root / "figures"
    lock_path = Path(guards["lock_path"])
    git_hash = str(guards["git_hash"])
    proto_hash = str(guards["protocol_sha256"])

    # Guard 5: write one-shot lock BEFORE accessing ANY test data (unless resuming valid incomplete run).
    if not guards["resuming"]:
        save_json_with_meta(
            lock_path,
            {"locked": True, "completed": False, "reason": "One-shot TEST evaluation initiated."},
            mode=mode,
            git_hash=git_hash,
            protocol_sha256=proto_hash,
        )

    langs = tuple(cfg["languages"])
    pivot_lang = cfg["pivot_language"]
    seeds = [int(s) for s in cfg["seeds"]]
    tr_cfg = cfg["train"]
    mg_cfg = cfg["merge"]
    mspec = cfg["model_spec"]
    n_boot = int(cfg["eval"]["bootstrap_samples"])
    device = torch.device("cuda" if torch.cuda.is_available() and not cfg.get("offline", False) else "cpu")
    delta_dtype = torch.float16 if not cfg.get("offline", False) else torch.float32
    patch_path = Path(cfg["output_dir"]) / "phase2_intrinsic" / "selected_extension_patch.json"

    # Frozen per-language (gamma, tau) — NEVER tuned on TEST.
    raw_frozen_hp: dict[str, dict[str, float]] = dict(guards.get("frozen_pivot_hparams") or {})
    frozen_hp: dict[str, dict[str, float]] = {
        l: {
            "gamma": float(raw_frozen_hp.get(l, {}).get("gamma", 1.0)),
            "tau": float(raw_frozen_hp.get(l, {}).get("tau", 1.0)),
        }
        for l in langs
    }

    if cfg.get("offline", False):
        dc = cfg["data"]
        parallel = build_tiny_parallel(
            int(dc["tiny_dev_tune_size"]), int(dc["tiny_pivot_size"]), int(dc["tiny_devtest_size"])
        )
        dev_pivot = parallel["dev_pivot"]
        devtest = parallel["devtest"]
        corpora = build_tiny_corpora(
            int(dc["tiny_corpus_paras_train"]), int(dc["tiny_corpus_paras_dev"]), int(dc["tiny_corpus_paras_test"])
        )
        raw_tasks = build_tiny_tasks(
            int(dc["tiny_train_per_lang"]), int(dc["tiny_dev_per_lang"]), int(dc["tiny_test_per_lang"])
        )
        tasks_train = {t: raw_tasks[t]["train"] for t in raw_tasks}
        tasks_test = {t: raw_tasks[t]["test"] for t in raw_tasks}
        base_fast = build_tiny_base_tokenizer()
        base_json = build_tiny_base_tokenizer_json()

        def _fresh_base_model(seed: int) -> Any:
            return build_tiny_gpt2_model(vocab_size=int(mspec["vocab_size_config"]), seed=seed).to(device)
    else:
        dc = cfg["data"]
        # Pivot sentences come STRICTLY from FLORES dev_pivot (never devtest/test).
        flores_dev = load_flores_dev(cfg["cache_dir"], dev_tune_size=int(dc["flores_dev_tune_size"]), seed=seeds[0])
        dev_pivot = flores_dev["dev_pivot"]
        devtest = load_flores_devtest(cfg["cache_dir"], allow_heldout_devtest=True)
        corpora = load_monolingual_corpora(
            list(langs) + [pivot_lang],
            cfg["cache_dir"],
            train_chars_per_lang=cfg["tokenizer"].get("corpus_chars_per_lang"),
            dev_paras_per_lang=int(dc["corpus_dev_paras_per_lang"]),
            test_paras_per_lang=int(dc["corpus_test_paras_per_lang"]),
            include_test=True,
            seed=seeds[0],
        )
        tasks_train = {
            "nli": {l: load_nli_split(l, "train", cfg["cache_dir"], max_examples=int(dc["nli_train_per_lang"]), seed=seeds[0]) for l in (pivot_lang,) + langs},
            "qa": {l: load_qa_split(l, "train", cfg["cache_dir"], max_examples=int(dc["qa_en_train_size"] if l == "en" else dc["qa_indic_train_per_lang"]), seed=seeds[0]) for l in (pivot_lang,) + langs},
            "summarization": {l: load_summarization_split(l, "train", max_examples=int(dc["summ_train_per_lang"]), seed=seeds[0]) for l in (pivot_lang,) + langs},
        }
        tasks_test = {
            "nli": {l: load_nli_split(l, "test", cfg["cache_dir"], max_examples=int(dc["nli_test_per_lang"]), seed=seeds[0], allow_test=True) for l in (pivot_lang,) + langs},
            "qa": {l: load_qa_split(l, "test", cfg["cache_dir"], max_examples=int(dc["qa_test_per_lang"]), seed=seeds[0], allow_test=True) for l in (pivot_lang,) + langs},
            "summarization": {l: load_summarization_split(l, "test", max_examples=int(dc["summ_test_per_lang"]), seed=seeds[0], allow_test=True) for l in (pivot_lang,) + langs},
        }
        gc.collect()
        base_fast, base_json = _load_real_base_tok(cfg)

        def _fresh_base_model(seed: int) -> Any:
            m, _, _ = _load_real_model_and_base_tok(cfg, device)
            set_global_seed(seed)
            return m

    ext_tok, _, added_ids, _ = reconstruct_extended_tokenizer(base_json, patch_path)
    ext_fast = to_hf_fast_tokenizer(ext_tok, base_fast)
    target_mods = list(mspec["lora_target_modules"])
    stack_lang_mods = list(mspec["stacking_lang_modules"])
    stack_task_mods = list(mspec["stacking_task_modules"])

    # Intrinsic parity on held-out FLORES devtest.
    parity_orig = compute_fertility_parity(base_fast, devtest, indic_langs=langs, pivot_lang=pivot_lang)
    parity_ext = compute_fertility_parity(ext_fast, devtest, indic_langs=langs, pivot_lang=pivot_lang)

    # Trackers across seeds & arms.
    seed_vecs: dict[str, dict[str, dict[str, list[list[float]]]]] = {
        arm: {m: {l: [] for l in langs} for m in FACTORIAL_METHODS}
        for arm in ("original", "extended")
    }
    seed_metrics: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = {
        arm: {m: {l: [] for l in langs} for m in FACTORIAL_METHODS}
        for arm in ("original", "extended")
    }
    bpc_orig_test: dict[str, float] = {}
    bpc_ext_test: dict[str, float] = {}
    baseline_task_test: dict[str, dict[str, float]] = {}
    en_baseline_ref: dict[str, float] = {}
    en_retention_rows: list[dict[str, Any]] = []
    eff_rows: list[dict[str, Any]] = []
    controls_tracker: dict[str, list[float]] = {}

    for seed_idx, seed in enumerate(seeds):
        set_global_seed(seed)
        for arm, tok_obj in [("original", base_fast), ("extended", ext_fast)]:
            arm_cache = out_root / f"seed_{seed}_arm_{arm}_cache.json"
            if arm_cache.exists():
                print(f"[run_test] seed={seed} arm={arm} loaded from cache, skipping...", flush=True)
                ac = json.loads(arm_cache.read_text(encoding="utf-8"))
                for m in FACTORIAL_METHODS:
                    for lang in langs:
                        seed_vecs[arm][m][lang].append(ac["vecs"][m][lang])
                        seed_metrics[arm][m][lang].append(ac["metrics"][m][lang])
                if seed_idx == 0 and ac.get("arm_extras"):
                    ae = ac["arm_extras"]
                    bpc_orig_test.update(ae.get("bpc_orig_test", {}))
                    bpc_ext_test.update(ae.get("bpc_ext_test", {}))
                    baseline_task_test.update(ae.get("baseline_task_test", {}))
                    if ae.get("en_baseline_ref"):
                        en_baseline_ref = ae["en_baseline_ref"]
                    en_retention_rows.extend(ae.get("en_retention_rows", []))
                    eff_rows.extend(ae.get("eff_rows", []))
                    for k, vals in ae.get("controls_tracker", {}).items():
                        controls_tracker.setdefault(k, []).extend(vals)
                continue

            print(f"[run_test] seed={seed} ({seed_idx + 1}/{len(seeds)}) | arm={arm} starting...", flush=True)
            model = _fresh_base_model(seed)
            this_vecs: dict[str, dict[str, list[float]]] = {m: {} for m in FACTORIAL_METHODS}
            this_metrics: dict[str, dict[str, dict[str, float]]] = {m: {} for m in FACTORIAL_METHODS}
            arm_bpc_orig: dict[str, float] = {}
            arm_bpc_ext: dict[str, float] = {}
            arm_base_task: dict[str, dict[str, float]] = {}
            arm_en_base_ref: dict[str, float] = {}
            arm_en_ret_rows: list[dict[str, Any]] = []
            arm_eff_rows: list[dict[str, Any]] = []
            arm_controls: dict[str, list[float]] = {}

            if arm == "extended":
                initialize_extended_embeddings(model, base_fast, ext_fast, added_ids, method="subword_mean", seed=seed)
                mix_ind = [t for l in langs for t in corpora["train"][l][:400]]
                run_embedding_warmup(
                    model, ext_fast, mix_ind, added_ids,
                    num_steps=int(tr_cfg["warmup_steps"]),
                    lr=float(tr_cfg["warmup_lr"]),
                    batch_size=int(tr_cfg["batch_size"]),
                    max_seq_len=int(tr_cfg["max_seq_len"]),
                    seed=seed,
                    device=device,
                )
                if seed_idx == 0:
                    # Extended English lm_test BPC right after Indic embedding warmup (frozen backbone).
                    arm_bpc_ext[pivot_lang] = evaluate_bpc(
                        model, tok_obj, corpora["test"][pivot_lang],
                        max_seq_len=int(tr_cfg["max_seq_len"]), device=device,
                    )["bpc"]
                    bpc_ext_test[pivot_lang] = arm_bpc_ext[pivot_lang]

            # Baseline BPC, baseline task scores, and English retention reference (seed 0, original).
            if seed_idx == 0 and arm == "original":
                for l in (pivot_lang,) + langs:
                    arm_bpc_orig[l] = evaluate_bpc(
                        model, tok_obj, corpora["test"][l],
                        max_seq_len=int(tr_cfg["max_seq_len"]), device=device,
                    )["bpc"]
                    bpc_orig_test[l] = arm_bpc_orig[l]
                    ev_b = _eval_bundle(model, tok_obj, tasks_test, l, cfg, device)
                    arm_base_task[l] = {
                        "nli_acc": ev_b["nli_acc"],
                        "qa_f1": ev_b["qa_f1"],
                        "summ_chrf_pp": ev_b["summ_chrf_pp"],
                        "summ_rouge_l": ev_b["summ_rouge_l"],
                    }
                    baseline_task_test[l] = arm_base_task[l]
                    if l == pivot_lang:
                        en_baseline_ref = {
                            "nli_acc": ev_b["nli_acc"],
                            "qa_f1": ev_b["qa_f1"],
                            "summ_chrf_pp": ev_b["summ_chrf_pp"],
                            "en_bpc": arm_bpc_orig[pivot_lang],
                        }
                        arm_en_base_ref = dict(en_baseline_ref)

            # Fixed-device efficiency on held-out devtest[:12] (seed 0).
            if seed_idx == 0:
                for l in (pivot_lang,) + langs:
                    ef = measure_efficiency(
                        model, tok_obj, [ex.get(l) for ex in devtest[:12]],
                        lang=l,
                        max_position_embeddings=int(mspec["max_position_embeddings"]),
                        max_new_tokens=8,
                        device=device,
                    )
                    ef["tokenizer_arm"] = arm
                    eff_rows.append(ef)
                    arm_eff_rows.append(ef)

            # Train shared English task adapter on train split.
            en_train_all = tasks_train["nli"][pivot_lang] + tasks_train["qa"][pivot_lang] + tasks_train["summarization"][pivot_lang]
            en_task_peft, _ = train_task_adapter(
                model, tok_obj, en_train_all,
                target_modules=target_mods,
                num_steps=int(tr_cfg["task_steps"]),
                batch_size=int(tr_cfg["batch_size"]),
                max_seq_len=int(tr_cfg["max_seq_len"]),
                lr=float(tr_cfg["task_lr"]),
                lora_r=int(tr_cfg["lora_r"]),
                lora_alpha=int(tr_cfg["lora_alpha"]),
                lora_dropout=float(tr_cfg["lora_dropout"]),
                seed=seed,
                device=device,
            )
            d_task_en = extract_lora_deltas(en_task_peft, dtype=delta_dtype)
            model = en_task_peft.unload()
            del en_task_peft
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            for lang in langs:
                print(f"[run_test]   seed={seed} arm={arm} lang={lang}...", flush=True)
                lang_peft, _ = train_lora_language_adapter(
                    model, tok_obj, corpora["train"][lang], corpora["train"][pivot_lang],
                    target_modules=target_mods,
                    num_steps=int(tr_cfg["lora_lm_steps"]),
                    batch_size=int(tr_cfg["batch_size"]),
                    max_seq_len=int(tr_cfg["max_seq_len"]),
                    lr=float(tr_cfg["lora_lm_lr"]),
                    lora_r=int(tr_cfg["lora_r"]),
                    lora_alpha=int(tr_cfg["lora_alpha"]),
                    lora_dropout=float(tr_cfg["lora_dropout"]),
                    english_share=float(tr_cfg["english_share_default"]),
                    seed=seed,
                    device=device,
                )
                if seed_idx == 0 and arm == "extended":
                    arm_bpc_ext[lang] = evaluate_bpc(
                        lang_peft, tok_obj, corpora["test"][lang],
                        max_seq_len=int(tr_cfg["max_seq_len"]), device=device,
                    )["bpc"]
                    bpc_ext_test[lang] = arm_bpc_ext[lang]
                d_lang = extract_lora_deltas(lang_peft, dtype=delta_dtype)
                model = lang_peft.unload()
                del lang_peft
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                ind_train_all = tasks_train["nli"][lang] + tasks_train["qa"][lang] + tasks_train["summarization"][lang]
                ind_task_peft, _ = train_task_adapter(
                    model, tok_obj, ind_train_all,
                    target_modules=target_mods,
                    num_steps=int(tr_cfg["task_steps"]),
                    batch_size=int(tr_cfg["batch_size"]),
                    max_seq_len=int(tr_cfg["max_seq_len"]),
                    lr=float(tr_cfg["task_lr"]),
                    lora_r=int(tr_cfg["lora_r"]),
                    lora_alpha=int(tr_cfg["lora_alpha"]),
                    lora_dropout=float(tr_cfg["lora_dropout"]),
                    seed=seed,
                    device=device,
                )
                d_task_ind = extract_lora_deltas(ind_task_peft, dtype=delta_dtype)
                model = ind_task_peft.unload()
                del ind_task_peft
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                # Pivot similarity STRICTLY on FLORES dev_pivot (never devtest/test!).
                sim_real = compute_pivot_similarity_by_layer(
                    model, tok_obj, dev_pivot, lang,
                    pivot_lang=pivot_lang, metric=str(mg_cfg["pivot_sim_metric"]),
                    shuffled=False, max_seq_len=int(tr_cfg["max_seq_len"]), seed=seed, device=device,
                )
                sim_shuf = None
                if seed_idx == 0 and arm == "extended":
                    sim_shuf = compute_pivot_similarity_by_layer(
                        model, tok_obj, dev_pivot, lang,
                        pivot_lang=pivot_lang, metric=str(mg_cfg["pivot_sim_metric"]),
                        shuffled=True, max_seq_len=int(tr_cfg["max_seq_len"]), seed=seed, device=device,
                    )

                best_g = frozen_hp[lang]["gamma"]
                best_t = frozen_hp[lang]["tau"]

                def _build_method_deltas(m_name: str) -> dict[str, torch.Tensor]:
                    if m_name == "zero_shot_en":
                        return d_task_en
                    if m_name == "indic_only":
                        return d_task_ind
                    if m_name == "stacking":
                        return merge_stacking(d_lang, d_task_en, lang_modules=stack_lang_mods, task_modules=stack_task_mods)
                    if m_name == "averaging":
                        return merge_averaging(d_lang, d_task_en)
                    if m_name == "task_arithmetic":
                        return merge_task_arithmetic(
                            d_lang, d_task_en,
                            lambda_lang=float(mg_cfg["task_arith_lambda_lang"]),
                            lambda_task=float(mg_cfg["task_arith_lambda_task"]),
                        )
                    if m_name == "ties_dare":
                        return merge_ties_dare(
                            d_lang, d_task_en,
                            density=float(mg_cfg["ties_density"]),
                            dare_drop_rate=float(mg_cfg["dare_drop_rate"]),
                            seed=seed,
                        )
                    if m_name == "pivot_guided":
                        return merge_pivot_guided(
                            d_lang, d_task_en, sim_real["scores"],
                            gamma=best_g, tau=best_t,
                            w_min=float(mg_cfg["pivot_w_min"]),
                            w_max=float(mg_cfg["pivot_w_max"]),
                        )[0]
                    raise ValueError(f"Unknown method: {m_name}")

                for method_name in FACTORIAL_METHODS:
                    print(f"[run_test]     eval seed={seed} arm={arm} lang={lang} method={method_name}", flush=True)
                    deltas = _build_method_deltas(method_name)
                    with apply_merged_deltas(model, deltas):
                        ev = _eval_bundle(model, tok_obj, tasks_test, lang, cfg, device)
                        metrics_rec = {
                            "nli_acc": ev["nli_acc"],
                            "nli_macro_f1": ev["nli_macro_f1"],
                            "qa_f1": ev["qa_f1"],
                            "qa_em": ev["qa_em"],
                            "summ_chrf_pp": ev["summ_chrf_pp"],
                            "summ_rouge_l": ev["summ_rouge_l"],
                            "composite_mean": ev["composite_mean"],
                        }
                        seed_vecs[arm][method_name][lang].append(ev["composite_vec"])
                        seed_metrics[arm][method_name][lang].append(metrics_rec)
                        this_vecs[method_name][lang] = ev["composite_vec"]
                        this_metrics[method_name][lang] = metrics_rec

                        # English retention on held-out TEST split (seed 0, extended pivot_guided).
                        if seed_idx == 0 and arm == "extended" and method_name == "pivot_guided":
                            en_cand = _eval_bundle(model, tok_obj, tasks_test, pivot_lang, cfg, device)
                            en_bpc_c = evaluate_bpc(
                                model, tok_obj, corpora["test"][pivot_lang],
                                max_seq_len=int(tr_cfg["max_seq_len"]), device=device,
                            )["bpc"]
                            ret = evaluate_english_retention(
                                en_baseline_ref,
                                {
                                    "nli_acc": en_cand["nli_acc"],
                                    "qa_f1": en_cand["qa_f1"],
                                    "summ_chrf_pp": en_cand["summ_chrf_pp"],
                                    "en_bpc": en_bpc_c,
                                },
                                max_nlu_drop_pp=float(cfg["eval"]["retention"]["max_nlu_drop_pp"]),
                                max_bpc_increase=float(cfg["eval"]["retention"]["max_bpc_increase"]),
                            )
                            rrow = {
                                "tokenizer_arm": arm,
                                "method": method_name,
                                "lang_adapter": lang,
                                "en_nli_acc": round(en_cand["nli_acc"], 4),
                                "en_qa_f1": round(en_cand["qa_f1"], 4),
                                "en_summ_chrf_pp": round(en_cand["summ_chrf_pp"], 2),
                                "en_bpc": round(en_bpc_c, 4),
                                "passed_retention": ret["passed_retention"],
                                "triggers_h4_collapse": ret["triggers_h4_collapse"],
                            }
                            en_retention_rows.append(rrow)
                            arm_en_ret_rows.append(rrow)

                    if method_name not in {"zero_shot_en", "indic_only"}:
                        del deltas
                    if method_name == "indic_only":
                        del d_task_ind
                    gc.collect()

                # D2 controls on TEST (seed 0, extended arm, frozen hparams).
                if seed_idx == 0 and arm == "extended" and sim_shuf is not None:
                    d_unif, _ = uniform_pivot_ablation(d_lang, d_task_en, sim_real["scores"], tau=best_t)
                    with apply_merged_deltas(model, d_unif):
                        v_unif = _eval_bundle(model, tok_obj, tasks_test, lang, cfg, device)["composite_mean"]
                        controls_tracker.setdefault("uniform_vs_pivot:uniform_gamma0", []).append(v_unif)
                        arm_controls.setdefault("uniform_vs_pivot:uniform_gamma0", []).append(v_unif)
                    del d_unif
                    gc.collect()

                    d_shuf, _ = merge_pivot_guided(
                        d_lang, d_task_en, sim_shuf["scores"],
                        gamma=best_g, tau=best_t,
                        w_min=float(mg_cfg["pivot_w_min"]),
                        w_max=float(mg_cfg["pivot_w_max"]),
                    )
                    with apply_merged_deltas(model, d_shuf):
                        v_shuf = _eval_bundle(model, tok_obj, tasks_test, lang, cfg, device)["composite_mean"]
                        controls_tracker.setdefault("control:shuffled_pivot", []).append(v_shuf)
                        arm_controls.setdefault("control:shuffled_pivot", []).append(v_shuf)
                    del d_shuf
                    gc.collect()

                    v_pg = seed_metrics["extended"]["pivot_guided"][lang][-1]["composite_mean"]
                    controls_tracker.setdefault("uniform_vs_pivot:pivot_guided", []).append(v_pg)
                    arm_controls.setdefault("uniform_vs_pivot:pivot_guided", []).append(v_pg)

                del d_lang
                gc.collect()

            del model
            del d_task_en
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            arm_payload: dict[str, Any] = {
                "seed": seed,
                "arm": arm,
                "vecs": this_vecs,
                "metrics": this_metrics,
            }
            if seed_idx == 0:
                arm_payload["arm_extras"] = {
                    "bpc_orig_test": arm_bpc_orig,
                    "bpc_ext_test": arm_bpc_ext,
                    "baseline_task_test": arm_base_task,
                    "en_baseline_ref": arm_en_base_ref,
                    "en_retention_rows": arm_en_ret_rows,
                    "eff_rows": arm_eff_rows,
                    "controls_tracker": arm_controls,
                }
            save_json_with_meta(arm_cache, arm_payload, mode=mode, git_hash=git_hash, protocol_sha256=proto_hash)
            print(f"[run_test] seed={seed} arm={arm} DONE & checkpointed!", flush=True)

    # Aggregate 2x7 factorial table on held-out TEST.
    factorial_rows: list[dict[str, Any]] = []
    agg_vecs: dict[str, dict[str, dict[str, list[float]]]] = {"original": {}, "extended": {}}
    for arm in ("original", "extended"):
        for m in FACTORIAL_METHODS:
            agg_vecs[arm][m] = {}
            for lang in langs:
                agg = aggregate_seed_metrics(seed_vecs[arm][m][lang], n_boot=n_boot, seed=seeds[0])
                agg_vecs[arm][m][lang] = agg["mean_vector"]
                sm = seed_metrics[arm][m][lang]
                factorial_rows.append(
                    {
                        "tokenizer_arm": arm,
                        "method": m,
                        "lang": lang,
                        "nli_acc": round(float(np.mean([r["nli_acc"] for r in sm])), 4),
                        "qa_f1": round(float(np.mean([r["qa_f1"] for r in sm])), 4),
                        "summ_chrf_pp": round(float(np.mean([r["summ_chrf_pp"] for r in sm])), 2),
                        "summ_rouge_l": round(float(np.mean([r["summ_rouge_l"] for r in sm])), 2),
                        "composite_mean": round(agg["mean"], 4),
                        "seed_std": round(agg["seed_std"], 4),
                        "ci_low": round(agg["ci_low"], 4),
                        "ci_high": round(agg["ci_high"], 4),
                        "num_seeds": agg["num_seeds"],
                    }
                )

    # Paired bootstrap tests on TEST.
    paired_rows: list[dict[str, Any]] = []
    for lang in langs:
        pg_ext = agg_vecs["extended"]["pivot_guided"][lang]
        for comp_arm, comp_m in [("extended", m) for m in FACTORIAL_METHODS if m != "pivot_guided"] + [("original", "pivot_guided")]:
            tst = paired_bootstrap_test(pg_ext, agg_vecs[comp_arm][comp_m][lang], n_boot=n_boot, seed=seeds[0])
            paired_rows.append(
                {
                    "lang": lang,
                    "comparison": f"ext:pivot_guided vs {comp_arm}:{comp_m}",
                    "mean_diff": round(tst["mean_diff"], 4),
                    "ci_low": round(tst["ci_low"], 4),
                    "ci_high": round(tst["ci_high"], 4),
                    "p_boot": round(tst["p_boot"], 4),
                    "p_wilcoxon": round(tst["p_wilcoxon"], 4),
                }
            )

    # D3 interaction analysis on held-out TEST.
    pooled_arm_method = {
        arm: {m: [x for l in langs for x in agg_vecs[arm][m][l]] for m in FACTORIAL_METHODS}
        for arm in ("original", "extended")
    }
    d3_res = compute_d3_interaction(pooled_arm_method, baseline_method="zero_shot_en", n_boot=n_boot, seed=seeds[0])
    d3_rows = [
        {
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()},
            "winner_changed": d3_res["winner_changed"],
            "best_orig": d3_res["best_method_original"],
            "best_ext": d3_res["best_method_extended"],
            "spearman_rho": round(d3_res["spearman_rho"], 4),
        }
        for r in d3_res["interactions"]
    ]

    parity_rows = _build_parity_rows(parity_orig, parity_ext, langs, pivot_lang)
    bpc_rows = [
        {
            "lang": l,
            "bpc_original_baseline": round(float(bpc_orig_test.get(l, 0.0)), 4),
            "bpc_extended_adapted": round(float(bpc_ext_test.get(l, 0.0)), 4),
            "note": "warmed-up backbone" if l == pivot_lang else "LoRA LM adapter (english_share=0.10)",
        }
        for l in (pivot_lang,) + langs
    ]
    ret_eff_rows = [
        {
            "section": "efficiency_devtest",
            "tokenizer_arm": er["tokenizer_arm"],
            "lang": er["lang"],
            "tokens_per_sentence": round(er["tokens_per_sentence"], 2),
            "chars_per_token": round(er["chars_per_token"], 3),
            "effective_context_chars": round(er["effective_context_chars"], 1),
            "latency_ms_per_ex": round(er["latency_ms_per_example"], 2),
            "peak_memory_mb": round(er["peak_memory_mb"], 2),
            "device_name": er["device_name"],
        }
        for er in eff_rows
    ]
    control_rows = []
    for key, vals in sorted(controls_tracker.items()):
        group, setting = key.split(":", 1)
        ci = bootstrap_ci(vals, n_boot=min(n_boot, 500), seed=seeds[0])
        control_rows.append(
            {
                "ablation": group,
                "setting": setting,
                "mean_indic_composite": round(ci["mean"], 4),
                "ci_low": round(ci["ci_low"], 4),
                "ci_high": round(ci["ci_high"], 4),
            }
        )

    table_paths = {
        "table_test_fertility_parity": _write_table(parity_rows, tables_dir / "table_test_fertility_parity", mode),
        "table_test_factorial_main": _write_table(factorial_rows, tables_dir / "table_test_factorial_main", mode),
        "table_test_paired_tests": _write_table(paired_rows, tables_dir / "table_test_paired_tests", mode),
        "table_test_d3_interaction": _write_table(d3_rows, tables_dir / "table_test_d3_interaction", mode),
        "table_test_retention_efficiency": _write_table(ret_eff_rows, tables_dir / "table_test_retention_efficiency", mode),
        "table_test_english_retention": _write_table(en_retention_rows, tables_dir / "table_test_english_retention", mode),
        "table_test_bpc": _write_table(bpc_rows, tables_dir / "table_test_bpc", mode),
        "table_test_controls": _write_table(control_rows, tables_dir / "table_test_controls", mode),
    }

    fig_paths = _generate_test_figures(
        figs_dir,
        mode=mode,
        parity_orig=parity_orig,
        parity_ext=parity_ext,
        factorial_rows=factorial_rows,
        eff_rows=eff_rows,
        langs=langs,
    )

    payload = {
        "split": "test",
        "devtest_size": len(devtest),
        "intrinsic_parity_devtest": {"original": parity_orig, "extended": parity_ext},
        "lm_bpc_test_baseline": bpc_orig_test,
        "lm_bpc_test_extended": bpc_ext_test,
        "baseline_task_test": baseline_task_test,
        "d3_interaction_test": d3_res,
        "english_baseline_test": en_baseline_ref,
        "english_retention_test": en_retention_rows,
        "triggers_h4_collapse": any(r["triggers_h4_collapse"] for r in en_retention_rows),
        "frozen_pivot_hparams": frozen_hp,
        "tables": {k: [str(p[0]), str(p[1])] for k, p in table_paths.items()},
        "figures": fig_paths,
        "one_shot_lock_path": str(lock_path),
    }
    save_json_with_meta(
        out_root / "test_summary.json",
        payload,
        mode=mode,
        git_hash=git_hash,
        config=cfg,
        protocol_sha256=proto_hash,
    )

    # Finalize one-shot lock as completed so even resume_incomplete=True refuses reruns.
    save_json_with_meta(
        lock_path,
        {"locked": True, "completed": True, "reason": "One-shot TEST evaluation completed."},
        mode=mode,
        git_hash=git_hash,
        protocol_sha256=proto_hash,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot held-out TEST runner (post-freeze only).")
    parser.add_argument("--config", required=True, help="Config YAML path.")
    parser.add_argument("--output-dir", default=None, help="Optional override output directory.")
    parser.add_argument("--test-lock-path", default=None, help="Optional override lock file path.")
    parser.add_argument("--resume-incomplete", action="store_true", help="Resume ONLY an incomplete same-hash run.")
    args = parser.parse_args()
    run_one_shot_test(
        args.config,
        output_dir=args.output_dir,
        test_lock_path=args.test_lock_path,
        resume_incomplete=args.resume_incomplete,
    )


if __name__ == "__main__":
    main()
