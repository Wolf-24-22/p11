"""Phase 5 DEV evaluation runner: 2x7 factorial, 3 seeds, controls, ablations, tables & figures.

Hard rules enforced:
- Refuses ``split == "test"`` or ``devtest`` (pre-freeze rule).
- Calls ``require_clean_git(mode)`` (real runs refuse ``git_hash == "uncommitted"``).
- Stamps ``"SMOKE - NOT RESULTS"`` into every JSON, CSV, MD, and PNG when ``mode != "real"``.
- Supports per-condition resumable JSON checkpoints in ``work_dir``.
- Generates ALL 7 required tables (``.csv`` + ``.md``) and ALL 6 Matplotlib ``.png`` figures.
"""

from __future__ import annotations

import argparse
import csv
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
from data.parallel import build_tiny_parallel, load_flores_dev
from data.tasks import build_tiny_tasks, load_nli_split, load_qa_split, load_summarization_split
from eval.audit_tool import export_blind_sheets
from eval.efficiency import measure_efficiency
from eval.lm_bpc import evaluate_bpc
from eval.repro import (
    SMOKE_BANNER,
    load_config,
    require_clean_git,
    save_json_with_meta,
    set_global_seed,
)
from eval.retention import evaluate_english_retention
from eval.stats import aggregate_seed_metrics, bootstrap_ci, compute_d3_interaction, paired_bootstrap_test
from eval.tasks_eval import evaluate_nli, evaluate_qa, evaluate_summarization
from merge.methods import (
    apply_merged_deltas,
    extract_lora_deltas,
    merge_averaging,
    merge_stacking,
    merge_task_arithmetic,
    merge_ties_dare,
)
from merge.pivot_guided import merge_pivot_guided, tune_pivot_hyperparams, uniform_pivot_ablation
from merge.pivot_sim import compute_pivot_similarity_by_layer
from tokenizer.balance import run_phase2_intrinsic
from tokenizer.embed_init import build_tiny_gpt2_model, initialize_extended_embeddings
from tokenizer.extend import reconstruct_extended_tokenizer, to_hf_fast_tokenizer
from tokenizer.metrics import compute_fertility_parity
from tokenizer.train_bpe import build_tiny_base_tokenizer, build_tiny_base_tokenizer_json
from train.lora_lm import train_lora_language_adapter
from train.task_adapters import train_task_adapter
from train.warmup import run_embedding_warmup

FACTORIAL_METHODS: tuple[str, ...] = (
    "zero_shot_en",
    "indic_only",
    "stacking",
    "averaging",
    "task_arithmetic",
    "ties_dare",
    "pivot_guided",
)


def _write_table(rows: Sequence[dict[str, Any]], stem_path: Path, mode: str) -> tuple[Path, Path]:
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem_path.with_suffix(".csv")
    md_path = stem_path.with_suffix(".md")
    if not rows:
        csv_path.write_text("", encoding="utf-8")
        md_path.write_text("", encoding="utf-8")
        return csv_path, md_path

    cols = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        if mode != "real":
            f.write(f"# {SMOKE_BANNER}\n")
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    lines = []
    if mode != "real":
        lines.append(f"> **{SMOKE_BANNER}**\n")
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        vals = [str(r.get(c, "")).replace("|", "\\|").replace("\n", " ") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def _fmt_title(title: str, mode: str) -> str:
    return f"{SMOKE_BANNER} | {title}" if mode != "real" else title


def _eval_bundle(
    model: Any,
    tokenizer: Any,
    tasks_dev: Mapping[str, Mapping[str, list[Any]]],
    lang: str,
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    eval_cfg = cfg["eval"]
    max_seq = int(cfg["train"]["max_seq_len"])
    nli = evaluate_nli(model, tokenizer, tasks_dev["nli"][lang], max_seq_len=max_seq, device=device)
    qa = evaluate_qa(
        model, tokenizer, tasks_dev["qa"][lang],
        max_new_tokens=int(eval_cfg["qa_max_new_tokens"]), max_seq_len=max_seq, device=device
    )
    summ = evaluate_summarization(
        model, tokenizer, tasks_dev["summarization"][lang],
        max_new_tokens=int(eval_cfg["summ_max_new_tokens"]), max_seq_len=max_seq, device=device
    )
    # Composite normalized NLU+Gen score (0..1 scale) for headline factorial summary & D3 interaction.
    nli_s = nli["per_example_scores"]
    qa_s = qa["per_example_scores"]
    summ_s = [x / 100.0 for x in summ["per_example_scores"]]
    return {
        "nli_acc": nli["accuracy"],
        "nli_macro_f1": nli["macro_f1"],
        "qa_f1": qa["f1"],
        "qa_em": qa["exact_match"],
        "summ_chrf_pp": summ["chrf_pp"],
        "summ_rouge_l": summ["rouge_l"],
        "nli_vec": nli_s,
        "qa_vec": qa_s,
        "summ_vec": summ["per_example_scores"],
        "composite_mean": float((nli["accuracy"] + qa["f1"] + summ["chrf_pp"] / 100.0) / 3.0),
        "composite_vec": nli_s + qa_s + summ_s,
        "summ_preds": summ["predictions"],
        "qa_preds": qa["predictions"],
        "nli_preds": nli["predictions"],
    }


def _load_real_base_tok(cfg: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Load only the HF fast tokenizer and JSON dict (no model weights)."""
    from transformers import AutoTokenizer

    hf_id = cfg["model_spec"]["hf_id"]
    base_fast = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    if base_fast.pad_token is None:
        base_fast.pad_token = base_fast.eos_token
    tok_cache = Path(cfg["cache_dir"]) / "tokenizers" / f"{cfg['base_model_key']}_tokenizer.json"
    if tok_cache.exists():
        base_json = json.loads(tok_cache.read_text(encoding="utf-8"))
    else:
        base_json = json.loads(base_fast.backend_tokenizer.to_str())
        tok_cache.parent.mkdir(parents=True, exist_ok=True)
        tok_cache.write_text(json.dumps(base_json, ensure_ascii=False), encoding="utf-8")
    return base_fast, base_json


def _load_real_model_and_base_tok(cfg: dict[str, Any], device: torch.device) -> tuple[Any, Any, dict[str, Any]]:
    """Load real HF CausalLM directly onto GPU device (for Stage A Colab/Kaggle T4).

    Uses ``float32`` for small models (``<= 1B`` params, e.g. Qwen2.5-0.5B ~2 GB
    weights on a 15 GB T4) so AdamW updates on embeddings/LoRA have full numerical
    precision with zero fp16 underflow/NaN risk.
    """
    from transformers import AutoModelForCausalLM

    base_fast, base_json = _load_real_base_tok(cfg)
    hf_id = cfg["model_spec"]["hf_id"]
    params_b = float(cfg["model_spec"].get("params_b", 1.0))
    if device.type == "cuda" and params_b > 1.0:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            dtype=dtype,
            device_map={"": str(device)},
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            torch_dtype=dtype,
            device_map={"": str(device)},
        )
    return model, base_fast, base_json


def _generate_figures(
    fig_dir: Path,
    *,
    mode: str,
    phase2_summary: dict[str, Any],
    pivot_curves: dict[str, Any],
    weight_profiles: dict[str, Any],
    factorial_rows: list[dict[str, Any]],
    eff_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    langs: Sequence[str],
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Fertility vs vocabulary extension size
    curve_rows = [r for r in phase2_summary["curve_rows"] if r["split"] == "dev_tune"]
    fig, axes = plt.subplots(1, len(langs), figsize=(4.5 * len(langs), 3.6), sharey=False)
    if len(langs) == 1:
        axes = [axes]
    for ax, lang in zip(axes, langs):
        base_r = [r for r in curve_rows if r["strategy"] == "baseline"]
        base_y = base_r[0][f"{lang}_fertility"] if base_r else 0.0
        for strat in ("equal", "corpus_proportional", "fertility_balanced"):
            sr = sorted([r for r in curve_rows if r["strategy"] == strat], key=lambda x: x["extension_size"])
            if sr:
                xs = [0] + [r["extension_size"] for r in sr]
                ys = [base_y] + [r[f"{lang}_fertility"] for r in sr]
                ax.plot(xs, ys, marker="o", label=strat)
        ax.set_title(f"{lang.upper()} fertility (dev_tune)")
        ax.set_xlabel("Added tokens")
        ax.set_ylabel("Tokens / word")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(_fmt_title("Fertility vs. Vocabulary Extension Size", mode))
    fig.tight_layout()
    p1 = fig_dir / "fig_fertility_vs_vocab.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Pivot similarity by layer (real vs shuffled control)
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for lang in langs:
        if lang in pivot_curves:
            sc = pivot_curves[lang]["real"]["scores"]
            sh = pivot_curves[lang]["shuffled"]["scores"]
            xs = list(range(len(sc)))
            ax.plot(xs, sc, marker="o", label=f"{lang} (real)")
            ax.plot(xs, sh, marker="x", linestyle="--", alpha=0.65, label=f"{lang} (shuffled)")
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Linear CKA / similarity")
    ax.set_title(_fmt_title("Layer-Wise English-Indic Pivot Similarity (DEV)", mode))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    p2 = fig_dir / "fig_pivot_similarity_layers.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Merge-weight profiles by layer
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for lang in langs:
        if lang in weight_profiles and weight_profiles[lang]:
            w = weight_profiles[lang]
            ax.plot(list(range(len(w))), w, marker="s", label=f"{lang} task weight w_l")
    ax.axhline(0.5, color="gray", linestyle=":", label="uniform (gamma=0)")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("English task weight w_l")
    ax.set_title(_fmt_title("Pivot-Guided Layer-Wise Merge Weights", mode))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p3 = fig_dir / "fig_merge_weights_layers.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    saved.append(str(p3))

    # 4. 2x7 Factorial interaction chart (mean composite across Indic languages)
    methods = list(FACTORIAL_METHODS)
    orig_means, ext_means = [], []
    for m in methods:
        om = [r["composite_mean"] for r in factorial_rows if r["tokenizer_arm"] == "original" and r["method"] == m]
        em = [r["composite_mean"] for r in factorial_rows if r["tokenizer_arm"] == "extended" and r["method"] == m]
        orig_means.append(float(np.mean(om)) if om else 0.0)
        ext_means.append(float(np.mean(em)) if em else 0.0)
    x = np.arange(len(methods))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(x - width / 2, orig_means, width, label="original tokenizer")
    ax.bar(x + width / 2, ext_means, width, label="extended tokenizer")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Mean composite score (0-1)")
    ax.set_title(_fmt_title("D3 2x7 Factorial: Tokenizer x Merge Method (DEV)", mode))
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p4 = fig_dir / "fig_factorial_interaction.png"
    fig.savefig(p4, dpi=140)
    plt.close(fig)
    saved.append(str(p4))

    # 5. Efficiency & effective context savings
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.8))
    lx = np.arange(len(langs))
    orig_tps = [next((r["tokens_per_sentence"] for r in eff_rows if r["lang"] == l and r["tokenizer_arm"] == "original"), 0.0) for l in langs]
    ext_tps = [next((r["tokens_per_sentence"] for r in eff_rows if r["lang"] == l and r["tokenizer_arm"] == "extended"), 0.0) for l in langs]
    ax1.bar(lx - 0.18, orig_tps, 0.35, label="original")
    ax1.bar(lx + 0.18, ext_tps, 0.35, label="extended")
    ax1.set_xticks(lx)
    ax1.set_xticklabels(langs)
    ax1.set_ylabel("Tokens / sentence")
    ax1.set_title("Tokens per sentence")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    orig_ctx = [next((r["effective_context_chars"] for r in eff_rows if r["lang"] == l and r["tokenizer_arm"] == "original"), 0.0) for l in langs]
    ext_ctx = [next((r["effective_context_chars"] for r in eff_rows if r["lang"] == l and r["tokenizer_arm"] == "extended"), 0.0) for l in langs]
    ax2.bar(lx - 0.18, orig_ctx, 0.35, label="original")
    ax2.bar(lx + 0.18, ext_ctx, 0.35, label="extended")
    ax2.set_xticks(lx)
    ax2.set_xticklabels(langs)
    ax2.set_ylabel("Effective context (chars)")
    ax2.set_title("Effective context capacity")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle(_fmt_title("Efficiency & Context-Length Savings", mode))
    fig.tight_layout()
    p5 = fig_dir / "fig_efficiency_context.png"
    fig.savefig(p5, dpi=140)
    plt.close(fig)
    saved.append(str(p5))

    # 6. Controls & ablations summary
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    if ablation_rows:
        labels = [f"{r['ablation']}:{r['setting']}" for r in ablation_rows]
        vals = [float(r["mean_indic_composite"]) for r in ablation_rows]
        y = np.arange(len(labels))
        ax.barh(y, vals)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_xlabel("Mean Indic composite score (0-1)")
        ax.grid(axis="x", alpha=0.3)
    ax.set_title(_fmt_title("Controls & Ablations Summary (DEV)", mode))
    fig.tight_layout()
    p6 = fig_dir / "fig_ablations.png"
    fig.savefig(p6, dpi=140)
    plt.close(fig)
    saved.append(str(p6))

    return saved


def run_dev_evaluation(
    config_path: str | Path,
    *,
    split: str = "dev",
    work_dir: str | Path | None = None,
    export_audit: bool = True,
) -> dict[str, Any]:
    """Execute the full DEV factorial evaluation suite (refuses ``test``/``devtest``)."""
    if split.lower() in {"test", "devtest", "heldout"}:
        raise PermissionError(f"eval.run_dev refuses split={split!r}. Use eval.run_test after Phase 7 freeze.")

    cfg = load_config(config_path)
    mode = cfg["mode"]
    git_hash = require_clean_git(mode)
    out_root = Path(work_dir) if work_dir is not None else Path(cfg["output_dir"]) / "dev"
    out_root.mkdir(parents=True, exist_ok=True)
    tables_dir = out_root / "tables"
    figs_dir = out_root / "figures"
    audit_dir = out_root / "blind_audit"

    langs = tuple(cfg["languages"])
    pivot_lang = cfg["pivot_language"]
    seeds = [int(s) for s in cfg["seeds"]]
    tr_cfg = cfg["train"]
    mg_cfg = cfg["merge"]
    mspec = cfg["model_spec"]
    n_boot = int(cfg["eval"]["bootstrap_samples"])
    device = torch.device("cuda" if torch.cuda.is_available() and not cfg.get("offline", False) else "cpu")

    # Ensure Phase 2 artifacts exist for this config.
    phase2_dir = Path(cfg["output_dir"]) / "phase2_intrinsic"
    patch_path = phase2_dir / "selected_extension_patch.json"
    parity_path = phase2_dir / "parity_dev.json"
    if not patch_path.exists() or not parity_path.exists():
        phase2_summary = run_phase2_intrinsic(config_path)
    else:
        phase2_summary = json.loads(parity_path.read_text(encoding="utf-8"))

    # Load data (DEV only — never test/devtest!).
    if cfg.get("offline", False):
        dc = cfg["data"]
        parallel = build_tiny_parallel(
            int(dc["tiny_dev_tune_size"]), int(dc["tiny_pivot_size"]), int(dc["tiny_devtest_size"])
        )
        corpora = build_tiny_corpora(
            int(dc["tiny_corpus_paras_train"]), int(dc["tiny_corpus_paras_dev"]), int(dc["tiny_corpus_paras_test"])
        )
        raw_tasks = build_tiny_tasks(
            int(dc["tiny_train_per_lang"]), int(dc["tiny_dev_per_lang"]), int(dc["tiny_test_per_lang"])
        )
        tasks_train = {t: raw_tasks[t]["train"] for t in raw_tasks}
        tasks_dev = {t: raw_tasks[t]["dev"] for t in raw_tasks}
        base_fast = build_tiny_base_tokenizer()
        base_json = build_tiny_base_tokenizer_json()
        def _fresh_base_model(seed: int) -> Any:
            return build_tiny_gpt2_model(vocab_size=int(mspec["vocab_size_config"]), seed=seed).to(device)
    else:
        dc = cfg["data"]
        parallel = load_flores_dev(cfg["cache_dir"], dev_tune_size=int(dc["flores_dev_tune_size"]), seed=seeds[0])
        forbidden = [ex.get(l) for rows in parallel.values() for ex in rows for l in (pivot_lang,) + langs]
        corpora = load_monolingual_corpora(
            list(langs) + [pivot_lang],
            cfg["cache_dir"],
            train_chars_per_lang=cfg["tokenizer"].get("corpus_chars_per_lang"),
            dev_paras_per_lang=int(dc["corpus_dev_paras_per_lang"]),
            test_paras_per_lang=int(dc["corpus_test_paras_per_lang"]),
            forbidden_texts=forbidden,
            include_test=False,
            seed=seeds[0],
        )
        tasks_train = {
            "nli": {l: load_nli_split(l, "train", cfg["cache_dir"], max_examples=int(dc["nli_train_per_lang"]), seed=seeds[0]) for l in (pivot_lang,) + langs},
            "qa": {l: load_qa_split(l, "train", cfg["cache_dir"], max_examples=int(dc["qa_en_train_size"] if l == "en" else dc["qa_indic_train_per_lang"]), seed=seeds[0]) for l in (pivot_lang,) + langs},
            "summarization": {l: load_summarization_split(l, "train", max_examples=int(dc["summ_train_per_lang"]), seed=seeds[0]) for l in (pivot_lang,) + langs},
        }
        tasks_dev = {
            "nli": {l: load_nli_split(l, "dev", cfg["cache_dir"], max_examples=int(dc["nli_dev_per_lang"]), seed=seeds[0]) for l in (pivot_lang,) + langs},
            "qa": {l: load_qa_split(l, "dev", cfg["cache_dir"], max_examples=int(dc["qa_dev_per_lang"]), seed=seeds[0]) for l in (pivot_lang,) + langs},
            "summarization": {l: load_summarization_split(l, "dev", max_examples=int(dc["summ_dev_per_lang"]), seed=seeds[0]) for l in (pivot_lang,) + langs},
        }
        gc.collect()
        base_fast, base_json = _load_real_base_tok(cfg)
        def _fresh_base_model(seed: int) -> Any:
            m, _, _ = _load_real_model_and_base_tok(cfg, device)
            set_global_seed(seed)
            return m

    delta_dtype = torch.float16 if not cfg.get("offline", False) else torch.float32

    ext_tok, _, added_ids, _ = reconstruct_extended_tokenizer(base_json, patch_path)
    ext_fast = to_hf_fast_tokenizer(ext_tok, base_fast)
    target_mods = list(mspec["lora_target_modules"])
    stack_lang_mods = list(mspec["stacking_lang_modules"])
    stack_task_mods = list(mspec["stacking_task_modules"])
    dev_pivot = parallel["dev_pivot"]

    # Collect per-seed per-example vectors: arm -> method -> lang -> [seed_vecs]
    seed_vecs: dict[str, dict[str, dict[str, list[list[float]]]]] = {
        arm: {m: {l: [] for l in langs} for m in FACTORIAL_METHODS}
        for arm in ("original", "extended")
    }
    seed_metrics: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = {
        arm: {m: {l: [] for l in langs} for m in FACTORIAL_METHODS}
        for arm in ("original", "extended")
    }
    # Sample predictions from seed 0 for blind sheets & failure gallery.
    gen_outputs_by_lang_sys: dict[str, dict[str, list[dict[str, Any]]]] = {l: {} for l in langs}
    failure_rows: list[dict[str, Any]] = []
    pivot_curves: dict[str, Any] = {}
    weight_profiles: dict[str, list[float]] = {}
    pivot_tuned_hparams: dict[str, dict[str, Any]] = {}
    ablation_tracker: dict[str, list[float]] = {}
    en_baseline_ref: dict[str, float] = {}
    en_retention_rows: list[dict[str, Any]] = []
    eff_rows: list[dict[str, Any]] = []

    for seed_idx, seed in enumerate(seeds):
        set_global_seed(seed)
        seed_cache = out_root / f"seed_{seed}_cache.json"
        if seed_cache.exists():
            cached = json.loads(seed_cache.read_text(encoding="utf-8"))
            for arm in ("original", "extended"):
                for m in FACTORIAL_METHODS:
                    for lang in langs:
                        seed_vecs[arm][m][lang].append(cached["seed_vecs"][arm][m][lang])
                        seed_metrics[arm][m][lang].append(cached["seed_metrics"][arm][m][lang])
            if seed_idx == 0 and cached.get("seed0_extras"):
                ex0 = cached["seed0_extras"]
                gen_outputs_by_lang_sys = ex0["gen_outputs_by_lang_sys"]
                failure_rows = ex0["failure_rows"]
                pivot_curves = ex0["pivot_curves"]
                weight_profiles = ex0["weight_profiles"]
                pivot_tuned_hparams = ex0["pivot_tuned_hparams"]
                ablation_tracker = ex0["ablation_tracker"]
                en_baseline_ref = ex0["en_baseline_ref"]
                en_retention_rows = ex0["en_retention_rows"]
                eff_rows = ex0["eff_rows"]
            continue

        this_seed_vecs: dict[str, dict[str, dict[str, list[float]]]] = {
            arm: {m: {} for m in FACTORIAL_METHODS} for arm in ("original", "extended")
        }
        this_seed_metrics: dict[str, dict[str, dict[str, dict[str, float]]]] = {
            arm: {m: {} for m in FACTORIAL_METHODS} for arm in ("original", "extended")
        }
        for arm, tok_obj in [("original", base_fast), ("extended", ext_fast)]:
            arm_cache = out_root / f"seed_{seed}_arm_{arm}_cache.json"
            if arm_cache.exists():
                print(f"[run_dev] seed={seed} arm={arm} loaded from cache, skipping...", flush=True)
                ac = json.loads(arm_cache.read_text(encoding="utf-8"))
                for m in FACTORIAL_METHODS:
                    for lang in langs:
                        seed_vecs[arm][m][lang].append(ac["vecs"][m][lang])
                        seed_metrics[arm][m][lang].append(ac["metrics"][m][lang])
                        this_seed_vecs[arm][m][lang] = ac["vecs"][m][lang]
                        this_seed_metrics[arm][m][lang] = ac["metrics"][m][lang]
                if seed_idx == 0 and ac.get("arm_extras"):
                    ae = ac["arm_extras"]
                    for lang, sys_map in ae.get("gen_outputs", {}).items():
                        gen_outputs_by_lang_sys[lang].update(sys_map)
                    failure_rows.extend(ae.get("failure_rows", []))
                    pivot_curves.update(ae.get("pivot_curves", {}))
                    weight_profiles.update(ae.get("weight_profiles", {}))
                    pivot_tuned_hparams.update(ae.get("pivot_tuned_hparams", {}))
                    for k, vals in ae.get("ablation_tracker", {}).items():
                        ablation_tracker.setdefault(k, []).extend(vals)
                    if ae.get("en_baseline_ref"):
                        en_baseline_ref = ae["en_baseline_ref"]
                    en_retention_rows.extend(ae.get("en_retention_rows", []))
                    eff_rows.extend(ae.get("eff_rows", []))
                continue

            print(f"[run_dev] seed={seed} ({seed_idx + 1}/{len(seeds)}) | arm={arm} starting...", flush=True)
            model = _fresh_base_model(seed)
            arm_gen_outputs: dict[str, dict[str, list[dict[str, Any]]]] = {l: {} for l in langs}
            arm_failure_rows: list[dict[str, Any]] = []
            arm_pivot_curves: dict[str, Any] = {}
            arm_weight_profiles: dict[str, list[float]] = {}
            arm_pivot_tuned: dict[str, dict[str, Any]] = {}
            arm_ablations: dict[str, list[float]] = {}
            arm_en_base_ref: dict[str, float] = {}
            arm_en_ret_rows: list[dict[str, Any]] = []
            arm_eff_rows: list[dict[str, Any]] = []
            if arm == "extended":
                initialize_extended_embeddings(model, base_fast, ext_fast, added_ids, method="subword_mean", seed=seed)
                # Warm up new embeddings on mixed Indic train pool.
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

            # Baseline English retention reference & fixed-device efficiency (seed 0).
            if seed_idx == 0 and arm == "original":
                en_eval = _eval_bundle(model, tok_obj, tasks_dev, pivot_lang, cfg, device)
                en_bpc = evaluate_bpc(model, tok_obj, corpora["dev"][pivot_lang], max_seq_len=int(tr_cfg["max_seq_len"]), device=device)["bpc"]
                en_baseline_ref = {
                    "nli_acc": en_eval["nli_acc"],
                    "qa_f1": en_eval["qa_f1"],
                    "summ_chrf_pp": en_eval["summ_chrf_pp"],
                    "en_bpc": en_bpc,
                }
                arm_en_base_ref = dict(en_baseline_ref)
            if seed_idx == 0:
                for l in (pivot_lang,) + langs:
                    ef = measure_efficiency(
                        model, tok_obj, [ex.get(l) for ex in dev_pivot[:12]],
                        lang=l,
                        max_position_embeddings=int(mspec["max_position_embeddings"]),
                        max_new_tokens=8,
                        device=device,
                    )
                    ef["tokenizer_arm"] = arm
                    eff_rows.append(ef)
                    arm_eff_rows.append(ef)

            # Train shared English task adapter (NLI + QA + summarization combined for compact T4 budget).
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
                print(f"[run_dev]   seed={seed} arm={arm} lang={lang}...", flush=True)
                # Train Indic language adapter (LoRA continued pretraining).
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
                d_lang = extract_lora_deltas(lang_peft, dtype=delta_dtype)
                model = lang_peft.unload()
                del lang_peft
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                # Train Indic-only task adapter.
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

                # Compute D2 pivot similarity on DEV pivot split (real & shuffled control).
                sim_real = compute_pivot_similarity_by_layer(
                    model, tok_obj, dev_pivot, lang,
                    pivot_lang=pivot_lang, metric=str(mg_cfg["pivot_sim_metric"]),
                    shuffled=False, max_seq_len=int(tr_cfg["max_seq_len"]), seed=seed, device=device,
                )
                sim_shuf = compute_pivot_similarity_by_layer(
                    model, tok_obj, dev_pivot, lang,
                    pivot_lang=pivot_lang, metric=str(mg_cfg["pivot_sim_metric"]),
                    shuffled=True, max_seq_len=int(tr_cfg["max_seq_len"]), seed=seed, device=device,
                )
                if seed_idx == 0 and arm == "extended":
                    pivot_curves[lang] = {"real": sim_real, "shuffled": sim_shuf}
                    arm_pivot_curves[lang] = {"real": sim_real, "shuffled": sim_shuf}

                # Tune (gamma, tau) on DEV NLI+QA+Summ composite (fast for tiny, bounded grid for full).
                def _score_delta(deltas: dict[str, torch.Tensor]) -> float:
                    with apply_merged_deltas(model, deltas):
                        res = evaluate_nli(model, tok_obj, tasks_dev["nli"][lang][: min(40, len(tasks_dev["nli"][lang]))], max_seq_len=int(tr_cfg["max_seq_len"]), device=device)
                        return float(res["accuracy"])

                tuned = tune_pivot_hyperparams(
                    d_lang, d_task_en, sim_real["scores"], _score_delta,
                    gamma_grid=mg_cfg["pivot_gamma_grid"],
                    tau_grid=mg_cfg["pivot_tau_grid"],
                    w_min=float(mg_cfg["pivot_w_min"]),
                    w_max=float(mg_cfg["pivot_w_max"]),
                )
                best_g = float(tuned["best"]["gamma"])
                best_t = float(tuned["best"]["tau"])
                if seed_idx == 0 and arm == "extended":
                    weight_profiles[lang] = tuned["best"]["weights"]
                    pivot_tuned_hparams[lang] = {"gamma": best_g, "tau": best_t}
                    arm_weight_profiles[lang] = tuned["best"]["weights"]
                    arm_pivot_tuned[lang] = {"gamma": best_g, "tau": best_t}

                # Lazy one-method-at-a-time merge & eval so only ONE dense delta dict lives in RAM.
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
                        return merge_task_arithmetic(d_lang, d_task_en, lambda_lang=float(mg_cfg["task_arith_lambda_lang"]), lambda_task=float(mg_cfg["task_arith_lambda_task"]))
                    if m_name == "ties_dare":
                        return merge_ties_dare(d_lang, d_task_en, density=float(mg_cfg["ties_density"]), dare_drop_rate=float(mg_cfg["dare_drop_rate"]), seed=seed)
                    if m_name == "pivot_guided":
                        return merge_pivot_guided(d_lang, d_task_en, sim_real["scores"], gamma=best_g, tau=best_t, w_min=float(mg_cfg["pivot_w_min"]), w_max=float(mg_cfg["pivot_w_max"]))[0]
                    raise ValueError(f"Unknown method: {m_name}")

                for method_name in FACTORIAL_METHODS:
                    print(f"[run_dev]     eval seed={seed} arm={arm} lang={lang} method={method_name}", flush=True)
                    deltas = _build_method_deltas(method_name)
                    with apply_merged_deltas(model, deltas):
                        ev = _eval_bundle(model, tok_obj, tasks_dev, lang, cfg, device)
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
                        this_seed_vecs[arm][method_name][lang] = ev["composite_vec"]
                        this_seed_metrics[arm][method_name][lang] = metrics_rec
                        if seed_idx == 0 and method_name in {"zero_shot_en", "averaging", "ties_dare", "pivot_guided"}:
                            gen_outputs_by_lang_sys[lang][f"{arm}__{method_name}"] = ev["summ_preds"]
                            arm_gen_outputs[lang][f"{arm}__{method_name}"] = ev["summ_preds"]
                        if seed_idx == 0 and arm == "extended" and method_name == "pivot_guided":
                            # Capture up to 3 lowest-scoring summarization outputs per language for failure gallery.
                            worst = sorted(ev["summ_preds"], key=lambda r: r["score"])[:3]
                            for wrow in worst:
                                frow = {
                                    "lang": lang,
                                    "task": "summarization",
                                    "system": f"{arm}__{method_name}",
                                    "example_id": wrow["example_id"],
                                    "chrf_pp": round(wrow["score"], 2),
                                    "gold": wrow["gold"][:120],
                                    "prediction": wrow["pred"][:120],
                                }
                                failure_rows.append(frow)
                                arm_failure_rows.append(frow)
                            # English retention check for extended pivot_guided.
                            en_cand = _eval_bundle(model, tok_obj, tasks_dev, pivot_lang, cfg, device)
                            en_bpc_c = evaluate_bpc(model, tok_obj, corpora["dev"][pivot_lang], max_seq_len=int(tr_cfg["max_seq_len"]), device=device)["bpc"]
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

                # Controls & D2 uniform/shuffled ablations (extended arm, seed 0 to keep runtime bounded).
                if seed_idx == 0 and arm == "extended":
                    d_unif, _ = uniform_pivot_ablation(d_lang, d_task_en, sim_real["scores"], tau=best_t)
                    with apply_merged_deltas(model, d_unif):
                        v_unif = _eval_bundle(model, tok_obj, tasks_dev, lang, cfg, device)["composite_mean"]
                        ablation_tracker.setdefault("uniform_vs_pivot:uniform_gamma0", []).append(v_unif)
                        arm_ablations.setdefault("uniform_vs_pivot:uniform_gamma0", []).append(v_unif)
                    del d_unif
                    gc.collect()
                    d_shuf, _ = merge_pivot_guided(d_lang, d_task_en, sim_shuf["scores"], gamma=best_g, tau=best_t)
                    with apply_merged_deltas(model, d_shuf):
                        v_shuf = _eval_bundle(model, tok_obj, tasks_dev, lang, cfg, device)["composite_mean"]
                        ablation_tracker.setdefault("control:shuffled_pivot", []).append(v_shuf)
                        arm_ablations.setdefault("control:shuffled_pivot", []).append(v_shuf)
                    del d_shuf
                    gc.collect()
                    v_pg = seed_metrics["extended"]["pivot_guided"][lang][-1]["composite_mean"]
                    ablation_tracker.setdefault("uniform_vs_pivot:pivot_guided", []).append(v_pg)
                    arm_ablations.setdefault("uniform_vs_pivot:pivot_guided", []).append(v_pg)
                if seed_idx == 0 and arm == "original":
                    v_eq = seed_metrics["original"]["pivot_guided"][lang][-1]["composite_mean"]
                    ablation_tracker.setdefault("control:equal_budget_no_ext", []).append(v_eq)
                    arm_ablations.setdefault("control:equal_budget_no_ext", []).append(v_eq)
                del d_lang
                gc.collect()

            # Free primary model AND task delta BEFORE allocating m_rand so two models
            # never occupy GPU VRAM simultaneously on a 15 GB T4!
            del model
            del d_task_en
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Random embedding init control (seed 0 only).
            if seed_idx == 0 and arm == "extended":
                print(f"[run_dev]   seed={seed} random_embed_init + english_share ablation...", flush=True)
                m_rand = _fresh_base_model(seed)
                initialize_extended_embeddings(m_rand, base_fast, ext_fast, added_ids, method="random", seed=seed + 77)
                mix_ind = [t for l in langs for t in corpora["train"][l][:400]]
                run_embedding_warmup(
                    m_rand, ext_fast, mix_ind, added_ids,
                    num_steps=int(tr_cfg["warmup_steps"]),
                    lr=float(tr_cfg["warmup_lr"]),
                    batch_size=int(tr_cfg["batch_size"]),
                    max_seq_len=int(tr_cfg["max_seq_len"]),
                    seed=seed,
                    device=device,
                )
                for l in langs:
                    v_rnd = _eval_bundle(m_rand, ext_fast, tasks_dev, l, cfg, device)["composite_mean"]
                    ablation_tracker.setdefault("control:random_embed_init", []).append(v_rnd)
                    arm_ablations.setdefault("control:random_embed_init", []).append(v_rnd)
                # English share ablation on first Indic language.
                for es in tr_cfg["english_share_ablation"]:
                    lp, _ = train_lora_language_adapter(
                        m_rand, ext_fast, corpora["train"][langs[0]], corpora["train"][pivot_lang],
                        target_modules=target_mods,
                        num_steps=int(tr_cfg["lora_lm_steps"]),
                        batch_size=int(tr_cfg["batch_size"]),
                        max_seq_len=int(tr_cfg["max_seq_len"]),
                        lr=float(tr_cfg["lora_lm_lr"]),
                        lora_r=int(tr_cfg["lora_r"]),
                        lora_alpha=int(tr_cfg["lora_alpha"]),
                        english_share=float(es),
                        seed=seed,
                        device=device,
                    )
                    bpc_es = evaluate_bpc(lp, ext_fast, corpora["dev"][langs[0]], max_seq_len=int(tr_cfg["max_seq_len"]), device=device)["bpc"]
                    ablation_tracker.setdefault(f"english_share:{es:.2f}", []).append(bpc_es)
                    arm_ablations.setdefault(f"english_share:{es:.2f}", []).append(bpc_es)
                    m_rand = lp.unload()
                    del lp
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                del m_rand
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            arm_payload: dict[str, Any] = {
                "seed": seed,
                "arm": arm,
                "vecs": this_seed_vecs[arm],
                "metrics": this_seed_metrics[arm],
            }
            if seed_idx == 0:
                arm_payload["arm_extras"] = {
                    "gen_outputs": arm_gen_outputs,
                    "failure_rows": arm_failure_rows,
                    "pivot_curves": arm_pivot_curves,
                    "weight_profiles": arm_weight_profiles,
                    "pivot_tuned_hparams": arm_pivot_tuned,
                    "ablation_tracker": arm_ablations,
                    "en_baseline_ref": arm_en_base_ref,
                    "en_retention_rows": arm_en_ret_rows,
                    "eff_rows": arm_eff_rows,
                }
            save_json_with_meta(arm_cache, arm_payload, mode=mode, git_hash=git_hash)
            print(f"[run_dev] seed={seed} arm={arm} DONE & checkpointed!", flush=True)

        seed_payload: dict[str, Any] = {
            "seed": seed,
            "completed": True,
            "seed_vecs": this_seed_vecs,
            "seed_metrics": this_seed_metrics,
        }
        if seed_idx == 0:
            seed_payload["seed0_extras"] = {
                "gen_outputs_by_lang_sys": gen_outputs_by_lang_sys,
                "failure_rows": failure_rows,
                "pivot_curves": pivot_curves,
                "weight_profiles": weight_profiles,
                "pivot_tuned_hparams": pivot_tuned_hparams,
                "ablation_tracker": ablation_tracker,
                "en_baseline_ref": en_baseline_ref,
                "en_retention_rows": en_retention_rows,
                "eff_rows": eff_rows,
            }
        save_json_with_meta(seed_cache, seed_payload, mode=mode, git_hash=git_hash)

    # Aggregate factorial main table.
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

    # Paired bootstrap tests: extended pivot_guided vs every other extended method & original pivot_guided.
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

    # D3 interaction table across pooled Indic examples.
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

    # Fertility parity summary table from Phase 2.
    fert_rows = [
        r for r in phase2_summary["curve_rows"]
        if r["strategy"] in {"baseline", phase2_summary["selection"]["selected_strategy"]}
    ]

    ablation_rows = []
    for key, vals in sorted(ablation_tracker.items()):
        group, setting = key.split(":", 1)
        ci = bootstrap_ci(vals, n_boot=min(n_boot, 500), seed=seeds[0])
        ablation_rows.append(
            {
                "ablation": group,
                "setting": setting,
                "mean_indic_composite": round(ci["mean"], 4),
                "ci_low": round(ci["ci_low"], 4),
                "ci_high": round(ci["ci_high"], 4),
                "note": "BPC (lower better)" if group == "english_share" else "composite (higher better)",
            }
        )

    ret_eff_rows: list[dict[str, Any]] = []
    for er in eff_rows:
        ret_eff_rows.append(
            {
                "section": "efficiency",
                "tokenizer_arm": er["tokenizer_arm"],
                "lang": er["lang"],
                "tokens_per_sentence": round(er["tokens_per_sentence"], 2),
                "chars_per_token": round(er["chars_per_token"], 3),
                "effective_context_chars": round(er["effective_context_chars"], 1),
                "latency_ms_per_ex": round(er["latency_ms_per_example"], 2),
                "peak_memory_mb": round(er["peak_memory_mb"], 2),
                "device_name": er["device_name"],
            }
        )

    # Write ALL 7 tables (CSV + MD)
    table_paths = {
        "table_fertility_parity": _write_table(fert_rows, tables_dir / "table_fertility_parity", mode),
        "table_factorial_main": _write_table(factorial_rows, tables_dir / "table_factorial_main", mode),
        "table_paired_tests": _write_table(paired_rows, tables_dir / "table_paired_tests", mode),
        "table_d3_interaction": _write_table(d3_rows, tables_dir / "table_d3_interaction", mode),
        "table_retention_efficiency": _write_table(ret_eff_rows, tables_dir / "table_retention_efficiency", mode),
        "table_controls_ablations": _write_table(ablation_rows, tables_dir / "table_controls_ablations", mode),
        "table_failure_samples": _write_table(failure_rows, tables_dir / "table_failure_samples", mode),
    }

    # Write English retention JSON + separate CSV
    _write_table(en_retention_rows, tables_dir / "table_english_retention", mode)

    # Generate ALL 6 figures
    fig_paths = _generate_figures(
        figs_dir,
        mode=mode,
        phase2_summary=phase2_summary,
        pivot_curves=pivot_curves,
        weight_profiles=weight_profiles,
        factorial_rows=factorial_rows,
        eff_rows=eff_rows,
        ablation_rows=ablation_rows,
        langs=langs,
    )

    audit_info: dict[str, Any] = {}
    if export_audit:
        task_checks = {
            l: [
                {"task": ex.task, "example_id": ex.example_id, "input_text": ex.input_text, "gold": ex.answers[0] if ex.answers else ex.target_text}
                for ex in (tasks_dev["nli"][l][:10] + tasks_dev["qa"][l][:10] + tasks_dev["summarization"][l][:10])
            ]
            for l in langs
        }
        audit_info = export_blind_sheets(
            gen_outputs_by_lang_sys,
            task_checks,
            audit_dir,
            gen_rows_per_lang=int(cfg["eval"]["audit_gen_rows_per_lang"]),
            label_rows_per_lang=int(cfg["eval"]["audit_label_rows_per_lang"]),
            seed=seeds[0],
        )

    summary = {
        "split": split,
        "base_model_hf_id": mspec["hf_id"],
        "selected_phase2": phase2_summary["selection"],
        "pivot_tuned_hparams": pivot_tuned_hparams,
        "pivot_curves": pivot_curves,
        "weight_profiles": weight_profiles,
        "d3_interaction": d3_res,
        "english_baseline": en_baseline_ref,
        "english_retention": en_retention_rows,
        "triggers_h4_collapse": any(r["triggers_h4_collapse"] for r in en_retention_rows),
        "tables": {k: [str(p[0]), str(p[1])] for k, p in table_paths.items()},
        "figures": fig_paths,
        "audit": audit_info,
        "test_split_touched": False,
    }
    save_json_with_meta(out_root / "stageA_summary.json", summary, mode=mode, git_hash=git_hash, config=cfg)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DEV 2x7 factorial evaluation suite.")
    parser.add_argument("--config", required=True, help="Config YAML path.")
    parser.add_argument("--split", default="dev", help="Must be 'dev' (refuses 'test'/'devtest').")
    parser.add_argument("--work-dir", default=None, help="Optional override output directory.")
    args = parser.parse_args()
    run_dev_evaluation(args.config, split=args.split, work_dir=args.work_dir)


if __name__ == "__main__":
    main()
