"""D1: Fertility-balanced merge-budget allocation across Hindi, Telugu, and Tamil.

Viva explanation of the three compared allocation rules:
  Given a total new-token budget ``B``, per-language topologically ordered
  candidate merge queues ``M_hi, M_te, M_ta``, and a parallel tuning split
  ``dev_tune`` (disjoint from ``dev_pivot`` and held-out ``devtest``):

  1. ``equal``: Round-robin equal share ``B/3`` new tokens per language.
     Ignores that Telugu (11.35 tok/word) and Tamil (9.97) are ~2x worse than
     Hindi (4.77) on baseline Qwen2.5-0.5B!
  2. ``corpus_proportional``: Allocates budget proportional to raw training
     corpus character counts. Mirrors standard multilingual BPE sampling
     where high-volume languages dominate the merge budget.
  3. ``fertility_balanced`` (D1): Iterative greedy parity rule. In each round,
     we extend the current tokenizer, measure fertility ``f_l`` on ``dev_tune``
     parallel sentences for every language ``l`` with remaining candidate merges,
     and give the next batch of ``delta_B`` new merges to the language with the
     **highest current fertility** ``l* = argmax_l f_l`` (equivalently, the
     worst parity ratio relative to English ``f_l / f_en``). This directly
     targets worst-language parity rather than treating languages uniformly.
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from data.corpora import build_tiny_corpora, load_monolingual_corpora
from data.parallel import ParallelExample, build_tiny_parallel, load_flores_dev
from eval.repro import SMOKE_BANNER, load_config, require_clean_git, save_json_with_meta
from tokenizer.extend import (
    export_extension_patch,
    extend_bpe_tokenizer,
    verify_tokenizer_extension,
)
from tokenizer.metrics import compute_fertility, compute_fertility_parity
from tokenizer.train_bpe import build_tiny_base_tokenizer_json, learn_continued_bpe_merges

QWEN25_TOKENIZER_URL = "https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/tokenizer.json"


def _pull_distinct_merges(
    queue: list[tuple[str, str]],
    cursor: int,
    count: int,
    known_vocab: set[str],
    selected: list[tuple[str, str]],
) -> tuple[int, int]:
    """Pull up to ``count`` new non-colliding topological merges from ``queue``."""
    added = 0
    while cursor < len(queue) and added < count:
        a, b = queue[cursor]
        cursor += 1
        merged = a + b
        # Ensure operands already exist in current joint vocab (true for sequential prefixes).
        if a not in known_vocab or b not in known_vocab:
            continue
        if merged in known_vocab:
            continue
        known_vocab.add(merged)
        selected.append((a, b))
        added += 1
    return cursor, added


def allocate_merges(
    base_tokenizer_json: dict[str, Any],
    merges_by_lang: Mapping[str, list[tuple[str, str]]],
    dev_tune_parallel: Sequence[ParallelExample],
    *,
    budget: int,
    strategy: str,
    batch_size: int = 200,
    corpus_sizes: Mapping[str, int] | None = None,
    indic_langs: Sequence[str] = ("hi", "te", "ta"),
    pivot_lang: str = "en",
    upgrade_indic_marks: bool = True,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Allocate ``budget`` new BPE merges across ``indic_langs`` using ``strategy``.

    Returns:
        ``(selected_merges, allocation_report)`` where ``allocation_report``
        contains per-language merge counts and per-round fertility trajectory.
    """
    if strategy not in {"equal", "corpus_proportional", "fertility_balanced"}:
        raise ValueError(f"Unknown allocation strategy: {strategy!r}")

    known_vocab: set[str] = set(base_tokenizer_json["model"]["vocab"].keys())
    for added in base_tokenizer_json.get("added_tokens", []):
        known_vocab.add(added["content"])

    cursors: dict[str, int] = {l: 0 for l in indic_langs}
    counts: dict[str, int] = {l: 0 for l in indic_langs}
    selected: list[tuple[str, str]] = []
    trajectory: list[dict[str, Any]] = []

    if strategy == "equal":
        per_lang = budget // len(indic_langs)
        rem = budget - per_lang * len(indic_langs)
        targets = {l: per_lang + (1 if i < rem else 0) for i, l in enumerate(indic_langs)}
        for lang in indic_langs:
            cursors[lang], added = _pull_distinct_merges(
                merges_by_lang[lang], cursors[lang], targets[lang], known_vocab, selected
            )
            counts[lang] += added
        # Top up from any language with remaining merges if one exhausted early.
        while len(selected) < budget:
            progressed = False
            for lang in indic_langs:
                if len(selected) >= budget:
                    break
                cursors[lang], added = _pull_distinct_merges(
                    merges_by_lang[lang], cursors[lang], 1, known_vocab, selected
                )
                if added:
                    counts[lang] += added
                    progressed = True
            if not progressed:
                break

    elif strategy == "corpus_proportional":
        sizes = {l: int((corpus_sizes or {}).get(l, 1)) for l in indic_langs}
        total_sz = max(sum(sizes.values()), 1)
        targets = {l: int(round(budget * (sizes[l] / total_sz))) for l in indic_langs}
        # Adjust rounding residual onto largest-corpus language.
        diff = budget - sum(targets.values())
        if diff != 0:
            top_lang = max(indic_langs, key=lambda l: sizes[l])
            targets[top_lang] = max(0, targets[top_lang] + diff)
        for lang in indic_langs:
            cursors[lang], added = _pull_distinct_merges(
                merges_by_lang[lang], cursors[lang], targets[lang], known_vocab, selected
            )
            counts[lang] += added
        while len(selected) < budget:
            progressed = False
            for lang in indic_langs:
                if len(selected) >= budget:
                    break
                cursors[lang], added = _pull_distinct_merges(
                    merges_by_lang[lang], cursors[lang], 1, known_vocab, selected
                )
                if added:
                    counts[lang] += added
                    progressed = True
            if not progressed:
                break

    else:
        # D1 fertility_balanced: greedily allocate each batch to the language with
        # the highest current fertility on dev_tune parallel sentences.
        round_idx = 0
        while len(selected) < budget:
            avail = [l for l in indic_langs if cursors[l] < len(merges_by_lang[l])]
            if not avail:
                break
            cur_tok, _, _ = extend_bpe_tokenizer(
                base_tokenizer_json,
                selected,
                upgrade_indic_marks=upgrade_indic_marks,
            )
            cur_ferts = {
                l: compute_fertility(cur_tok, [ex.get(l) for ex in dev_tune_parallel], lang=l)["fertility"]
                for l in avail
            }
            # Choose language with worst current fertility (lexicographic tie-break).
            chosen_lang = max(avail, key=lambda l: (cur_ferts[l], l))
            step_n = min(batch_size, budget - len(selected))
            cursors[chosen_lang], added = _pull_distinct_merges(
                merges_by_lang[chosen_lang], cursors[chosen_lang], step_n, known_vocab, selected
            )
            if added == 0:
                # Exhausted valid merges for this language.
                cursors[chosen_lang] = len(merges_by_lang[chosen_lang])
                continue
            counts[chosen_lang] += added
            trajectory.append(
                {
                    "round": round_idx,
                    "chosen_lang": chosen_lang,
                    "added": added,
                    "total_selected": len(selected),
                    "pre_round_fertility": {k: round(v, 4) for k, v in cur_ferts.items()},
                }
            )
            round_idx += 1

    return selected, {
        "strategy": strategy,
        "requested_budget": budget,
        "actual_selected": len(selected),
        "per_lang_counts": counts,
        "trajectory": trajectory,
    }


def _load_or_fetch_base_tokenizer_json(cfg: dict[str, Any]) -> dict[str, Any]:
    if cfg.get("offline", False) or cfg["model_spec"]["family"] == "gpt2":
        return build_tiny_base_tokenizer_json()
    hf_id = cfg["model_spec"]["hf_id"]
    cache_path = Path(cfg.get("cache_dir", "data_cache")) / "tokenizers" / f"{cfg['base_model_key']}_tokenizer.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        url = f"https://huggingface.co/{hf_id}/resolve/main/tokenizer.json"
        req = urllib.request.Request(url, headers={"User-Agent": "p11-indic-fertility/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            cache_path.write_bytes(resp.read())
    with cache_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def select_best_extension(
    curve_rows: Sequence[dict[str, Any]],
    *,
    min_marginal_gain_per_1k: float = 0.08,
) -> dict[str, Any]:
    """Select ``(allocation_rule, extension_size)`` strictly on ``dev_tune``.

    Rule:
      1. Compare strategies at the largest budget using worst-language parity
         ratio (``max_parity_ratio``); pick the best strategy (tie-breaking in
         favor of ``fertility_balanced`` if equal within ``1e-4``).
      2. Along that strategy's budget curve, pick the first budget ``B`` after
         which the marginal drop in ``max_fertility`` per 1,000 added tokens
         falls below ``min_marginal_gain_per_1k`` (or the largest budget if all
         steps stay worthwhile).
    """
    candidates = [r for r in curve_rows if r["split"] == "dev_tune" and r["strategy"] != "baseline"]
    if not candidates:
        raise ValueError("No dev_tune candidate rows available for extension selection.")
    max_b = max(r["extension_size"] for r in candidates)
    at_max = [r for r in candidates if r["extension_size"] == max_b]
    # Tie-break order: lowest max_parity_ratio, lowest mean_parity_ratio, prefer fertility_balanced.
    best_at_max = min(
        at_max,
        key=lambda r: (
            round(r["max_parity_ratio"], 4),
            round(r["mean_parity_ratio"], 4),
            0 if r["strategy"] == "fertility_balanced" else 1,
        ),
    )
    best_strategy = best_at_max["strategy"]
    strat_rows = sorted(
        [r for r in candidates if r["strategy"] == best_strategy],
        key=lambda r: r["extension_size"],
    )
    chosen = strat_rows[-1]
    for i in range(len(strat_rows) - 1):
        cur, nxt = strat_rows[i], strat_rows[i + 1]
        db = max(nxt["extension_size"] - cur["extension_size"], 1)
        gain_per_1k = (cur["max_indic_fertility"] - nxt["max_indic_fertility"]) / (db / 1000.0)
        if gain_per_1k < min_marginal_gain_per_1k:
            chosen = cur
            break
    return {
        "selected_strategy": best_strategy,
        "selected_extension_size": int(chosen["extension_size"]),
        "dev_tune_max_parity_ratio": float(chosen["max_parity_ratio"]),
        "dev_tune_mean_parity_ratio": float(chosen["mean_parity_ratio"]),
        "selection_rule": f"min max_parity_ratio on dev_tune, marginal gain >= {min_marginal_gain_per_1k}/1k",
    }


def run_phase2_intrinsic(config_path: str | Path) -> dict[str, Any]:
    """Run Phase 2 continued BPE training, D1 allocation, and DEV intrinsic evaluation.

    Never touches ``flores_devtest`` in real mode (pre-freeze rule).
    """
    cfg = load_config(config_path)
    mode = cfg["mode"]
    git_hash = require_clean_git(mode)
    out_dir = Path(cfg["output_dir"]) / "phase2_intrinsic"
    out_dir.mkdir(parents=True, exist_ok=True)

    indic_langs = tuple(cfg["languages"])
    pivot_lang = cfg["pivot_language"]
    tok_cfg = cfg["tokenizer"]
    extension_sizes = [int(x) for x in tok_cfg["extension_sizes"]]
    max_budget = max(extension_sizes)
    batch_size = int(tok_cfg["allocation_batch_size"])
    strategies = list(tok_cfg["allocation_strategies"])
    upgrade_indic_marks = bool(tok_cfg.get("upgrade_indic_marks", True))
    max_unique_words = int(tok_cfg.get("max_unique_words", 40000))

    base_json = _load_or_fetch_base_tokenizer_json(cfg)

    if cfg.get("offline", False):
        data_cfg = cfg["data"]
        parallel_splits = build_tiny_parallel(
            dev_tune_size=int(data_cfg["tiny_dev_tune_size"]),
            dev_pivot_size=int(data_cfg["tiny_pivot_size"]),
            devtest_size=int(data_cfg["tiny_devtest_size"]),
        )
        corpora = build_tiny_corpora(
            train_paras=int(data_cfg["tiny_corpus_paras_train"]),
            dev_paras=int(data_cfg["tiny_corpus_paras_dev"]),
            test_paras=int(data_cfg["tiny_corpus_paras_test"]),
        )
    else:
        data_cfg = cfg["data"]
        parallel_splits = load_flores_dev(
            cache_dir=cfg["cache_dir"],
            dev_tune_size=int(data_cfg["flores_dev_tune_size"]),
            seed=int(cfg["seeds"][0]),
        )
        forbidden: list[str] = []
        for split_rows in parallel_splits.values():
            for ex in split_rows:
                forbidden.extend([ex.en, ex.hi, ex.te, ex.ta])
        corpora = load_monolingual_corpora(
            langs=list(indic_langs) + [pivot_lang],
            cache_dir=cfg["cache_dir"],
            train_chars_per_lang=tok_cfg.get("corpus_chars_per_lang"),
            dev_paras_per_lang=int(data_cfg["corpus_dev_paras_per_lang"]),
            test_paras_per_lang=int(data_cfg["corpus_test_paras_per_lang"]),
            forbidden_texts=forbidden,
            include_test=False,
            seed=int(cfg["seeds"][0]),
        )

    dev_tune = parallel_splits["dev_tune"]
    dev_eval = parallel_splits["dev_pivot"]  # unseen by D1 allocator!
    corpus_sizes = {l: sum(len(t) for t in corpora["train"][l]) for l in indic_langs}

    # Learn per-language candidate merge queues up to max_budget (enough for any single-lang allocation).
    merges_by_lang: dict[str, list[tuple[str, str]]] = {}
    for lang in indic_langs:
        print(f"[Phase 2] Learning up to {max_budget} continued BPE merges for {lang}...", flush=True)
        merges_by_lang[lang] = learn_continued_bpe_merges(
            base_json,
            corpora["train"][lang],
            num_merges=max_budget,
            max_unique_words=max_unique_words,
            upgrade_indic_marks=upgrade_indic_marks,
        )
        print(f"[Phase 2]   {lang}: learned {len(merges_by_lang[lang])} candidate merges", flush=True)

    # Evaluate baseline tokenizer (0 new merges).
    base_tok, _, _ = extend_bpe_tokenizer(base_json, [], upgrade_indic_marks=False)
    curve_rows: list[dict[str, Any]] = []
    parity_details: dict[str, Any] = {}

    def _record_eval(strategy: str, budget: int, tok: Any, alloc_counts: dict[str, int]) -> None:
        for split_label, rows in [("dev_tune", dev_tune), ("dev_eval", dev_eval)]:
            p = compute_fertility_parity(tok, rows, indic_langs=indic_langs, pivot_lang=pivot_lang)
            row = {
                "banner": SMOKE_BANNER if mode != "real" else "",
                "strategy": strategy,
                "extension_size": budget,
                "split": split_label,
                "en_fertility": round(p["by_lang"][pivot_lang]["fertility"], 4),
                "hi_fertility": round(p["by_lang"]["hi"]["fertility"], 4),
                "te_fertility": round(p["by_lang"]["te"]["fertility"], 4),
                "ta_fertility": round(p["by_lang"]["ta"]["fertility"], 4),
                "hi_parity": round(p["by_lang"]["hi"]["parity_ratio"], 4),
                "te_parity": round(p["by_lang"]["te"]["parity_ratio"], 4),
                "ta_parity": round(p["by_lang"]["ta"]["parity_ratio"], 4),
                "hi_tok_per_sent": round(p["by_lang"]["hi"]["tokens_per_sentence"], 2),
                "te_tok_per_sent": round(p["by_lang"]["te"]["tokens_per_sentence"], 2),
                "ta_tok_per_sent": round(p["by_lang"]["ta"]["tokens_per_sentence"], 2),
                "max_indic_fertility": round(
                    max(p["by_lang"][l]["fertility"] for l in indic_langs), 4
                ),
                "max_parity_ratio": round(p["max_parity_ratio"], 4),
                "mean_parity_ratio": round(p["mean_parity_ratio"], 4),
                "alloc_hi": alloc_counts.get("hi", 0),
                "alloc_te": alloc_counts.get("te", 0),
                "alloc_ta": alloc_counts.get("ta", 0),
            }
            curve_rows.append(row)
            parity_details[f"{strategy}_{budget}_{split_label}"] = p

    _record_eval("baseline", 0, base_tok, {l: 0 for l in indic_langs})

    # Keep small verification sample spanning all 4 languages.
    verify_samples = [
        ex.get(lang) for ex in dev_tune[:10] for lang in (pivot_lang,) + indic_langs
    ]

    cached_patches: dict[tuple[str, int], tuple[list[tuple[str, str]], list[int], dict[str, Any]]] = {}
    for strategy in strategies:
        for budget in extension_sizes:
            print(f"[Phase 2] Evaluating strategy={strategy} budget={budget}...", flush=True)
            selected, alloc_report = allocate_merges(
                base_json,
                merges_by_lang,
                dev_tune,
                budget=budget,
                strategy=strategy,
                batch_size=batch_size,
                corpus_sizes=corpus_sizes,
                indic_langs=indic_langs,
                pivot_lang=pivot_lang,
                upgrade_indic_marks=upgrade_indic_marks,
            )
            ext_tok, ext_json, added_ids = extend_bpe_tokenizer(
                base_json,
                selected,
                upgrade_indic_marks=upgrade_indic_marks,
            )
            ver = verify_tokenizer_extension(
                base_json,
                ext_tok,
                ext_json,
                verify_samples,
                check_full_vocab=(budget == extension_sizes[-1]),
            )
            alloc_report["verification"] = ver
            _record_eval(strategy, budget, ext_tok, alloc_report["per_lang_counts"])
            cached_patches[(strategy, budget)] = (selected, added_ids, alloc_report)

    selection = select_best_extension(
        curve_rows,
        min_marginal_gain_per_1k=float(tok_cfg.get("selection_min_marginal_fertility_gain_per_1k", 0.08)),
    )
    sel_key = (selection["selected_strategy"], selection["selected_extension_size"])
    sel_merges, sel_added_ids, sel_alloc_report = cached_patches[sel_key]

    # Save fertility curve CSV.
    csv_path = out_dir / "fertility_curve_dev.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        writer.writeheader()
        writer.writerows(curve_rows)

    # Save compact selected extension patch JSON (< 1 MB).
    patch_path = export_extension_patch(
        out_dir / "selected_extension_patch.json",
        base_model_hf_id=cfg["model_spec"]["hf_id"],
        selected_merges=sel_merges,
        added_token_ids=sel_added_ids,
        allocation_rule=selection["selected_strategy"],
        extension_size=selection["selected_extension_size"],
        upgrade_indic_marks=upgrade_indic_marks,
        meta={"mode": mode, "git_hash": git_hash, "allocation_report": sel_alloc_report},
    )

    summary = {
        "selection": selection,
        "corpus_chars_train": corpus_sizes,
        "candidate_merges_learned": {l: len(v) for l, v in merges_by_lang.items()},
        "curve_rows": curve_rows,
        "selected_allocation_report": sel_alloc_report,
        "parity_details": parity_details,
        "patch_path": str(patch_path),
        "devtest_touched": False,
    }
    save_json_with_meta(
        out_dir / "parity_dev.json",
        summary,
        mode=mode,
        git_hash=git_hash,
        config=cfg,
    )
    print(
        f"[Phase 2] DONE! Selected={sel_key}, "
        f"dev_tune max_parity={selection['dev_tune_max_parity_ratio']:.3f}x -> {out_dir}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 BPE extension & D1 allocation (DEV only).")
    parser.add_argument("--config", required=True, help="Path to config YAML (tiny.yaml or full.yaml).")
    args = parser.parse_args()
    run_phase2_intrinsic(args.config)


if __name__ == "__main__":
    main()
