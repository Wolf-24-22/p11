"""Automatic task evaluation for NLI, extractive QA, and summarization.

Generation quality for Indic languages MUST use more than one metric including
a character-level metric (here **chrF++**: char n-grams 1..6 + word n-grams
1..2, beta=2.0) alongside **ROUGE-L F1**, because pure word-level exact match
is brittle for morphologically rich agglutinative scripts like Telugu and Tamil.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from data.normalize import normalize_for_qa_eval, normalize_text
from data.tasks import TaskExample


def _encode(tokenizer: Any, text: str) -> list[int]:
    try:
        enc = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        enc = tokenizer.encode(text)
    return list(enc.ids) if hasattr(enc, "ids") else list(enc)


def _decode(tokenizer: Any, ids: Sequence[int]) -> str:
    try:
        return tokenizer.decode(list(ids), skip_special_tokens=True)
    except TypeError:
        return tokenizer.decode(list(ids))


@torch.no_grad()
def _score_continuation_logprob(
    model: Any,
    prompt_ids: list[int],
    cand_ids: list[int],
    max_seq_len: int,
    device: torch.device,
) -> float:
    """Return summed log-probability ``log P(cand | prompt)``."""
    if not cand_ids:
        return float("-inf")
    max_prompt = max(1, max_seq_len - len(cand_ids))
    p = prompt_ids[-max_prompt:]
    full = p + cand_ids
    input_ids = torch.tensor([full], dtype=torch.long, device=device)
    start = len(p) - 1
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        try:
            out_logits = model(input_ids=input_ids, use_cache=False).logits[0]
        except TypeError:
            out_logits = model(input_ids=input_ids).logits[0]
    # Slice only the candidate continuation rows before upcasting to fp32.
    cand_logits = out_logits[start : start + len(cand_ids)].float()
    log_probs = F.log_softmax(cand_logits, dim=-1)
    total = 0.0
    for offset, tid in enumerate(cand_ids):
        total += float(log_probs[offset, tid].item())
    return total


@torch.no_grad()
def _greedy_generate_text(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int,
    max_seq_len: int,
    device: torch.device,
) -> str:
    """Deterministic greedy decoding stopping on EOS or newline."""
    prompt_ids = _encode(tokenizer, prompt)
    max_prompt = max(1, max_seq_len - max_new_tokens)
    prompt_ids = prompt_ids[-max_prompt:]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = int(eos_id) if eos_id is not None else 0

    if hasattr(model, "generate"):
        attn_mask = torch.ones_like(input_ids)
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": int(pad_id),
        }
        if eos_id is not None:
            gen_kwargs["eos_token_id"] = int(eos_id)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            out_ids = model.generate(**gen_kwargs)
        gen_ids = out_ids[0, input_ids.size(1) :].tolist()
    else:
        gen_ids = []
        for _ in range(max_new_tokens):
            out = model(input_ids=input_ids)
            next_id = int(out.logits[0, -1].argmax(dim=-1).item())
            if eos_id is not None and next_id == int(eos_id):
                break
            gen_ids.append(next_id)
            input_ids = torch.cat(
                [input_ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1
            )
            if "\n" in _decode(tokenizer, [next_id]):
                break

    text = _decode(tokenizer, gen_ids).split("\n")[0].strip()
    return text


@torch.no_grad()
def _greedy_generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int,
    max_seq_len: int,
    device: torch.device,
    batch_size: int | None = None,
) -> list[str]:
    """Batched left-padded greedy decoding on CUDA (single-example path on CPU/mocks)."""
    if not prompts:
        return []
    eff_bs = batch_size if batch_size is not None else (12 if device.type == "cuda" else 1)
    if eff_bs <= 1 or not hasattr(model, "generate"):
        return [
            _greedy_generate_text(
                model,
                tokenizer,
                p,
                max_new_tokens=max_new_tokens,
                max_seq_len=max_seq_len,
                device=device,
            )
            for p in prompts
        ]

    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = int(eos_id) if eos_id is not None else 0
    max_prompt = max(1, max_seq_len - max_new_tokens)

    outputs: list[str] = []
    for start in range(0, len(prompts), eff_bs):
        chunk = prompts[start : start + eff_bs]
        encoded = [_encode(tokenizer, p)[-max_prompt:] or [int(pad_id)] for p in chunk]
        max_len = max(len(ids) for ids in encoded)
        input_ids = torch.full((len(chunk), max_len), int(pad_id), dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for i, ids in enumerate(encoded):
            # Left-pad so generated tokens all start cleanly at column max_len.
            offset = max_len - len(ids)
            input_ids[i, offset:] = torch.tensor(ids, dtype=torch.long, device=device)
            attn_mask[i, offset:] = 1

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": int(pad_id),
        }
        if eos_id is not None:
            gen_kwargs["eos_token_id"] = int(eos_id)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            out_ids = model.generate(**gen_kwargs)
        for i in range(len(chunk)):
            gen_ids = out_ids[i, max_len:].tolist()
            outputs.append(_decode(tokenizer, gen_ids).split("\n")[0].strip())
    return outputs


@torch.no_grad()
def _score_nli_batch_cuda(
    model: Any,
    tokenizer: Any,
    examples: Sequence[TaskExample],
    max_seq_len: int,
    device: torch.device,
    batch_size: int = 8,
) -> list[list[float]]:
    """Fast low-VRAM batched right-padded NLI candidate scoring on CUDA.

    Upcasts and log-softmaxes ONLY the ``c_len`` (1-3) candidate rows per
    example instead of materializing full-sequence ``[B, T, V]`` fp32 logits
    (avoids ~6+ GiB spike on Qwen2.5's 151,936 vocab).
    """
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        pad_id = int(eos_id) if eos_id is not None else 0

    flat_items: list[tuple[int, int, list[int], int, int]] = []
    out_scores: list[list[float]] = [[float("-inf")] * len(ex.choices) for ex in examples]
    for ex_idx, ex in enumerate(examples):
        p_ids = _encode(tokenizer, ex.input_text)
        for ch_idx, ch in enumerate(ex.choices):
            c_ids = _encode(tokenizer, ch)
            if not c_ids:
                continue
            max_prompt = max(1, max_seq_len - len(c_ids))
            p = p_ids[-max_prompt:]
            flat_items.append((ex_idx, ch_idx, p + c_ids, len(p), len(c_ids)))

    for start in range(0, len(flat_items), batch_size):
        chunk = flat_items[start : start + batch_size]
        max_len = max(len(item[2]) for item in chunk)
        input_ids = torch.full((len(chunk), max_len), int(pad_id), dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for i, (_, _, full, _, _) in enumerate(chunk):
            input_ids[i, : len(full)] = torch.tensor(full, dtype=torch.long, device=device)
            attn_mask[i, : len(full)] = 1
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            try:
                out_logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            except TypeError:
                out_logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
        for i, (ex_idx, ch_idx, full, p_len, c_len) in enumerate(chunk):
            pos_start = p_len - 1
            cand_logits = out_logits[i, pos_start : pos_start + c_len].float()
            cand_lp = F.log_softmax(cand_logits, dim=-1)
            total = 0.0
            for offset in range(c_len):
                total += float(cand_lp[offset, full[p_len + offset]].item())
            out_scores[ex_idx][ch_idx] = total
        del out_logits
    return out_scores


def evaluate_nli(
    model: Any,
    tokenizer: Any,
    examples: Sequence[TaskExample],
    *,
    max_seq_len: int = 256,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate 3-way NLI via verbalizer log-likelihood scoring."""
    model.eval()
    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    y_true: list[int] = []
    y_pred: list[int] = []
    correct_vec: list[float] = []
    predictions: list[dict[str, Any]] = []

    if target_device.type == "cuda" and examples:
        all_scores = _score_nli_batch_cuda(model, tokenizer, examples, max_seq_len, target_device)
    else:
        all_scores = [
            [
                _score_continuation_logprob(model, _encode(tokenizer, ex.input_text), _encode(tokenizer, ch), max_seq_len, target_device)
                for ch in ex.choices
            ]
            for ex in examples
        ]

    for ex, scores in zip(examples, all_scores):
        pred = int(max(range(len(scores)), key=lambda i: scores[i]))
        gold = int(ex.label_idx if ex.label_idx is not None else 0)
        is_ok = 1.0 if pred == gold else 0.0
        y_true.append(gold)
        y_pred.append(pred)
        correct_vec.append(is_ok)
        predictions.append(
            {
                "example_id": ex.example_id,
                "lang": ex.lang,
                "input_text": ex.input_text,
                "gold": ex.choices[gold].strip() if ex.choices else str(gold),
                "pred": ex.choices[pred].strip() if ex.choices else str(pred),
                "score": is_ok,
            }
        )

    acc = (sum(correct_vec) / len(correct_vec)) if correct_vec else 0.0
    mf1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if y_true else 0.0
    return {
        "task": "nli",
        "num_examples": len(examples),
        "accuracy": acc,
        "macro_f1": mf1,
        "primary_metric": "accuracy",
        "primary_score": acc,
        "per_example_scores": correct_vec,
        "predictions": predictions,
    }


def _qa_token_f1(pred: str, gold: str, lang: str) -> float:
    p_toks = normalize_for_qa_eval(pred, lang=lang).split()
    g_toks = normalize_for_qa_eval(gold, lang=lang).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_toks)
    recall = num_same / len(g_toks)
    return 2.0 * precision * recall / (precision + recall)


def evaluate_qa(
    model: Any,
    tokenizer: Any,
    examples: Sequence[TaskExample],
    *,
    max_new_tokens: int = 32,
    max_seq_len: int = 384,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate extractive QA with Unicode-normalized Token F1 and Exact Match."""
    model.eval()
    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    f1_vec: list[float] = []
    em_vec: list[float] = []
    predictions: list[dict[str, Any]] = []

    preds = _greedy_generate_batch(
        model,
        tokenizer,
        [ex.input_text for ex in examples],
        max_new_tokens=max_new_tokens,
        max_seq_len=max_seq_len,
        device=target_device,
    )
    for ex, pred in zip(examples, preds):
        refs = ex.answers if ex.answers else (ex.target_text.strip(),)
        norm_p = normalize_for_qa_eval(pred, lang=ex.lang)
        em = max(1.0 if norm_p == normalize_for_qa_eval(r, lang=ex.lang) else 0.0 for r in refs)
        f1 = max(_qa_token_f1(pred, r, lang=ex.lang) for r in refs)
        f1_vec.append(f1)
        em_vec.append(em)
        predictions.append(
            {
                "example_id": ex.example_id,
                "lang": ex.lang,
                "input_text": ex.input_text,
                "gold": refs[0],
                "pred": pred,
                "score": f1,
                "em": em,
            }
        )

    mean_f1 = (sum(f1_vec) / len(f1_vec)) if f1_vec else 0.0
    mean_em = (sum(em_vec) / len(em_vec)) if em_vec else 0.0
    return {
        "task": "qa",
        "num_examples": len(examples),
        "f1": mean_f1,
        "exact_match": mean_em,
        "primary_metric": "f1",
        "primary_score": mean_f1,
        "per_example_scores": f1_vec,
        "predictions": predictions,
    }


def _ngram_counts(seq: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    if len(seq) < n:
        return Counter()
    return Counter(tuple(seq[i : i + n]) for i in range(len(seq) - n + 1))


def compute_chrf_pp(
    hypothesis: str,
    reference: str,
    *,
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
    lang: str = "en",
) -> float:
    """Compute sentence-level chrF++ (0–100 scale) combining char and word n-grams."""
    hyp = normalize_text(hypothesis, lang=lang, keep_newlines=False)
    ref = normalize_text(reference, lang=lang, keep_newlines=False)
    if not hyp and not ref:
        return 100.0
    if not hyp or not ref:
        return 0.0

    # Character n-grams without whitespace (standard chrF definition).
    hyp_c = [ch for ch in hyp if not ch.isspace()]
    ref_c = [ch for ch in ref if not ch.isspace()]
    hyp_w = hyp.split()
    ref_w = ref.split()

    precisions: list[float] = []
    recalls: list[float] = []

    for n in range(1, char_order + 1):
        hc = _ngram_counts(hyp_c, n)
        rc = _ngram_counts(ref_c, n)
        if not rc and not hc:
            continue
        overlap = sum((hc & rc).values())
        precisions.append(overlap / max(sum(hc.values()), 1))
        recalls.append(overlap / max(sum(rc.values()), 1))

    for n in range(1, word_order + 1):
        hw = _ngram_counts(hyp_w, n)
        rw = _ngram_counts(ref_w, n)
        if not rw and not hw:
            continue
        overlap = sum((hw & rw).values())
        precisions.append(overlap / max(sum(hw.values()), 1))
        recalls.append(overlap / max(sum(rw.values()), 1))

    if not precisions or not recalls:
        return 0.0
    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    if avg_p + avg_r <= 0.0:
        return 0.0
    b2 = beta * beta
    f_beta = (1.0 + b2) * (avg_p * avg_r) / (b2 * avg_p + avg_r)
    return 100.0 * f_beta


def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        ai = a[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            if ai == b[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    return dp[n]


def compute_rouge_l(hypothesis: str, reference: str, *, lang: str = "en") -> float:
    """Compute sentence-level ROUGE-L F1 (0–100 scale) over normalized tokens."""
    hyp_toks = normalize_text(hypothesis, lang=lang, keep_newlines=False).split()
    ref_toks = normalize_text(reference, lang=lang, keep_newlines=False).split()
    if not hyp_toks and not ref_toks:
        return 100.0
    if not hyp_toks or not ref_toks:
        return 0.0
    lcs = _lcs_len(hyp_toks, ref_toks)
    if lcs == 0:
        return 0.0
    p = lcs / len(hyp_toks)
    r = lcs / len(ref_toks)
    return 100.0 * (2.0 * p * r / (p + r))


def evaluate_summarization(
    model: Any,
    tokenizer: Any,
    examples: Sequence[TaskExample],
    *,
    max_new_tokens: int = 64,
    max_seq_len: int = 384,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate summarization using BOTH chrF++ (char-level) and ROUGE-L F1."""
    model.eval()
    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    chrf_vec: list[float] = []
    rl_vec: list[float] = []
    predictions: list[dict[str, Any]] = []

    preds = _greedy_generate_batch(
        model,
        tokenizer,
        [ex.input_text for ex in examples],
        max_new_tokens=max_new_tokens,
        max_seq_len=max_seq_len,
        device=target_device,
    )
    for ex, pred in zip(examples, preds):
        ref = ex.answers[0] if ex.answers else ex.target_text.strip()
        chrf = compute_chrf_pp(pred, ref, lang=ex.lang)
        rl = compute_rouge_l(pred, ref, lang=ex.lang)
        chrf_vec.append(chrf)
        rl_vec.append(rl)
        predictions.append(
            {
                "example_id": ex.example_id,
                "lang": ex.lang,
                "input_text": ex.input_text,
                "gold": ref,
                "pred": pred,
                "score": chrf,
                "rouge_l": rl,
            }
        )

    mean_chrf = (sum(chrf_vec) / len(chrf_vec)) if chrf_vec else 0.0
    mean_rl = (sum(rl_vec) / len(rl_vec)) if rl_vec else 0.0
    return {
        "task": "summarization",
        "num_examples": len(examples),
        "chrf_pp": mean_chrf,
        "rouge_l": mean_rl,
        "primary_metric": "chrf_pp",
        "primary_score": mean_chrf,
        "per_example_scores": chrf_vec,
        "predictions": predictions,
    }
