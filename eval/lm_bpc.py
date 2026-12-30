"""Language-modeling quality measured in Bits Per Character (BPC) and Bits Per Byte (BPB).

Why BPC/BPB instead of token perplexity (viva explanation):
    Token perplexity is ``exp((1/T) * sum_t -log P(x_t | x_<t))``, where ``T`` is
    the number of subword tokens produced by the tokenizer. When you extend a
    tokenizer for Hindi/Telugu/Tamil, the same sentence shrinks from e.g. ``T=120``
    short tokens to ``T=30`` longer tokens. Each longer token carries more
    uncertainty, so per-token perplexity typically *increases* even when the
    actual model assigns *higher* total probability to the text!

    By dividing total sequence negative log-likelihood (converted from nats to
    bits via ``/ ln(2)``) by the tokenizer-INDEPENDENT character count (or UTF-8
    byte count), BPC and BPB remain strictly comparable across original and
    extended tokenizers:

        BPC = (sum_t -log2 P(x_t | x_<t)) / N_chars
        BPB = (sum_t -log2 P(x_t | x_<t)) / N_utf8_bytes

    Lower BPC/BPB always means strictly better compression and probability
    assignment on the exact same held-out text.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    enc = tokenizer.encode(text)
    if hasattr(enc, "ids"):
        return list(enc.ids)
    return list(enc)


@torch.no_grad()
def evaluate_bpc(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_seq_len: int = 256,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Evaluate Bits Per Character (BPC) and Bits Per Byte (BPB) on ``texts``.

    Never computes or reports token perplexity.
    """
    model.eval()
    target_device = (
        torch.device(device)
        if device is not None
        else next(model.parameters()).device
    )
    total_nll_bits = 0.0
    total_chars = 0
    total_bytes = 0
    total_predicted_tokens = 0
    ln2 = math.log(2.0)

    for text in texts:
        if not text:
            continue
        ids = _encode_ids(tokenizer, text)
        # Need at least 2 tokens for next-token prediction.
        if len(ids) < 2:
            continue
        is_truncated = len(ids) > max_seq_len
        if is_truncated:
            ids = ids[:max_seq_len]
        # Compute exact denominator corresponding to the predicted tokens ids[1:]
        # by measuring the full decoded span minus the unpredicted first token
        # (avoids U+FFFD UTF-8 byte inflation on orphan continuation bytes when
        # a multi-byte Indic character begins at ids[0]).
        if hasattr(tokenizer, "decode"):
            full_dec = tokenizer.decode(ids) if is_truncated else text
            first_bytes = len(tokenizer.decode(ids[:1]).encode("utf-8"))
            full_bytes = len(full_dec.encode("utf-8"))
            first_chars = len(tokenizer.decode(ids[:1]))
            full_chars = len(full_dec)
            # If ids[0] splits a multi-byte char, fall back to direct byte ratio
            # from raw text length minus 1 token's exact byte share if available.
            if ids[:1] and hasattr(tokenizer, "decode"):
                raw_prefix_ok = not tokenizer.decode(ids[:1]).startswith("\ufffd")
            else:
                raw_prefix_ok = True
            if raw_prefix_ok and full_bytes > first_bytes:
                span_bytes = full_bytes - first_bytes
                span_chars = max(full_chars - first_chars, 1)
            else:
                # For raw byte-level tokenizers, ids[0] represents exactly 1 byte
                # (1/N_bytes of total text) when decoding fails with U+FFFD.
                if is_truncated:
                    span_bytes = max(len(ids) - 1, 1)
                    span_chars = max(full_chars - 1, 1)
                else:
                    raw_b = len(text.encode("utf-8"))
                    span_bytes = max(raw_b - 1, 1)
                    span_chars = max(round(len(text) * (span_bytes / max(raw_b, 1))), 1)
        else:
            span_chars = len(text)
            span_bytes = len(text.encode("utf-8"))

        input_ids = torch.tensor([ids], dtype=torch.long, device=target_device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(target_device.type == "cuda")):
            try:
                outputs = model(input_ids=input_ids, use_cache=False)
            except TypeError:
                outputs = model(input_ids=input_ids)
        logits = outputs.logits[:, :-1, :].float()
        targets = input_ids[:, 1:]
        # Sum NLL in nats over all predicted token positions, then convert to bits.
        nll_nats = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="sum",
        ).item()
        del outputs, logits
        total_nll_bits += nll_nats / ln2
        total_chars += span_chars
        total_bytes += span_bytes
        total_predicted_tokens += targets.numel()

    safe_chars = max(total_chars, 1)
    safe_bytes = max(total_bytes, 1)
    return {
        "bpc": total_nll_bits / safe_chars,
        "bpb": total_nll_bits / safe_bytes,
        "total_nll_bits": total_nll_bits,
        "total_chars": float(total_chars),
        "total_bytes": float(total_bytes),
        "total_predicted_tokens": float(total_predicted_tokens),
        "num_texts": float(len(texts)),
    }
