"""Embedding initialization for extended-vocabulary LLMs.

Viva explanation of ``subword_mean`` vs ``random`` control:
    When we extend the vocabulary with ``K`` new Indic subword tokens
    (IDs ``added_token_ids``), those new rows in the input embedding table
    ``E_in`` (and output LM head ``E_out`` if untied) do not exist in the
    pretrained model.

    - **``subword_mean``** (informed initialization): for each new token
      ``t_new``, we decode ``[t_new]`` back to its UTF-8 text string ``s``,
      re-tokenize ``s`` using the *original* base tokenizer into constituent
      old subword IDs ``[u_1, ..., u_m]``, and initialize:

          E_in[t_new] = (1 / m) * sum_{j=1..m} E_in[u_j]

      This places every new Indic token near the semantic neighborhood of its
      existing byte/subword components in embedding space, dramatically
      stabilizing early warmup gradients compared to random vectors.

    - **``random``** (control): draws new rows independently from
      ``N(mu_old, sigma_old^2)`` matching the mean and standard deviation of
      existing original embeddings (fixed seed). Isolates the contribution of
      semantic subword-mean initialization from simply having extra parameters.

    In BOTH modes, every original embedding row is strictly preserved
    bit-for-bit unchanged.
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

import torch
from transformers import GPT2Config, GPT2LMHeadModel


def build_tiny_gpt2_model(vocab_size: int = 290, seed: int = 42) -> GPT2LMHeadModel:
    """Create a deterministic offline random tiny GPT-2 causal LM for CPU tests."""
    torch.manual_seed(seed)
    cfg = GPT2Config(
        vocab_size=vocab_size,
        n_embd=32,
        n_layer=4,
        n_head=4,
        n_positions=256,
        bos_token_id=286,
        eos_token_id=286,
        pad_token_id=287,
        tie_word_embeddings=True,
    )
    return GPT2LMHeadModel(cfg)


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    try:
        enc = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        enc = tokenizer.encode(text)
    if hasattr(enc, "ids"):
        return list(enc.ids)
    return list(enc)


def _decode_single(tokenizer: Any, token_id: int) -> str:
    try:
        return tokenizer.decode([token_id], skip_special_tokens=False)
    except TypeError:
        return tokenizer.decode([token_id])


def initialize_extended_embeddings(
    model: Any,
    orig_tokenizer: Any,
    ext_tokenizer: Any,
    added_token_ids: Sequence[int],
    *,
    method: Literal["subword_mean", "random"] = "subword_mean",
    seed: int = 42,
) -> dict[str, Any]:
    """Resize model embeddings if needed and initialize ONLY ``added_token_ids``.

    Returns summary statistics including verification that all original rows
    were left bit-for-bit unchanged.
    """
    if method not in {"subword_mean", "random"}:
        raise ValueError(f"Unknown embedding init method: {method!r}")

    if not added_token_ids:
        return {"method": method, "num_initialized": 0, "old_rows_unchanged": True}

    in_emb_before = model.get_input_embeddings().weight.detach().clone()
    orig_rows = in_emb_before.size(0)
    min_new_id = min(added_token_ids)
    max_new_id = max(added_token_ids)
    target_vocab_size = max(max_new_id + 1, orig_rows)

    if target_vocab_size > orig_rows:
        model.resize_token_embeddings(target_vocab_size)

    in_emb = model.get_input_embeddings().weight
    out_emb = model.get_output_embeddings().weight if model.get_output_embeddings() is not None else None
    tied = bool(getattr(model.config, "tie_word_embeddings", False)) or (out_emb is not None and out_emb.data_ptr() == in_emb.data_ptr())
    device = in_emb.device
    dtype = in_emb.dtype

    # Snapshot existing untouched rows for exact invariance check.
    old_limit = min(orig_rows, min_new_id)
    old_snapshot = in_emb[:old_limit].detach().clone()
    ref_fp32 = old_snapshot.float()
    ref_mean = ref_fp32.mean(dim=0)
    ref_std = ref_fp32.std(dim=0).clamp_min(1e-6)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    fallback_count = 0

    with torch.no_grad():
        if method == "subword_mean":
            for new_id in added_token_ids:
                piece_text = _decode_single(ext_tokenizer, int(new_id))
                old_ids = [i for i in _encode_ids(orig_tokenizer, piece_text) if 0 <= i < orig_rows]
                if not old_ids:
                    # Fallback strictly to mean of original table if decoding was empty.
                    vec = ref_mean
                    fallback_count += 1
                else:
                    vec = in_emb_before[old_ids].float().mean(dim=0)
                in_emb[new_id].copy_(vec.to(device=device, dtype=dtype))
                if not tied and out_emb is not None:
                    out_emb[new_id].copy_(vec.to(device=device, dtype=dtype))
        else:
            noise = torch.randn(
                (len(added_token_ids), in_emb.size(1)),
                generator=gen,
                dtype=torch.float32,
            )
            sampled = ref_mean.cpu().unsqueeze(0) + noise * ref_std.cpu().unsqueeze(0)
            for idx, new_id in enumerate(added_token_ids):
                vec = sampled[idx].to(device=device, dtype=dtype)
                in_emb[new_id].copy_(vec)
                if not tied and out_emb is not None:
                    out_emb[new_id].copy_(vec)

    if tied and hasattr(model, "tie_weights"):
        model.tie_weights()

    unchanged = bool(torch.equal(model.get_input_embeddings().weight[:old_limit], old_snapshot))
    if not unchanged:
        raise RuntimeError("Original embedding rows were unexpectedly modified during init!")

    return {
        "method": method,
        "num_initialized": len(added_token_ids),
        "fallback_count": fallback_count,
        "target_vocab_size": target_vocab_size,
        "tied_embeddings": tied,
        "old_rows_unchanged": unchanged,
    }
