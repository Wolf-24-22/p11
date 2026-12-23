"""Offline unit tests for eval.lm_bpc."""

from __future__ import annotations

import math

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from eval.lm_bpc import evaluate_bpc


class _ByteTokenizer:
    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8", errors="replace")


def test_evaluate_bpc_matches_uniform_analytic_value() -> None:
    vocab = 256
    cfg = GPT2Config(vocab_size=vocab, n_embd=16, n_layer=1, n_head=2, n_positions=64)
    model = GPT2LMHeadModel(cfg)
    # Force exact zero logits -> uniform distribution P = 1/256 -> 8 bits/byte.
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    tok = _ByteTokenizer()
    texts = ["hello world test string", "नमस्ते दुनिया परीक्षण"]
    res = evaluate_bpc(model, tok, texts, max_seq_len=64, device="cpu")
    assert math.isclose(res["bpb"], 8.0, rel_tol=1e-3)
    # For multi-byte Indic UTF-8 text, BPC > BPB because bytes > chars.
    assert res["bpc"] > res["bpb"]
    assert "perplexity" not in res
