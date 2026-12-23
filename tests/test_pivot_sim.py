"""Offline unit tests for merge.pivot_sim."""

from __future__ import annotations

import math

import torch

from data.parallel import build_tiny_parallel
from merge.pivot_sim import (
    build_shuffled_pivot_pairs,
    compute_pivot_similarity_by_layer,
    linear_cka,
    mean_cosine_sim,
)
from tokenizer.embed_init import build_tiny_gpt2_model
from tokenizer.train_bpe import build_tiny_base_tokenizer


def test_linear_cka_invariance_properties() -> None:
    torch.manual_seed(0)
    x = torch.randn(16, 12)
    # Orthogonal matrix via QR decomposition.
    q, _ = torch.linalg.qr(torch.randn(12, 12))
    assert math.isclose(linear_cka(x, x), 1.0, abs_tol=1e-6)
    assert math.isclose(linear_cka(x, 7.5 * (x @ q)), 1.0, abs_tol=1e-5)
    assert math.isclose(mean_cosine_sim(x, 3.0 * x), 1.0, abs_tol=1e-6)


def test_shuffled_pivot_breaks_alignment_and_curve_shapes() -> None:
    pivot = build_tiny_parallel(dev_tune_size=6, dev_pivot_size=8, devtest_size=6)["dev_pivot"]
    en_t, ind_t, used_lang = build_shuffled_pivot_pairs(pivot, "hi", seed=42)
    assert used_lang != "hi"
    assert len(en_t) == len(ind_t) == len(pivot)
    assert all(ind_t[i] != pivot[i].get(used_lang) for i in range(len(pivot)))

    tok = build_tiny_base_tokenizer()
    model = build_tiny_gpt2_model(vocab_size=290, seed=42)
    real_res = compute_pivot_similarity_by_layer(model, tok, pivot, "hi", metric="linear_cka", shuffled=False)
    shuf_res = compute_pivot_similarity_by_layer(model, tok, pivot, "hi", metric="linear_cka", shuffled=True)
    assert real_res["num_layers"] == 4
    assert shuf_res["num_layers"] == 4
    assert all(0.0 <= s <= 1.0 for s in real_res["scores"])
