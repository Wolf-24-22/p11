"""Offline unit tests for merge.pivot_guided (D2)."""

from __future__ import annotations

import torch

from merge.pivot_guided import (
    compute_layer_merge_weights,
    merge_pivot_guided,
    tune_pivot_hyperparams,
    uniform_pivot_ablation,
)


def test_pivot_weights_and_gamma_zero_matches_uniform() -> None:
    sims = [0.2, 0.4, 0.6, 0.8]
    w = compute_layer_merge_weights(sims, gamma=1.0, w_min=0.15, w_max=0.85)
    assert len(w) == 4
    assert w[0] < w[1] < w[2] < w[3]
    assert all(0.15 <= x <= 0.85 for x in w)

    d_lang = {f"transformer.h.{i}.attn.c_attn": torch.full((4, 4), float(i + 1)) for i in range(4)}
    d_task = {f"transformer.h.{i}.attn.c_attn": torch.full((4, 4), float(10 + i)) for i in range(4)}

    m_zero, w_zero = merge_pivot_guided(d_lang, d_task, sims, gamma=0.0, tau=1.2)
    m_unif, w_unif = uniform_pivot_ablation(d_lang, d_task, sims, tau=1.2)
    assert w_zero == [0.5, 0.5, 0.5, 0.5] == w_unif
    for k in d_lang:
        assert torch.allclose(m_zero[k], m_unif[k])

    m_guided, w_guided = merge_pivot_guided(d_lang, d_task, sims, gamma=1.5, tau=1.2)
    assert not torch.allclose(m_guided["transformer.h.0.attn.c_attn"], m_unif["transformer.h.0.attn.c_attn"])
    assert len(w_guided) == 4


def test_tune_pivot_hyperparams_selects_best() -> None:
    d_lang = {"transformer.h.0.attn.c_attn": torch.zeros(2, 2), "transformer.h.1.attn.c_attn": torch.zeros(2, 2)}
    d_task = {"transformer.h.0.attn.c_attn": torch.ones(2, 2), "transformer.h.1.attn.c_attn": torch.ones(2, 2)}
    tuned = tune_pivot_hyperparams(
        d_lang,
        d_task,
        [0.2, 0.8],
        score_fn=lambda d: float(d["transformer.h.1.attn.c_attn"].mean().item()),
        gamma_grid=(-1.0, 1.0),
        tau_grid=(1.0, 1.4),
    )
    assert tuned["best"]["gamma"] == 1.0
    assert tuned["best"]["tau"] == 1.4
    assert len(tuned["trace"]) == 4
