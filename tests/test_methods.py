"""Offline unit tests for merge.methods."""

from __future__ import annotations

import torch
from peft import LoraConfig, TaskType, get_peft_model

from merge.methods import (
    apply_merged_deltas,
    extract_lora_deltas,
    factor_deltas_to_lora,
    merge_averaging,
    merge_stacking,
    merge_task_arithmetic,
    merge_ties_dare,
)
from tokenizer.embed_init import build_tiny_gpt2_model


def _make_nonzero_adapter(seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    base = build_tiny_gpt2_model(vocab_size=290, seed=42)
    peft_m = get_peft_model(
        base,
        LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["c_attn", "c_proj"]),
    )
    with torch.no_grad():
        for name, p in peft_m.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.05)
    return extract_lora_deltas(peft_m)


def test_merge_methods_preserve_shapes_and_reproduce() -> None:
    d_lang = _make_nonzero_adapter(1)
    d_task = _make_nonzero_adapter(2)
    assert len(d_lang) > 0

    m_stack = merge_stacking(d_lang, d_task, lang_modules=["c_proj"], task_modules=["c_attn"])
    m_avg = merge_averaging(d_lang, d_task)
    m_ta = merge_task_arithmetic(d_lang, d_task, lambda_lang=0.7, lambda_task=0.9)
    m_td1 = merge_ties_dare(d_lang, d_task, density=0.5, dare_drop_rate=0.1, seed=42)
    m_td2 = merge_ties_dare(d_lang, d_task, density=0.5, dare_drop_rate=0.1, seed=42)

    for k in d_lang:
        assert m_stack[k].shape == d_lang[k].shape
        assert m_avg[k].shape == d_lang[k].shape
        assert m_ta[k].shape == d_lang[k].shape
        assert m_td1[k].shape == d_lang[k].shape
        assert torch.equal(m_td1[k], m_td2[k])
        if k.endswith("c_proj"):
            assert torch.equal(m_stack[k], d_lang[k])
        elif k.endswith("c_attn"):
            assert torch.equal(m_stack[k], d_task[k])


def test_apply_merged_deltas_restores_exact_weights_and_svd_factors() -> None:
    d_lang = _make_nonzero_adapter(1)
    d_task = _make_nonzero_adapter(2)
    m_avg = merge_averaging(d_lang, d_task)
    base = build_tiny_gpt2_model(vocab_size=290, seed=42)
    first_key = next(iter(m_avg.keys()))
    mod_map = dict(base.named_modules())
    orig_w = mod_map[first_key].weight.detach().clone()

    with apply_merged_deltas(base, m_avg):
        assert not torch.equal(mod_map[first_key].weight, orig_w)
    assert torch.equal(mod_map[first_key].weight, orig_w)

    factors = factor_deltas_to_lora(m_avg, rank=4)
    a, b = factors[first_key]
    assert (b @ a).shape == m_avg[first_key].shape
