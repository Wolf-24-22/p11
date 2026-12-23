"""Offline unit tests for tokenizer.embed_init."""

from __future__ import annotations

import torch

from data.corpora import build_tiny_corpora
from tokenizer.embed_init import build_tiny_gpt2_model, initialize_extended_embeddings
from tokenizer.extend import extend_bpe_tokenizer, to_hf_fast_tokenizer
from tokenizer.train_bpe import build_tiny_base_tokenizer, build_tiny_base_tokenizer_json, learn_continued_bpe_merges


def test_subword_mean_and_random_init_preserve_old_rows() -> None:
    base_json = build_tiny_base_tokenizer_json()
    base_fast = build_tiny_base_tokenizer()
    corpora = build_tiny_corpora(train_paras=16, dev_paras=4, test_paras=4)
    merges = learn_continued_bpe_merges(base_json, corpora["train"]["hi"], num_merges=12)
    ext_tok, _, added_ids = extend_bpe_tokenizer(base_json, merges)
    ext_fast = to_hf_fast_tokenizer(ext_tok, base_fast)

    m_mean = build_tiny_gpt2_model(vocab_size=290, seed=42)
    orig_w = m_mean.get_input_embeddings().weight.detach().clone()
    r_mean = initialize_extended_embeddings(
        m_mean, base_fast, ext_fast, added_ids, method="subword_mean", seed=42
    )
    assert r_mean["old_rows_unchanged"] is True
    assert r_mean["num_initialized"] == 12
    assert torch.equal(m_mean.get_input_embeddings().weight[:290], orig_w)

    # Check exact subword-mean math for the first added token.
    first_id = added_ids[0]
    piece = ext_fast.decode([first_id], skip_special_tokens=False)
    old_ids = base_fast.encode(piece, add_special_tokens=False)
    expected = orig_w[old_ids].float().mean(dim=0)
    assert torch.allclose(m_mean.get_input_embeddings().weight[first_id], expected, atol=1e-5)

    # Random control must produce different new rows while preserving old rows.
    m_rand = build_tiny_gpt2_model(vocab_size=290, seed=42)
    r_rand = initialize_extended_embeddings(
        m_rand, base_fast, ext_fast, added_ids, method="random", seed=99
    )
    assert r_rand["old_rows_unchanged"] is True
    assert torch.equal(m_rand.get_input_embeddings().weight[:290], orig_w)
    assert not torch.allclose(
        m_mean.get_input_embeddings().weight[first_id],
        m_rand.get_input_embeddings().weight[first_id],
    )
