"""Offline unit tests for train.warmup (frozen backbone + resumable step checkpoints)."""

from __future__ import annotations

from pathlib import Path

import torch

from data.corpora import build_tiny_corpora
from tokenizer.embed_init import build_tiny_gpt2_model, initialize_extended_embeddings
from tokenizer.extend import extend_bpe_tokenizer, to_hf_fast_tokenizer
from tokenizer.train_bpe import build_tiny_base_tokenizer, build_tiny_base_tokenizer_json, learn_continued_bpe_merges
from train.warmup import run_embedding_warmup


def test_warmup_freezes_old_rows_and_resumes(tmp_path: Path) -> None:
    base_json = build_tiny_base_tokenizer_json()
    base_fast = build_tiny_base_tokenizer()
    corpora = build_tiny_corpora(train_paras=16, dev_paras=4, test_paras=4)
    merges = learn_continued_bpe_merges(base_json, corpora["train"]["hi"], num_merges=12)
    ext_tok, _, added_ids = extend_bpe_tokenizer(base_json, merges)
    ext_fast = to_hf_fast_tokenizer(ext_tok, base_fast)

    model = build_tiny_gpt2_model(vocab_size=290, seed=42)
    initialize_extended_embeddings(model, base_fast, ext_fast, added_ids, method="subword_mean", seed=42)
    old_emb = model.get_input_embeddings().weight[:290].detach().clone()
    old_layer0 = model.transformer.h[0].ln_1.weight.detach().clone()

    ckpt = tmp_path / "warmup_ckpt"
    r1 = run_embedding_warmup(
        model,
        ext_fast,
        corpora["train"]["hi"],
        added_ids,
        num_steps=2,
        batch_size=2,
        max_seq_len=64,
        ckpt_dir=ckpt,
        save_every=1,
    )
    assert r1["end_step"] == 2
    assert r1["old_rows_unchanged"] is True
    assert torch.equal(model.get_input_embeddings().weight[:290], old_emb)
    assert torch.equal(model.transformer.h[0].ln_1.weight, old_layer0)

    # Fresh model resuming from step 2 -> step 4.
    model2 = build_tiny_gpt2_model(vocab_size=290, seed=42)
    initialize_extended_embeddings(model2, base_fast, ext_fast, added_ids, method="subword_mean", seed=42)
    r2 = run_embedding_warmup(
        model2,
        ext_fast,
        corpora["train"]["hi"],
        added_ids,
        num_steps=4,
        batch_size=2,
        max_seq_len=64,
        ckpt_dir=ckpt,
        save_every=1,
    )
    assert r2["start_step"] == 2
    assert r2["end_step"] == 4
    assert len(r2["losses"]) == 4
    assert r2["old_rows_unchanged"] is True
