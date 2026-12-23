"""Offline unit tests for train.lora_lm."""

from __future__ import annotations

from pathlib import Path

from data.corpora import build_tiny_corpora
from tokenizer.embed_init import build_tiny_gpt2_model
from tokenizer.train_bpe import build_tiny_base_tokenizer
from train.lora_lm import build_mixed_stream, train_lora_language_adapter


def test_build_mixed_stream_english_share() -> None:
    stream = build_mixed_stream(["HI"] * 5, ["EN"] * 5, total_examples=20, english_share=0.25, seed=42)
    assert len(stream) == 20
    assert stream.count("EN") == 5
    assert stream.count("HI") == 15


def test_train_lora_language_adapter_resumes_and_reports_bpc(tmp_path: Path) -> None:
    tok = build_tiny_base_tokenizer()
    corpora = build_tiny_corpora(train_paras=12, dev_paras=4, test_paras=4)
    save_dir = tmp_path / "lang_adapter"

    m1 = build_tiny_gpt2_model(vocab_size=290, seed=42)
    _, r1 = train_lora_language_adapter(
        m1,
        tok,
        corpora["train"]["ta"],
        corpora["train"]["en"],
        target_modules=["c_attn", "c_proj"],
        num_steps=2,
        batch_size=2,
        max_seq_len=64,
        lora_r=4,
        lora_alpha=8,
        english_share=0.10,
        save_dir=save_dir,
        dev_indic_texts=corpora["dev"]["ta"],
        dev_english_texts=corpora["dev"]["en"],
    )
    assert r1["end_step"] == 2
    assert r1["dev_indic_bpc"] > 0.0
    assert r1["dev_english_bpc"] > 0.0
    assert (save_dir / "adapter_config.json").exists()

    m2 = build_tiny_gpt2_model(vocab_size=290, seed=42)
    _, r2 = train_lora_language_adapter(
        m2,
        tok,
        corpora["train"]["ta"],
        corpora["train"]["en"],
        target_modules=["c_attn", "c_proj"],
        num_steps=4,
        batch_size=2,
        max_seq_len=64,
        lora_r=4,
        lora_alpha=8,
        english_share=0.10,
        save_dir=save_dir,
    )
    assert r2["start_step"] == 2
    assert r2["end_step"] == 4
    assert len(r2["losses"]) == 4
