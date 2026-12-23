"""Offline unit tests for train.task_adapters."""

from __future__ import annotations

from pathlib import Path

from data.tasks import build_tiny_tasks
from tokenizer.embed_init import build_tiny_gpt2_model
from tokenizer.train_bpe import build_tiny_base_tokenizer
from train.task_adapters import build_masked_lm_example, train_task_adapter


def test_masked_lm_example_masks_prompt() -> None:
    tok = build_tiny_base_tokenizer()
    ex = build_tiny_tasks(train_per_lang=4, dev_per_lang=2, test_per_lang=2)["nli"]["train"]["en"][0]
    ids, labels = build_masked_lm_example(tok, ex, max_seq_len=96)
    assert len(ids) == len(labels)
    assert labels[0] == -100
    assert any(l != -100 for l in labels)


def test_train_task_adapter_resumes(tmp_path: Path) -> None:
    tok = build_tiny_base_tokenizer()
    examples = build_tiny_tasks(train_per_lang=8, dev_per_lang=2, test_per_lang=2)["nli"]["train"]["en"]
    save_dir = tmp_path / "en_nli_adapter"

    m1 = build_tiny_gpt2_model(vocab_size=290, seed=42)
    _, r1 = train_task_adapter(
        m1, tok, examples, target_modules=["c_attn", "c_proj"], num_steps=2, batch_size=2, max_seq_len=96, save_dir=save_dir
    )
    assert r1["end_step"] == 2
    assert (save_dir / "adapter_config.json").exists()

    m2 = build_tiny_gpt2_model(vocab_size=290, seed=42)
    _, r2 = train_task_adapter(
        m2, tok, examples, target_modules=["c_attn", "c_proj"], num_steps=4, batch_size=2, max_seq_len=96, save_dir=save_dir
    )
    assert r2["start_step"] == 2
    assert r2["end_step"] == 4
    assert len(r2["losses"]) == 4
