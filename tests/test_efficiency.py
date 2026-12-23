"""Offline unit tests for eval.efficiency."""

from __future__ import annotations

from data.parallel import build_tiny_parallel
from eval.efficiency import measure_efficiency
from tokenizer.embed_init import build_tiny_gpt2_model
from tokenizer.train_bpe import build_tiny_base_tokenizer


def test_measure_efficiency_cpu() -> None:
    tok = build_tiny_base_tokenizer()
    model = build_tiny_gpt2_model(vocab_size=290, seed=42)
    texts = [ex.hi for ex in build_tiny_parallel(4, 4, 4)["dev_pivot"]]
    res = measure_efficiency(model, tok, texts, lang="hi", max_position_embeddings=256, max_new_tokens=4, device="cpu")
    assert res["effective_context_chars"] > 0
    assert res["tokens_per_sentence"] > 0
    assert res["latency_ms_per_example"] >= 0
    assert res["peak_memory_mb"] > 0
