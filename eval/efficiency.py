"""Fixed-device inference efficiency and effective context-window accounting."""

from __future__ import annotations

import os
import platform
import time
from typing import Any, Sequence

import psutil
import torch

from tokenizer.metrics import compute_fertility


def measure_efficiency(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    lang: str = "en",
    max_position_embeddings: int = 32768,
    max_new_tokens: int = 16,
    warmup_runs: int = 1,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Measure tokens/sentence, latency, peak memory, and effective context in chars."""
    model.eval()
    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    fert_stats = compute_fertility(tokenizer, texts, lang=lang)
    chars_per_tok = float(fert_stats["chars_per_token"])
    effective_context_chars = float(max_position_embeddings) * chars_per_tok

    sample_list = [t for t in texts if t][: max(1, min(len(texts), 12))]
    is_cuda = target_device.type == "cuda" and torch.cuda.is_available()

    def _encode(text: str) -> torch.Tensor:
        try:
            enc = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            enc = tokenizer.encode(text)
        ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
        ids = ids[: min(max_position_embeddings, 256)] if ids else [0]
        return torch.tensor([ids], dtype=torch.long, device=target_device)

    with torch.no_grad():
        for i in range(min(warmup_runs, len(sample_list))):
            inp = _encode(sample_list[i])
            _ = model(input_ids=inp)
        if is_cuda:
            torch.cuda.synchronize(target_device)
            torch.cuda.reset_peak_memory_stats(target_device)

        t0 = time.perf_counter()
        total_out_tokens = 0
        for text in sample_list:
            inp = _encode(text)
            for _ in range(max_new_tokens):
                out = model(input_ids=inp)
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
                inp = torch.cat([inp, nxt], dim=1)
                total_out_tokens += 1
                if inp.size(1) >= max_position_embeddings:
                    break
        if is_cuda:
            torch.cuda.synchronize(target_device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if is_cuda:
        peak_mem_mb = float(torch.cuda.max_memory_allocated(target_device)) / (1024.0 * 1024.0)
        device_name = torch.cuda.get_device_name(target_device)
    else:
        peak_mem_mb = float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
        device_name = f"CPU ({platform.processor() or platform.machine()})"

    n_ex = max(len(sample_list), 1)
    return {
        "lang": lang,
        "device": str(target_device),
        "device_name": device_name,
        "tokens_per_sentence": float(fert_stats["tokens_per_sentence"]),
        "fertility": float(fert_stats["fertility"]),
        "bytes_per_token": float(fert_stats["bytes_per_token"]),
        "chars_per_token": chars_per_tok,
        "max_position_embeddings": int(max_position_embeddings),
        "effective_context_chars": effective_context_chars,
        "latency_ms_per_example": elapsed_ms / n_ex,
        "ms_per_generated_token": elapsed_ms / max(total_out_tokens, 1),
        "peak_memory_mb": peak_mem_mb,
        "num_benchmarked_examples": len(sample_list),
    }
