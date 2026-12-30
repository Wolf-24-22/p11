"""Supervised LoRA task adapters (NLI, extractive QA, summarization).

Trains LoRA task adapters with loss computed strictly on target completion
tokens (prompt tokens masked with ``-100``). Supports English task adapters
(for cross-lingual merging with Indic language adapters) and Indic-only task
adapters (baseline / factorial control), logging ``translation_source`` metadata
whenever translated task data (e.g. IndicXNLI/IndicTrans) are used.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model

from data.tasks import TaskExample
from eval.repro import set_global_seed


def _encode(tokenizer: Any, text: str) -> list[int]:
    try:
        enc = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        enc = tokenizer.encode(text)
    return list(enc.ids) if hasattr(enc, "ids") else list(enc)


def build_masked_lm_example(
    tokenizer: Any,
    example: TaskExample,
    max_seq_len: int = 256,
) -> tuple[list[int], list[int]]:
    """Tokenize ``(prompt, target)`` and mask prompt positions with ``-100``."""
    prompt_ids = _encode(tokenizer, example.input_text)
    target_ids = _encode(tokenizer, example.target_text)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        target_ids = target_ids + [int(eos_id)]
    # Keep at least 1 target token even if prompt is long.
    max_prompt = max(1, max_seq_len - min(len(target_ids), max_seq_len // 2))
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    remaining = max(1, max_seq_len - len(prompt_ids))
    target_ids = target_ids[:remaining]

    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return input_ids, labels


def train_task_adapter(
    base_model: Any,
    tokenizer: Any,
    examples: Sequence[TaskExample],
    *,
    target_modules: Sequence[str],
    num_steps: int,
    batch_size: int = 4,
    max_seq_len: int = 256,
    lr: float = 2e-4,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    seed: int = 42,
    save_dir: str | Path | None = None,
    save_every: int = 1,
    device: str | torch.device | None = None,
) -> tuple[PeftModel, dict[str, Any]]:
    """Train a resumable supervised LoRA task adapter with masked prompt loss."""
    if not examples:
        raise ValueError("Cannot train task adapter on empty example list.")
    set_global_seed(seed)
    target_device = torch.device(device) if device is not None else next(base_model.parameters()).device

    out_path = Path(save_dir) if save_dir is not None else None
    start_step = 0
    losses: list[float] = []
    state_file = (out_path / "task_adapter_state.json") if out_path is not None else None

    if out_path is not None and (out_path / "adapter_config.json").exists() and state_file is not None and state_file.exists():
        peft_model = PeftModel.from_pretrained(base_model, str(out_path), is_trainable=True)
        with state_file.open("r", encoding="utf-8") as f:
            st = json.load(f)
        start_step = int(st["step"])
        losses = list(st["losses"])
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
            bias="none",
        )
        peft_model = get_peft_model(base_model, lora_cfg)

    peft_model.to(target_device)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, eps=1e-6)
    if out_path is not None and start_step > 0 and (out_path / "optimizer_state.pt").exists():
        optimizer.load_state_dict(torch.load(out_path / "optimizer_state.pt", map_location=target_device))

    encoded = [build_masked_lm_example(tokenizer, ex, max_seq_len=max_seq_len) for ex in examples]
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = 0

    translation_sources = sorted(
        {
            str(ex.meta.get("translation_source", "none"))
            for ex in examples
            if ex.meta.get("translated", False)
        }
    )

    use_amp = target_device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = random.Random(seed)
    peft_model.train()
    for step in range(start_step, num_steps):
        batch = [encoded[(step * batch_size + b) % len(encoded)] if len(encoded) <= batch_size else rng.choice(encoded) for b in range(batch_size)]
        max_len = max(len(x[0]) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=target_device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=target_device)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long, device=target_device)
        for i, (ids, lbl) in enumerate(batch):
            t = torch.tensor(ids, dtype=torch.long, device=target_device)
            l_t = torch.tensor(lbl, dtype=torch.long, device=target_device)
            input_ids[i, : len(ids)] = t
            attn_mask[i, : len(ids)] = 1
            labels[i, : len(ids)] = l_t

        optimizer.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            try:
                logits = peft_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits.float()
            except TypeError:
                logits = peft_model(input_ids=input_ids, attention_mask=attn_mask).logits.float()
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.item()))

        if out_path is not None and ((step + 1) % save_every == 0 or (step + 1) == num_steps):
            out_path.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(str(out_path))
            with (out_path / "task_adapter_state.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "step": step + 1,
                        "losses": losses,
                        "tasks": sorted({ex.task for ex in examples}),
                        "langs": sorted({ex.lang for ex in examples}),
                        "translation_sources": translation_sources,
                    },
                    f,
                    indent=2,
                )
            torch.save(optimizer.state_dict(), out_path / "optimizer_state.pt")

    return peft_model, {
        "start_step": start_step,
        "end_step": num_steps,
        "losses": losses,
        "final_loss": losses[-1] if losses else None,
        "translation_sources": translation_sources,
        "num_examples": len(examples),
    }
