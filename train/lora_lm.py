"""Short LoRA continued-pretraining language adapter with configurable English share.

Trains a compact PEFT LoRA language adapter on a deterministic mixture of Indic
(``1 - english_share``) and English (``english_share``, default 10%, ablated
over ``[0.0, 0.10, 0.25]``) text under a fixed small step/token budget suitable
for free Colab/Kaggle T4 GPUs. Supports per-step resumable checkpoints and
post-training BPC evaluation on held-out Indic and English DEV text.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model

from eval.lm_bpc import evaluate_bpc
from eval.repro import set_global_seed


def _encode_ids(tokenizer: Any, text: str, max_seq_len: int) -> list[int]:
    try:
        enc = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        enc = tokenizer.encode(text)
    ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
    return ids[:max_seq_len]


def build_mixed_stream(
    indic_texts: Sequence[str],
    english_texts: Sequence[str],
    *,
    total_examples: int,
    english_share: float = 0.10,
    seed: int = 42,
) -> list[str]:
    """Build a deterministic mixed Indic + English continued-pretraining stream."""
    if not 0.0 <= english_share <= 1.0:
        raise ValueError(f"english_share must be in [0, 1], got {english_share}")
    rng = random.Random(seed)
    n_en = int(round(total_examples * english_share)) if english_texts else 0
    n_ind = total_examples - n_en
    stream: list[str] = []
    if indic_texts:
        stream.extend(rng.choice(indic_texts) for _ in range(n_ind))
    if english_texts and n_en > 0:
        stream.extend(rng.choice(english_texts) for _ in range(n_en))
    rng.shuffle(stream)
    return stream


def train_lora_language_adapter(
    base_model: Any,
    tokenizer: Any,
    indic_texts: Sequence[str],
    english_texts: Sequence[str],
    *,
    target_modules: Sequence[str],
    num_steps: int,
    batch_size: int = 4,
    max_seq_len: int = 128,
    lr: float = 2e-4,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    english_share: float = 0.10,
    seed: int = 42,
    save_dir: str | Path | None = None,
    save_every: int = 1,
    dev_indic_texts: Sequence[str] | None = None,
    dev_english_texts: Sequence[str] | None = None,
    device: str | torch.device | None = None,
) -> tuple[PeftModel, dict[str, Any]]:
    """Train a resumable LoRA language adapter and optionally evaluate DEV BPC."""
    set_global_seed(seed)
    target_device = torch.device(device) if device is not None else next(base_model.parameters()).device

    out_path = Path(save_dir) if save_dir is not None else None
    start_step = 0
    losses: list[float] = []
    state_file = (out_path / "lora_lm_state.json") if out_path is not None else None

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

    stream = build_mixed_stream(
        indic_texts,
        english_texts,
        total_examples=max(num_steps * batch_size, batch_size),
        english_share=english_share,
        seed=seed,
    )
    tokenized = [_encode_ids(tokenizer, t, max_seq_len) for t in stream if t]
    tokenized = [ids for ids in tokenized if len(ids) >= 2]
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = 0

    use_amp = target_device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    peft_model.train()
    tokens_seen = 0
    for step in range(start_step, num_steps):
        batch = [tokenized[(step * batch_size + b) % len(tokenized)] for b in range(batch_size)]
        max_len = max(len(x) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=target_device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=target_device)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long, device=target_device)
        for i, ids in enumerate(batch):
            t = torch.tensor(ids, dtype=torch.long, device=target_device)
            input_ids[i, : len(ids)] = t
            attn_mask[i, : len(ids)] = 1
            labels[i, : len(ids)] = t
            tokens_seen += len(ids)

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
            with (out_path / "lora_lm_state.json").open("w", encoding="utf-8") as f:
                json.dump({"step": step + 1, "losses": losses, "english_share": english_share}, f, indent=2)
            torch.save(optimizer.state_dict(), out_path / "optimizer_state.pt")

    report: dict[str, Any] = {
        "start_step": start_step,
        "end_step": num_steps,
        "tokens_seen_this_run": tokens_seen,
        "english_share": english_share,
        "losses": losses,
        "final_loss": losses[-1] if losses else None,
    }
    if dev_indic_texts:
        report["dev_indic_bpc"] = evaluate_bpc(
            peft_model, tokenizer, dev_indic_texts, max_seq_len=max_seq_len, device=target_device
        )["bpc"]
    if dev_english_texts:
        report["dev_english_bpc"] = evaluate_bpc(
            peft_model, tokenizer, dev_english_texts, max_seq_len=max_seq_len, device=target_device
        )["bpc"]
    return peft_model, report
