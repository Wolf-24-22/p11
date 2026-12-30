"""Embeddings-only resumable warmup for extended-vocabulary Indic LLMs.

Freezes the entire Transformer backbone and trains ONLY the newly added
embedding rows (via a backward gradient hook that zeroes gradients on all
original token IDs). Checkpoints save a compact ``new_embeddings.safetensors``
delta (~14 MB for 8k x 896 fp16) plus ``state.json`` after every checkpoint
interval so free-T4 sessions can resume seamlessly after disconnects.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from eval.repro import set_global_seed


def _encode_ids(tokenizer: Any, text: str, max_seq_len: int) -> list[int]:
    try:
        enc = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        enc = tokenizer.encode(text)
    ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
    return ids[:max_seq_len]


def save_embedding_checkpoint(
    ckpt_dir: Path,
    model: Any,
    added_token_ids: Sequence[int],
    step: int,
    losses: list[float],
    optimizer_state: dict[str, Any] | None = None,
) -> Path:
    """Save compact new-row embedding delta and step metadata."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    idx_t = torch.tensor(list(added_token_ids), dtype=torch.long)
    in_w = model.get_input_embeddings().weight.detach().cpu()[idx_t].contiguous()
    save_file({"new_input_embeddings": in_w, "added_token_ids": idx_t}, str(ckpt_dir / "new_embeddings.safetensors"))
    state = {"step": step, "losses": losses, "num_added": len(added_token_ids)}
    with (ckpt_dir / "warmup_state.json").open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    if optimizer_state is not None:
        torch.save(optimizer_state, ckpt_dir / "optimizer_state.pt")
    return ckpt_dir


def load_embedding_checkpoint(
    ckpt_dir: Path,
    model: Any,
    added_token_ids: Sequence[int],
) -> tuple[int, list[float]]:
    """Restore compact new-row embedding delta into ``model`` and return ``(step, losses)``."""
    state_path = ckpt_dir / "warmup_state.json"
    emb_path = ckpt_dir / "new_embeddings.safetensors"
    if not state_path.exists() or not emb_path.exists():
        return 0, []
    with state_path.open("r", encoding="utf-8") as f:
        state = json.load(f)
    tensors = load_file(str(emb_path))
    new_rows = tensors["new_input_embeddings"]
    idx_t = torch.tensor(list(added_token_ids), dtype=torch.long, device=model.get_input_embeddings().weight.device)
    with torch.no_grad():
        in_w = model.get_input_embeddings().weight
        in_w[idx_t] = new_rows.to(device=in_w.device, dtype=in_w.dtype)
        out_emb = model.get_output_embeddings()
        if out_emb is not None and out_emb.weight.data_ptr() != in_w.data_ptr():
            out_emb.weight[idx_t] = new_rows.to(device=out_emb.weight.device, dtype=out_emb.weight.dtype)
    if getattr(model.config, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        model.tie_weights()
    return int(state["step"]), list(state["losses"])


def run_embedding_warmup(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    added_token_ids: Sequence[int],
    *,
    num_steps: int,
    lr: float = 1e-3,
    batch_size: int = 4,
    max_seq_len: int = 128,
    seed: int = 42,
    ckpt_dir: str | Path | None = None,
    save_every: int = 1,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Run resumable embeddings-only warmup with frozen backbone and old rows.

    Returns training metadata including per-step losses and verification that
    non-added original rows did not drift.
    """
    set_global_seed(seed)
    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    model.to(target_device)

    # Freeze all parameters, then unfreeze only embedding matrices.
    for p in model.parameters():
        p.requires_grad = False
    in_emb_param = model.get_input_embeddings().weight
    in_emb_param.requires_grad = True
    out_emb = model.get_output_embeddings()
    untied_out = out_emb is not None and out_emb.weight.data_ptr() != in_emb_param.data_ptr()
    if untied_out:
        out_emb.weight.requires_grad = True

    added_set = set(int(i) for i in added_token_ids)
    # Build mask: 1.0 on newly added rows, 0.0 on all original rows.
    grad_mask = torch.zeros(in_emb_param.size(0), 1, device=target_device, dtype=in_emb_param.dtype)
    if added_token_ids:
        grad_mask[torch.tensor(list(added_token_ids), dtype=torch.long, device=target_device)] = 1.0

    # Snapshot old rows before training to prove exact zero drift.
    min_new_id = min(added_token_ids) if added_token_ids else in_emb_param.size(0)
    old_snapshot = in_emb_param[:min_new_id].detach().clone()

    hooks = [in_emb_param.register_hook(lambda g: g * grad_mask)]
    params_to_opt = [in_emb_param]
    if untied_out:
        hooks.append(out_emb.weight.register_hook(lambda g: g * grad_mask))
        params_to_opt.append(out_emb.weight)

    # Disable decoupled weight decay so frozen original embedding rows masked to
    # zero gradient do NOT silently shrink toward zero during AdamW steps.
    optimizer = torch.optim.AdamW(params_to_opt, lr=lr, weight_decay=0.0, eps=1e-6)
    start_step = 0
    losses: list[float] = []
    ckpt_path = Path(ckpt_dir) if ckpt_dir is not None else None
    if ckpt_path is not None:
        start_step, losses = load_embedding_checkpoint(ckpt_path, model, added_token_ids)
        opt_path = ckpt_path / "optimizer_state.pt"
        if start_step > 0 and opt_path.exists():
            optimizer.load_state_dict(torch.load(opt_path, map_location=target_device))

    # Pre-tokenize text pool deterministically.
    pool = [_encode_ids(tokenizer, t, max_seq_len) for t in texts if t]
    pool = [ids for ids in pool if len(ids) >= 2]
    if not pool:
        for h in hooks:
            h.remove()
        raise ValueError("No valid sequences (length >= 2) provided for embedding warmup.")

    rng = random.Random(seed)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = 0

    use_amp = target_device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    try:
        for step in range(start_step, num_steps):
            # Advance RNG deterministically for exact resume reproducibility.
            batch = [pool[(step * batch_size + b) % len(pool)] if len(pool) <= batch_size else rng.choice(pool) for b in range(batch_size)]
            max_len = max(len(x) for x in batch)
            input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=target_device)
            attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=target_device)
            labels = torch.full((len(batch), max_len), -100, dtype=torch.long, device=target_device)
            for i, ids in enumerate(batch):
                t = torch.tensor(ids, dtype=torch.long, device=target_device)
                input_ids[i, : len(ids)] = t
                attn_mask[i, : len(ids)] = 1
                labels[i, : len(ids)] = t

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                try:
                    logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits.float()
                except TypeError:
                    logits = model(input_ids=input_ids, attention_mask=attn_mask).logits.float()
                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.size(-1)),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params_to_opt, 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_val = float(loss.item())
            losses.append(loss_val)

            if ckpt_path is not None and ((step + 1) % save_every == 0 or (step + 1) == num_steps):
                save_embedding_checkpoint(
                    ckpt_path, model, added_token_ids, step + 1, losses, optimizer.state_dict()
                )
    finally:
        for h in hooks:
            h.remove()

    old_unchanged = bool(torch.equal(model.get_input_embeddings().weight[:min_new_id], old_snapshot))
    return {
        "start_step": start_step,
        "end_step": num_steps,
        "losses": losses,
        "num_added_tokens": len(added_set),
        "old_rows_unchanged": old_unchanged,
        "final_loss": losses[-1] if losses else None,
    }
