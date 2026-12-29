"""Adapter delta extraction, merging baselines, and safe weight application context.

Implemented merging baselines (for D2 and D3 factorial comparison):
  1. ``zero_shot_en``: ``dW = dW_task_en`` (no language adapter merge).
  2. ``indic_only``: ``dW = dW_task_indic`` (trained on available Indic task data).
  3. ``stacking`` (MAD-X style modular stacking): routes the Indic language
     adapter onto feed-forward/output-projection modules and the English task
     adapter onto attention routing modules.
  4. ``averaging``: simple uniform average ``0.5 * dW_lang + 0.5 * dW_task_en``.
  5. ``task_arithmetic``: ``lambda_lang * dW_lang + lambda_task * dW_task_en``.
  6. ``ties_dare``: optional DARE random drop + rescale followed by TIES
     magnitude trimming (top-``density`` fraction), dominant-sign election, and
     disjoint sign-consistent mean scaled by ``tau``.

All delta dicts are keyed by normalized base module path (e.g.
``"transformer.h.0.attn.c_attn"`` or ``"model.layers.0.self_attn.q_proj"``),
and every merge preserves exact matrix shapes and dtype.
"""

from __future__ import annotations

import contextlib
import re
from typing import Any, Iterator, Mapping, Sequence

import torch

_LAYER_INDEX_RE = re.compile(r"\.(?:layers|h)\.(\d+)\.")


def extract_layer_index(module_name: str) -> int:
    """Parse integer Transformer block index from a module name (or ``-1``)."""
    m = _LAYER_INDEX_RE.search(module_name)
    return int(m.group(1)) if m else -1


def _clean_lora_base_key(param_name: str) -> str:
    name = param_name
    if name.startswith("base_model.model."):
        name = name[len("base_model.model."):]
    return name


def extract_lora_deltas(
    peft_model: Any,
    *,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Compute effective full-rank weight deltas ``dW = (alpha/r) * (B @ A)`` per target layer.

    Handles both ``nn.Linear`` (weight shape ``[out, in]``) and HuggingFace
    GPT-2 ``Conv1D`` (weight shape ``[in, out]``) automatically by checking the
    base module's weight shape and transposing if needed.
    """
    deltas: dict[str, torch.Tensor] = {}
    base_modules = dict(peft_model.base_model.model.named_modules())

    for name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "scaling")):
            continue
        active = list(mod.active_adapters) if hasattr(mod, "active_adapters") else list(mod.lora_A.keys())
        if not active:
            continue
        adapter_name = active[0]
        if adapter_name not in mod.lora_A or adapter_name not in mod.lora_B:
            continue
        A = mod.lora_A[adapter_name].weight.detach().float()
        B = mod.lora_B[adapter_name].weight.detach().float()
        scale = float(mod.scaling[adapter_name])
        delta = (B @ A) * scale

        clean_key = _clean_lora_base_key(name)
        base_mod = base_modules.get(clean_key)
        if base_mod is not None and hasattr(base_mod, "weight"):
            target_shape = tuple(base_mod.weight.shape)
            if tuple(delta.shape) != target_shape and tuple(delta.T.shape) == target_shape:
                delta = delta.T.contiguous()
        deltas[clean_key] = delta.to(device="cpu", dtype=dtype).contiguous()
    return deltas


def _assert_same_shapes(
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
) -> list[str]:
    keys = sorted(set(a.keys()) & set(b.keys()))
    if not keys:
        raise ValueError("Adapters have zero overlapping target modules to merge.")
    for k in keys:
        if a[k].shape != b[k].shape:
            raise ValueError(f"Shape mismatch on {k}: {a[k].shape} vs {b[k].shape}")
    return keys


def merge_stacking(
    lang_deltas: Mapping[str, torch.Tensor],
    task_deltas: Mapping[str, torch.Tensor],
    *,
    lang_modules: Sequence[str],
    task_modules: Sequence[str],
) -> dict[str, torch.Tensor]:
    """MAD-X style modular stacking across distinct submodules per layer."""
    keys = _assert_same_shapes(lang_deltas, task_deltas)
    lang_set = set(lang_modules)
    task_set = set(task_modules)
    merged: dict[str, torch.Tensor] = {}
    for k in keys:
        leaf = k.split(".")[-1]
        if leaf in lang_set:
            merged[k] = lang_deltas[k].clone()
        elif leaf in task_set:
            merged[k] = task_deltas[k].clone()
        else:
            merged[k] = 0.5 * (lang_deltas[k] + task_deltas[k])
    return merged


def merge_averaging(
    lang_deltas: Mapping[str, torch.Tensor],
    task_deltas: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Simple uniform 50/50 weight averaging."""
    keys = _assert_same_shapes(lang_deltas, task_deltas)
    return {
        k: (0.5 * (lang_deltas[k].float() + task_deltas[k].float())).to(dtype=lang_deltas[k].dtype).contiguous()
        for k in keys
    }


def merge_task_arithmetic(
    lang_deltas: Mapping[str, torch.Tensor],
    task_deltas: Mapping[str, torch.Tensor],
    *,
    lambda_lang: float = 0.7,
    lambda_task: float = 0.9,
) -> dict[str, torch.Tensor]:
    """Task arithmetic linear combination of language and task deltas."""
    keys = _assert_same_shapes(lang_deltas, task_deltas)
    return {
        k: (lambda_lang * lang_deltas[k].float() + lambda_task * task_deltas[k].float())
        .to(dtype=lang_deltas[k].dtype)
        .contiguous()
        for k in keys
    }


def _dare_drop(tensor: torch.Tensor, drop_rate: float, gen: torch.Generator) -> torch.Tensor:
    if drop_rate <= 0.0:
        return tensor
    keep_prob = 1.0 - drop_rate
    mask = (torch.rand(tensor.shape, generator=gen, dtype=torch.float32) < keep_prob).float()
    return (tensor * mask) / keep_prob


def _trim_top_density(tensor: torch.Tensor, density: float) -> torch.Tensor:
    if density >= 1.0:
        return tensor
    flat = tensor.abs().reshape(-1)
    k = max(1, int(round(flat.numel() * density)))
    threshold = torch.topk(flat, k, largest=True).values.min()
    return torch.where(tensor.abs() >= threshold, tensor, torch.zeros_like(tensor))


def merge_ties_dare(
    lang_deltas: Mapping[str, torch.Tensor],
    task_deltas: Mapping[str, torch.Tensor],
    *,
    density: float = 0.5,
    dare_drop_rate: float = 0.1,
    tau: float = 1.0,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """DARE-dropout + TIES (trim, elect dominant sign, disjoint mean) merge."""
    keys = _assert_same_shapes(lang_deltas, task_deltas)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    merged: dict[str, torch.Tensor] = {}

    for k in keys:
        d1 = _dare_drop(lang_deltas[k].float(), dare_drop_rate, gen)
        d2 = _dare_drop(task_deltas[k].float(), dare_drop_rate, gen)
        t1 = _trim_top_density(d1, density)
        t2 = _trim_top_density(d2, density)
        # Elect dominant sign via sum of trimmed deltas.
        elected = torch.sign(t1 + t2)
        m1 = (torch.sign(t1) == elected) & (t1 != 0)
        m2 = (torch.sign(t2) == elected) & (t2 != 0)
        numer = torch.where(m1, t1, torch.zeros_like(t1)) + torch.where(m2, t2, torch.zeros_like(t2))
        denom = m1.float() + m2.float()
        disjoint_mean = torch.where(denom > 0, numer / denom.clamp_min(1.0), torch.zeros_like(numer))
        merged[k] = (tau * disjoint_mean).to(dtype=lang_deltas[k].dtype).contiguous()
    return merged


@contextlib.contextmanager
def apply_merged_deltas(
    base_model: Any,
    deltas: Mapping[str, torch.Tensor],
) -> Iterator[Any]:
    """Temporarily add ``deltas`` onto ``base_model`` weights and restore bit-for-bit on exit."""
    modules = dict(base_model.named_modules())
    backups: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for key, delta in deltas.items():
                mod = modules.get(key)
                if mod is None or not hasattr(mod, "weight"):
                    raise KeyError(f"Base model has no weight module matching {key!r}")
                w = mod.weight
                if tuple(w.shape) != tuple(delta.shape):
                    raise ValueError(f"Delta shape mismatch for {key}: {delta.shape} vs {w.shape}")
                backups.append((w, w.detach().clone()))
                w.add_(delta.to(device=w.device, dtype=w.dtype))
        yield base_model
    finally:
        with torch.no_grad():
            for w, orig in backups:
                w.copy_(orig)


def factor_deltas_to_lora(
    deltas: Mapping[str, torch.Tensor],
    rank: int,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Compact SVD factorization of merged deltas into low-rank ``(A, B)`` pairs."""
    factored: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k, d in deltas.items():
        df = d.float()
        r = min(rank, min(df.shape))
        u, s, vh = torch.linalg.svd(df, full_matrices=False)
        root_s = torch.sqrt(s[:r].clamp_min(0.0))
        b = u[:, :r] * root_s.unsqueeze(0)
        a = root_s.unsqueeze(1) * vh[:r, :]
        factored[k] = (a.contiguous(), b.contiguous())
    return factored
