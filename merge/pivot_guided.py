"""D2: Layer-wise English-pivot similarity-guided adapter merging.

Viva explanation of the weighting formula:
    Given layer-wise English-Indic representation similarities ``s_0, ..., s_{L-1}``
    computed on ``flores_dev_pivot`` parallel sentences (with mean ``s_bar``):

        w_l = clip(0.5 + gamma * (s_l - s_bar), w_min, w_max)
        dW_merged^(l) = tau * [ (1 - w_l) * dW_lang^(l) + w_l * dW_task_en^(l) ]

    Intuition:
      - In layers where English and Indic representations align closely
        (``s_l > s_bar``), the English task adapter transfers cleanly, so
        ``w_l > 0.5`` gives more weight to ``dW_task_en`` (when ``gamma > 0``).
      - In layers where the scripts diverge strongly (``s_l < s_bar``), we lean
        more on the Indic language adapter (``1 - w_l > 0.5``) to preserve
        script/lexical grounding.
      - Setting ``gamma = 0`` yields the **exact uniform-weight ablation**
        (``w_l == 0.5`` across all layers at identical total scale ``tau``).
      - ``gamma`` and ``tau`` form a tiny 2-parameter family tuned on DEV only.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import torch

from merge.methods import _assert_same_shapes, extract_layer_index


def compute_layer_merge_weights(
    similarities: Sequence[float],
    *,
    gamma: float = 1.0,
    w_min: float = 0.15,
    w_max: float = 0.85,
) -> list[float]:
    """Map layer-wise pivot similarities ``s_l`` to task-adapter weights ``w_l``."""
    if not similarities:
        return []
    if not (0.0 <= w_min < w_max <= 1.0):
        raise ValueError(f"Require 0 <= w_min < w_max <= 1, got [{w_min}, {w_max}]")
    mean_s = sum(similarities) / len(similarities)
    weights: list[float] = []
    for s in similarities:
        raw_w = 0.5 + gamma * (float(s) - mean_s)
        weights.append(max(w_min, min(w_max, raw_w)))
    return weights


def merge_pivot_guided(
    lang_deltas: Mapping[str, torch.Tensor],
    task_deltas: Mapping[str, torch.Tensor],
    similarities: Sequence[float],
    *,
    gamma: float = 1.0,
    tau: float = 1.0,
    w_min: float = 0.15,
    w_max: float = 0.85,
) -> tuple[dict[str, torch.Tensor], list[float]]:
    """Merge language and English task deltas using layer-wise pivot-guided weights."""
    keys = _assert_same_shapes(lang_deltas, task_deltas)
    layer_weights = compute_layer_merge_weights(similarities, gamma=gamma, w_min=w_min, w_max=w_max)
    merged: dict[str, torch.Tensor] = {}

    for k in keys:
        li = extract_layer_index(k)
        w = layer_weights[li] if 0 <= li < len(layer_weights) else 0.5
        out_dtype = lang_deltas[k].dtype
        merged[k] = (
            (tau * ((1.0 - w) * lang_deltas[k].float() + w * task_deltas[k].float()))
            .to(dtype=out_dtype)
            .contiguous()
        )
    return merged, layer_weights


def uniform_pivot_ablation(
    lang_deltas: Mapping[str, torch.Tensor],
    task_deltas: Mapping[str, torch.Tensor],
    similarities: Sequence[float],
    *,
    tau: float = 1.0,
    w_min: float = 0.15,
    w_max: float = 0.85,
) -> tuple[dict[str, torch.Tensor], list[float]]:
    """Direct D2 ablation: exact ``gamma = 0`` uniform weights at identical scale ``tau``."""
    return merge_pivot_guided(
        lang_deltas,
        task_deltas,
        similarities,
        gamma=0.0,
        tau=tau,
        w_min=w_min,
        w_max=w_max,
    )


def tune_pivot_hyperparams(
    lang_deltas: Mapping[str, torch.Tensor],
    task_deltas: Mapping[str, torch.Tensor],
    similarities: Sequence[float],
    score_fn: Callable[[dict[str, torch.Tensor]], float],
    *,
    gamma_grid: Sequence[float] = (-1.0, 0.5, 1.0, 2.0),
    tau_grid: Sequence[float] = (1.0, 1.4),
    w_min: float = 0.15,
    w_max: float = 0.85,
) -> dict[str, Any]:
    """Small DEV grid search over ``(gamma, tau)`` returning best config and trace."""
    best_score = float("-inf")
    best_cfg: dict[str, Any] = {"gamma": 1.0, "tau": 1.0, "weights": [], "dev_score": best_score}
    trace: list[dict[str, Any]] = []

    for gamma in gamma_grid:
        for tau in tau_grid:
            merged, weights = merge_pivot_guided(
                lang_deltas,
                task_deltas,
                similarities,
                gamma=float(gamma),
                tau=float(tau),
                w_min=w_min,
                w_max=w_max,
            )
            score = float(score_fn(merged))
            del merged
            trace.append({"gamma": float(gamma), "tau": float(tau), "dev_score": score, "weights": weights})
            if score > best_score:
                best_score = score
                best_cfg = {"gamma": float(gamma), "tau": float(tau), "weights": weights, "dev_score": score}

    return {"best": best_cfg, "trace": trace}
