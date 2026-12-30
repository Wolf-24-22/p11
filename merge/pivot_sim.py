"""Layer-wise English-Indic representation similarity on parallel DEV pivot sentences.

Viva explanation of Linear CKA and Mean Cosine Similarity:
    Given mean-pooled layer-``l`` hidden states ``X in R^{N x d}`` (English pivot)
    and ``Y in R^{N x d}`` (aligned Indic sentence) across ``N`` parallel
    sentences from ``flores_dev_pivot`` (strictly disjoint from tuning & test):

    1. **Mean Paired Cosine Similarity**:
       ``s_l = (1/N) * sum_i cos(X_i, Y_i)``. Direct directional alignment,
       invariant to positive per-vector scaling, sensitive to orthogonal rotation.
    2. **Linear CKA** (Centered Kernel Alignment, Kornblith et al.):
       After centering columns ``Xc = X - mean(X)``, ``Yc = Y - mean(Y)``:

           CKA(X, Y) = ||Yc^T Xc||_F^2 / (||Xc^T Xc||_F * ||Yc^T Yc||_F)

       Linear CKA is invariant to *both* orthogonal rotations AND isotropic
       scaling of hidden representations, making it robust across Transformer
       layers whose activation norms grow with depth.

    **Shuffled-pivot control**: randomly permutes sentence alignments (and
    optionally swaps Indic languages) so parallel semantic correspondence is
    destroyed. A valid D2 signal must NOT match the shuffled-pivot control.
"""

from __future__ import annotations

import random
from typing import Any, Sequence

import numpy as np
import torch

from data.parallel import ParallelExample


def linear_cka(x: np.ndarray | torch.Tensor, y: np.ndarray | torch.Tensor) -> float:
    """Compute linear Centered Kernel Alignment (CKA) in ``[0, 1]``."""
    xt = torch.as_tensor(x, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.float64)
    if xt.ndim != 2 or yt.ndim != 2 or xt.shape[0] != yt.shape[0]:
        raise ValueError(f"Expected matching 2D matrices (N, d), got {xt.shape} and {yt.shape}")
    if xt.shape[0] < 2:
        return 0.0
    xc = xt - xt.mean(dim=0, keepdim=True)
    yc = yt - yt.mean(dim=0, keepdim=True)
    hsic_xy = torch.linalg.norm(yc.T @ xc, ord="fro") ** 2
    norm_x = torch.linalg.norm(xc.T @ xc, ord="fro")
    norm_y = torch.linalg.norm(yc.T @ yc, ord="fro")
    denom = (norm_x * norm_y).item()
    if denom <= 1e-12:
        return 0.0
    return float(max(0.0, min(1.0, (hsic_xy.item() / denom))))


def mean_cosine_sim(x: np.ndarray | torch.Tensor, y: np.ndarray | torch.Tensor) -> float:
    """Compute mean paired cosine similarity across ``N`` aligned sentences."""
    xt = torch.as_tensor(x, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.float64)
    if xt.shape != yt.shape or xt.ndim != 2:
        raise ValueError(f"Expected identical 2D shapes, got {xt.shape} vs {yt.shape}")
    xn = torch.linalg.norm(xt, dim=1).clamp_min(1e-12)
    yn = torch.linalg.norm(yt, dim=1).clamp_min(1e-12)
    dots = (xt * yt).sum(dim=1) / (xn * yn)
    return float(dots.mean().item())


def _encode_ids(tokenizer: Any, text: str, max_seq_len: int) -> list[int]:
    try:
        enc = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        enc = tokenizer.encode(text)
    ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
    return ids[:max_seq_len] if ids else [0]


@torch.no_grad()
def extract_layer_representations(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_seq_len: int = 128,
    device: str | torch.device | None = None,
) -> list[torch.Tensor]:
    """Return mean-pooled hidden states ``[layer_0, ..., layer_{L-1}]`` of shape ``(N, d)``."""
    model.eval()
    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    per_layer: list[list[torch.Tensor]] | None = None

    for text in texts:
        ids = _encode_ids(tokenizer, text, max_seq_len)
        input_ids = torch.tensor([ids], dtype=torch.long, device=target_device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(target_device.type == "cuda")):
            out = model(input_ids=input_ids, output_hidden_states=True)
        # Skip index 0 (raw input embeddings); keep transformer block outputs 1..L.
        hidden_layers = out.hidden_states[1:]
        if per_layer is None:
            per_layer = [[] for _ in range(len(hidden_layers))]
        for li, h in enumerate(hidden_layers):
            pooled = h[0].float().mean(dim=0).cpu()
            per_layer[li].append(pooled)

    if per_layer is None:
        return []
    return [torch.stack(rows, dim=0) for rows in per_layer]


def build_shuffled_pivot_pairs(
    pivot_examples: Sequence[ParallelExample],
    target_lang: str,
    *,
    seed: int = 999,
) -> tuple[list[str], list[str], str]:
    """Break English-Indic parallel alignment for the mandatory D2 shuffled-pivot control.

    Uses BOTH a different Indic language AND a deranged sentence permutation so
    neither exact semantics nor positional order matches.
    """
    wrong_lang_map = {"hi": "ta", "te": "hi", "ta": "te"}
    wrong_lang = wrong_lang_map.get(target_lang, target_lang)
    rng = random.Random(seed)
    en_texts = [ex.en for ex in pivot_examples]
    ind_texts = [ex.get(wrong_lang) for ex in pivot_examples]
    # Guarantee a true derangement so no sentence stays aligned with itself.
    n = len(ind_texts)
    if n > 1:
        orig_ind = list(ind_texts)
        perm = list(range(n))
        for _ in range(32):
            rng.shuffle(perm)
            if all(perm[i] != i and orig_ind[perm[i]] != orig_ind[i] for i in range(n)):
                break
        else:
            # Deterministic cyclic shift fallback.
            shift = 1
            perm = [(i + shift) % n for i in range(n)]
            if any(orig_ind[perm[i]] == orig_ind[i] for i in range(n)):
                for s in range(2, n):
                    cand = [(i + s) % n for i in range(n)]
                    if all(orig_ind[cand[i]] != orig_ind[i] for i in range(n)):
                        perm = cand
                        break
        ind_texts = [orig_ind[p] for p in perm]
    return en_texts, ind_texts, wrong_lang


def compute_pivot_similarity_by_layer(
    model: Any,
    tokenizer: Any,
    pivot_examples: Sequence[ParallelExample],
    indic_lang: str,
    *,
    pivot_lang: str = "en",
    metric: str = "linear_cka",
    shuffled: bool = False,
    max_seq_len: int = 128,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Compute layer-wise similarity curve ``[s_0, ..., s_{L-1}]`` on DEV pivot sentences."""
    if metric not in {"linear_cka", "mean_cosine"}:
        raise ValueError(f"Unknown similarity metric: {metric!r}")

    if shuffled:
        en_texts, ind_texts, used_lang = build_shuffled_pivot_pairs(
            pivot_examples, indic_lang, seed=seed + 1000
        )
    else:
        en_texts = [ex.get(pivot_lang) for ex in pivot_examples]
        ind_texts = [ex.get(indic_lang) for ex in pivot_examples]
        used_lang = indic_lang

    en_reps = extract_layer_representations(model, tokenizer, en_texts, max_seq_len=max_seq_len, device=device)
    ind_reps = extract_layer_representations(model, tokenizer, ind_texts, max_seq_len=max_seq_len, device=device)

    fn = linear_cka if metric == "linear_cka" else mean_cosine_sim
    scores = [fn(x, y) for x, y in zip(en_reps, ind_reps)]
    return {
        "indic_lang": indic_lang,
        "used_indic_lang": used_lang,
        "pivot_lang": pivot_lang,
        "metric": metric,
        "shuffled": shuffled,
        "num_layers": len(scores),
        "scores": scores,
        "mean_similarity": (sum(scores) / len(scores)) if scores else 0.0,
    }
