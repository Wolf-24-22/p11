"""Bootstrap confidence intervals, paired significance tests, seed aggregation, and D3 interaction analysis."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import kendalltau, spearmanr, wilcoxon


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute sample mean, std, and two-sided ``(1 - alpha)`` percentile bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean_val = float(arr.mean())
    std_val = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1:
        return {"mean": mean_val, "std": 0.0, "ci_low": mean_val, "ci_high": mean_val}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean": mean_val, "std": std_val, "ci_low": lo, "ci_high": hi}


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired two-sided bootstrap test for ``mean(A - B)`` plus safe Wilcoxon signed-rank p-value."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Expected equal-length 1D arrays, got {a.shape} and {b.shape}")
    if a.size == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_boot": 1.0, "p_wilcoxon": 1.0}

    diffs = a - b
    mean_diff = float(diffs.mean())
    if np.allclose(diffs, 0.0):
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_boot": 1.0, "p_wilcoxon": 1.0}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    p_lo = float(np.mean(boot_means <= 0.0))
    p_hi = float(np.mean(boot_means >= 0.0))
    p_boot = float(min(1.0, 2.0 * min(p_lo, p_hi)))

    try:
        p_wil = float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        p_wil = 1.0

    return {
        "mean_diff": mean_diff,
        "ci_low": lo,
        "ci_high": hi,
        "p_boot": p_boot,
        "p_wilcoxon": p_wil,
    }


def aggregate_seed_metrics(
    per_seed_vectors: Sequence[Sequence[float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate per-example score vectors across random seeds (e.g. 3 seeds)."""
    if not per_seed_vectors:
        return {"mean": 0.0, "seed_std": 0.0, "ci_low": 0.0, "ci_high": 0.0, "num_seeds": 0, "mean_vector": []}
    mat = np.asarray(per_seed_vectors, dtype=np.float64)
    seed_means = mat.mean(axis=1)
    # Average per example across seeds so paired bootstrap compares identical example indices.
    mean_vec = mat.mean(axis=0)
    ci = bootstrap_ci(mean_vec, n_boot=n_boot, seed=seed)
    return {
        "mean": float(seed_means.mean()),
        "seed_std": float(seed_means.std(ddof=1)) if seed_means.size > 1 else 0.0,
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "num_seeds": int(mat.shape[0]),
        "mean_vector": [float(x) for x in mean_vec],
    }


def compute_d3_interaction(
    scores_by_arm_method: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    baseline_method: str = "zero_shot_en",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute D3 2xK factorial interaction: does extending the tokenizer change the best merge?

    For each merge method ``m``:
      - ``gain_orig(m) = score(orig, m) - score(orig, baseline_method)``
      - ``gain_ext(m)  = score(ext, m)  - score(ext, baseline_method)``
      - ``interaction(m) = gain_ext(m) - gain_orig(m)`` with 95% paired bootstrap CI.
    Also computes Spearman & Kendall rank correlations between method orderings
    under ``original`` vs ``extended`` tokenizers.
    """
    orig_map = scores_by_arm_method.get("original", {})
    ext_map = scores_by_arm_method.get("extended", {})
    methods = sorted(set(orig_map.keys()) & set(ext_map.keys()))
    if not methods:
        return {"interactions": [], "winner_changed": False, "spearman_rho": 1.0, "kendall_tau": 1.0}

    orig_means = {m: float(np.mean(orig_map[m])) for m in methods}
    ext_means = {m: float(np.mean(ext_map[m])) for m in methods}
    orig_vals = [orig_means[m] for m in methods]
    ext_vals = [ext_means[m] for m in methods]

    if len(methods) >= 2 and np.std(orig_vals) > 0 and np.std(ext_vals) > 0:
        rho = float(spearmanr(orig_vals, ext_vals).statistic)
        tau = float(kendalltau(orig_vals, ext_vals).statistic)
    else:
        rho, tau = 1.0, 1.0

    best_orig = max(methods, key=lambda m: orig_means[m])
    best_ext = max(methods, key=lambda m: ext_means[m])

    interactions: list[dict[str, Any]] = []
    has_base = baseline_method in orig_map and baseline_method in ext_map
    for m in methods:
        if has_base:
            d_orig = np.asarray(orig_map[m], dtype=np.float64) - np.asarray(orig_map[baseline_method], dtype=np.float64)
            d_ext = np.asarray(ext_map[m], dtype=np.float64) - np.asarray(ext_map[baseline_method], dtype=np.float64)
            tst = paired_bootstrap_test(d_ext, d_orig, n_boot=n_boot, seed=seed)
            gain_o = float(d_orig.mean())
            gain_e = float(d_ext.mean())
        else:
            tst = paired_bootstrap_test(ext_map[m], orig_map[m], n_boot=n_boot, seed=seed)
            gain_o = orig_means[m]
            gain_e = ext_means[m]
        interactions.append(
            {
                "method": m,
                "orig_mean": orig_means[m],
                "ext_mean": ext_means[m],
                "gain_orig_vs_base": gain_o,
                "gain_ext_vs_base": gain_e,
                "interaction_diff": tst["mean_diff"],
                "ci_low": tst["ci_low"],
                "ci_high": tst["ci_high"],
                "p_boot": tst["p_boot"],
            }
        )

    return {
        "baseline_method": baseline_method,
        "best_method_original": best_orig,
        "best_method_extended": best_ext,
        "winner_changed": best_orig != best_ext,
        "spearman_rho": rho,
        "kendall_tau": tau,
        "interactions": interactions,
    }
