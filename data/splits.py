"""Deterministic leakage detection and seeded subsampling utilities."""

from __future__ import annotations

import random
from typing import Iterable, Mapping, Sequence, TypeVar

from data.normalize import normalize_for_dedup

T = TypeVar("T")


class LeakageError(RuntimeError):
    """Raised when normalized text overlaps between forbidden split pairs."""


# Pairs of splits that MUST NEVER share any normalized sentence/document.
FORBIDDEN_OVERLAP_PAIRS: tuple[tuple[str, str], ...] = (
    ("train", "dev"),
    ("train", "test"),
    ("dev", "test"),
    ("train", "devtest"),
    ("dev", "devtest"),
    ("dev_tune", "dev_pivot"),
    ("dev_tune", "devtest"),
    ("dev_pivot", "devtest"),
    ("dev_pivot", "dev_tune"),
    # Pivot similarity sentences must never overlap evaluation sets:
    ("dev_pivot", "lm_dev"),
    ("dev_pivot", "lm_test"),
    ("dev_pivot", "task_dev"),
    ("dev_pivot", "task_test"),
    ("dev_pivot", "test"),
    ("dev_pivot", "dev"),
    ("dev_tune", "lm_test"),
    ("dev_tune", "task_test"),
    ("lm_train", "lm_dev"),
    ("lm_train", "lm_test"),
    ("lm_dev", "lm_test"),
    ("task_train", "task_dev"),
    ("task_train", "task_test"),
    ("task_dev", "task_test"),
)


def fixed_subsample(items: Sequence[T], max_n: int | None, seed: int) -> list[T]:
    """Deterministically subsample up to ``max_n`` items while preserving order."""
    if max_n is None or len(items) <= max_n:
        return list(items)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(items)), k=max_n))
    return [items[i] for i in indices]


def _normalize_set(texts: Iterable[str], min_len: int = 8) -> set[str]:
    out: set[str] = set()
    for t in texts:
        nt = normalize_for_dedup(t)
        if len(nt) >= min_len:
            out.add(nt)
    return out


def assert_no_leakage(
    splits_by_name: Mapping[str, Iterable[str]],
    *,
    extra_forbidden_pairs: Sequence[tuple[str, str]] = (),
    min_len: int = 8,
    check_all_pairs: bool = False,
) -> dict[str, int]:
    """Verify zero normalized text overlap across forbidden split pairs.

    Args:
        splits_by_name: Mapping from split label (e.g. ``"train"``, ``"dev"``,
            ``"test"``, ``"dev_tune"``, ``"dev_pivot"``, ``"devtest"``) to
            raw text strings.
        extra_forbidden_pairs: Additional ``(split_a, split_b)`` pairs to check.
        min_len: Minimum normalized character length to include in hash set
            (avoids false positives on tiny 1-word answers like ``"yes"``).
        check_all_pairs: If True, forbid overlap between EVERY distinct pair of
            provided splits.

    Raises:
        LeakageError: If any forbidden pair shares one or more normalized texts.

    Returns:
        Summary dictionary mapping each split name to its unique normalized count.
    """
    norm_sets = {name: _normalize_set(texts, min_len=min_len) for name, texts in splits_by_name.items()}

    if check_all_pairs:
        names = sorted(norm_sets.keys())
        pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    else:
        seen_pairs: set[tuple[str, str]] = set()
        pairs = []
        for a, b in list(FORBIDDEN_OVERLAP_PAIRS) + list(extra_forbidden_pairs):
            if a == b or a not in norm_sets or b not in norm_sets:
                continue
            key = tuple(sorted((a, b)))
            if key not in seen_pairs:
                seen_pairs.add(key)
                pairs.append((a, b))

    for a, b in pairs:
        overlap = norm_sets[a] & norm_sets[b]
        if overlap:
            sample = next(iter(sorted(overlap)))[:80]
            raise LeakageError(
                f"Data leakage detected between '{a}' and '{b}': "
                f"{len(overlap)} overlapping normalized texts (sample={sample!r})."
            )

    return {name: len(s) for name, s in norm_sets.items()}


def deduplicate_texts(texts: Iterable[str], lang: str = "en", min_len: int = 12) -> list[str]:
    """Deduplicate normalized texts while preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in texts:
        key = normalize_for_dedup(raw, lang=lang)
        if len(key) < min_len or key in seen:
            continue
        seen.add(key)
        out.append(raw)
    return out
