"""Continued ByteLevel BPE training utilities and offline tiny base tokenizer builder."""

from __future__ import annotations

import copy
import heapq
import json
from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

# Regex matching GPT-4 / Qwen2.5 pre-tokenizer splitting.
BASE_SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def upgrade_pretokenizer_indic_marks(tok_json: dict[str, Any]) -> dict[str, Any]:
    """Upgrade ``\\p{L}`` to ``[\\p{L}\\p{M}]`` in Split regex pre-tokenizers.

    Why this matters (viva explanation):
        Indic scripts (Devanagari, Telugu, Tamil) attach vowel signs (matras),
        viramas/halants, anusvara, and nukta as Unicode combining marks (``\\p{M}``).
        The default GPT-4 / Qwen2.5 regex ``\\p{L}+`` breaks Indic words at *every*
        matra/virama, capping minimum possible fertility well above 2.5-5.0 even
        with unlimited BPE merges. Upgrading ``\\p{L}`` -> ``[\\p{L}\\p{M}]`` keeps
        Indic words intact for continued BPE while leaving ASCII/English
        pre-tokenization 100% identical (English has zero ``\\p{M}`` marks).
    """
    out = copy.deepcopy(tok_json)

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "Split" and isinstance(node.get("pattern"), dict):
                rx = node["pattern"].get("Regex")
                if isinstance(rx, str) and r"\p{L}" in rx and r"[\p{L}\p{M}]" not in rx:
                    node["pattern"]["Regex"] = rx.replace(r"\p{L}", r"[\p{L}\p{M}]")
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(out.get("pre_tokenizer"))
    return out


def _bytes_to_unicode_map() -> dict[int, str]:
    """Exact GPT-2 / HuggingFace ByteLevel byte-to-printable-char bijection."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_tiny_base_tokenizer_json() -> dict[str, Any]:
    """Build a deterministic 290-token local ByteLevel BPE ``tokenizer.json`` dict.

    Structure (0 network downloads):
      - IDs ``0..255``: raw ByteLevel alphabet (covers every UTF-8 byte, so
        Hindi, Telugu, Tamil, and English round-trip with zero ``<unk>``).
      - IDs ``256..285``: 30 common English ASCII merges (so English already
        has lower baseline fertility than Indic scripts, mirroring real LLMs).
      - IDs ``286..289``: 4 special ``added_tokens``
        (``<|endoftext|>``, ``<|pad|>``, ``<|im_start|>``, ``<|im_end|>``).
    """
    b2u = _bytes_to_unicode_map()
    vocab: dict[str, int] = {b2u[b]: b for b in range(256)}
    space_ch = b2u[ord(" ")]

    merges_pairs: list[tuple[str, str]] = [
        ("t", "h"), ("th", "e"), (space_ch, "t"), ("h", "e"),
        (space_ch + "t", "he"),
        ("i", "n"), ("e", "r"), ("a", "n"), ("r", "e"), ("o", "n"), ("a", "t"),
        ("e", "n"), ("e", "d"), ("s", "t"), ("i", "s"), ("o", "r"), ("e", "s"),
        ("i", "t"), ("a", "l"), ("a", "r"), ("t", "i"), ("i", "o"), ("io", "n"),
        ("an", "d"), (space_ch, "a"), (space_ch, "i"), (space_ch + "i", "n"),
        (space_ch, "o"), (space_ch + "o", "f"), ("t", "o"),
    ]
    merges: list[str] = []
    next_id = 256
    for a, b in merges_pairs:
        merged = a + b
        if merged not in vocab:
            vocab[merged] = next_id
            merges.append(f"{a} {b}")
            next_id += 1

    special_names = ["<|endoftext|>", "<|pad|>", "<|im_start|>", "<|im_end|>"]
    added_tokens = []
    for i, name in enumerate(special_names):
        tid = next_id + i
        vocab[name] = tid
        added_tokens.append(
            {
                "id": tid,
                "content": name,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )

    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": BASE_SPLIT_REGEX},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }


def build_tiny_base_tokenizer() -> PreTrainedTokenizerFast:
    """Return a HuggingFace ``PreTrainedTokenizerFast`` wrapping the tiny BPE tokenizer."""
    tok_json = build_tiny_base_tokenizer_json()
    raw = Tokenizer.from_str(json.dumps(tok_json))
    return PreTrainedTokenizerFast(
        tokenizer_object=raw,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|pad|>",
    )


def _merge_pair_in_seq(seq: tuple[str, ...], a: str, b: str, ab: str) -> tuple[str, ...]:
    """Replace non-overlapping occurrences of adjacent ``(a, b)`` with ``ab``."""
    out: list[str] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(ab)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


def learn_continued_bpe_merges(
    base_tokenizer_json: dict[str, Any],
    texts: Sequence[str],
    num_merges: int,
    *,
    max_unique_words: int = 40000,
    min_pair_freq: int = 2,
    upgrade_indic_marks: bool = True,
) -> list[tuple[str, str]]:
    """Learn new BPE merges strictly on top of a base tokenizer's segmentation.

    Algorithm (fast, pure Python, CPU-friendly):
      1. Optionally upgrade the pre-tokenizer regex ``\\p{L}`` -> ``[\\p{L}\\p{M}]``
         so Indic combining marks stay attached to their consonant base.
      2. Pre-tokenize ``texts`` into unique pre-token chunks with corpus counts
         (capped to the top ``max_unique_words`` chunks to bound memory < 2 GB).
      3. Encode each unique chunk with the base tokenizer to get its starting
         subword sequence (preserving all existing base merges and vocab IDs).
      4. Maintain pair frequencies and an inverted index ``pair -> {word_idx}``
         with a max-heap (negated count, lexicographic tie-break for determinism).
      5. Repeatedly pop the most frequent valid adjacent pair ``(a, b)`` whose
         concatenation ``a + b`` is NOT already in ``known_vocab``, append
         ``(a, b)`` to the merge list, update only affected words, and stop when
         ``num_merges`` merges are learned or frequencies drop below ``min_pair_freq``.
    """
    if num_merges <= 0 or not texts:
        return []

    working_json = (
        upgrade_pretokenizer_indic_marks(base_tokenizer_json)
        if upgrade_indic_marks
        else copy.deepcopy(base_tokenizer_json)
    )
    # Build known vocab set including added_tokens so we never collide.
    known_vocab: set[str] = set(working_json["model"]["vocab"].keys())
    for added in working_json.get("added_tokens", []):
        known_vocab.add(added["content"])

    base_tok = Tokenizer.from_str(json.dumps(working_json))
    normalizer = base_tok.normalizer
    pre_tok = base_tok.pre_tokenizer
    special_set = {added["content"] for added in working_json.get("added_tokens", [])}

    # Step 2: Normalize once (matching base tokenizer) and count unique pre-token chunks
    # without crossing boundaries.
    chunk_counts: Counter[str] = Counter()
    for text in texts:
        if not text:
            continue
        norm_text = normalizer.normalize_str(text) if normalizer is not None else text
        if pre_tok is not None:
            for chunk, _ in pre_tok.pre_tokenize_str(norm_text):
                if chunk and chunk not in special_set:
                    chunk_counts[chunk] += 1
        else:
            for chunk in norm_text.split():
                if chunk and chunk not in special_set:
                    chunk_counts[chunk] += 1

    top_chunks = chunk_counts.most_common(max_unique_words)

    # Step 3: Segment each already-pre-tokenized chunk directly with model.tokenize()
    # (calling base_tok.encode() here would apply ByteLevel a SECOND time and produce
    # double-encoded mojibake tokens that never occur during real tokenization!).
    words: list[tuple[str, ...]] = []
    freqs: list[int] = []
    for chunk, freq in top_chunks:
        tokens = tuple(t.value for t in base_tok.model.tokenize(chunk))
        if len(tokens) >= 2:
            words.append(tokens)
            freqs.append(freq)

    if not words:
        return []

    # Step 4: Pair frequencies and inverted word index.
    pair_freqs: dict[tuple[str, str], int] = defaultdict(int)
    pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)
    for wid, seq in enumerate(words):
        f = freqs[wid]
        for i in range(len(seq) - 1):
            pair = (seq[i], seq[i + 1])
            pair_freqs[pair] += f
            pair_to_words[pair].add(wid)

    heap: list[tuple[int, str, str]] = [
        (-cnt, p[0], p[1]) for p, cnt in pair_freqs.items() if cnt >= min_pair_freq
    ]
    heapq.heapify(heap)

    learned: list[tuple[str, str]] = []
    while len(learned) < num_merges and heap:
        neg_cnt, a, b = heapq.heappop(heap)
        pair = (a, b)
        current_cnt = pair_freqs.get(pair, 0)
        # Skip stale heap entries.
        if current_cnt < min_pair_freq or -neg_cnt != current_cnt:
            continue
        merged = a + b
        if merged in known_vocab:
            pair_freqs[pair] = 0
            continue

        learned.append(pair)
        known_vocab.add(merged)

        affected_wids = list(pair_to_words.pop(pair, ()))
        pair_freqs[pair] = 0
        touched_pairs: set[tuple[str, str]] = set()

        for wid in affected_wids:
            old_seq = words[wid]
            f = freqs[wid]
            # Subtract old adjacent pairs for this word.
            old_pairs = [(old_seq[i], old_seq[i + 1]) for i in range(len(old_seq) - 1)]
            new_seq = _merge_pair_in_seq(old_seq, a, b, merged)
            if new_seq == old_seq:
                continue
            for op in old_pairs:
                if op != pair:
                    pair_freqs[op] -= f
                    s = pair_to_words.get(op)
                    if s is not None:
                        s.discard(wid)
                    touched_pairs.add(op)
            # Add new adjacent pairs for this word.
            words[wid] = new_seq
            for i in range(len(new_seq) - 1):
                npair = (new_seq[i], new_seq[i + 1])
                pair_freqs[npair] += f
                pair_to_words[npair].add(wid)
                touched_pairs.add(npair)

        for tp in touched_pairs:
            cnt = pair_freqs.get(tp, 0)
            if cnt >= min_pair_freq:
                heapq.heappush(heap, (-cnt, tp[0], tp[1]))

    return learned
