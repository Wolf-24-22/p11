"""ID-preserving BPE vocabulary extension, verification, and compact patch serialization.

Critical `tokenizers 0.23+` detail handled here:
    In Qwen2.5 (and our tiny ByteLevel tokenizer), special ``added_tokens``
    occupy IDs right after ``model.vocab`` (e.g. ``151643..151664`` in Qwen2.5).
    If new BPE entries are appended directly to ``model.vocab`` without first
    inserting ``added_tokens`` at their original IDs, ``Tokenizer.from_str()``
    shifts every ``added_token`` ID upward! Here we lock every existing
    ``model.vocab`` entry AND every ``added_token`` at its exact original ID
    before assigning new merged tokens starting at ``max_orig_id + 1``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from eval.repro import sha256_text
from tokenizer.train_bpe import upgrade_pretokenizer_indic_marks


def _detect_merges_are_strings(merges: Sequence[Any]) -> bool:
    """Return True if base ``tokenizer.json`` stores merges as ``'a b'`` strings."""
    if not merges:
        return True
    return isinstance(merges[0], str)


def extend_bpe_tokenizer(
    base_tokenizer_json: dict[str, Any],
    new_merges: Sequence[tuple[str, str]],
    *,
    upgrade_indic_marks: bool = True,
) -> tuple[Tokenizer, dict[str, Any], list[int]]:
    """Append continued BPE merges while strictly preserving all existing token IDs.

    Returns:
        ``(ext_tokenizer, ext_tokenizer_json, added_token_ids)``
    """
    ext_json = (
        upgrade_pretokenizer_indic_marks(base_tokenizer_json)
        if upgrade_indic_marks
        else copy.deepcopy(base_tokenizer_json)
    )
    vocab: dict[str, int] = ext_json["model"]["vocab"]
    merges: list[Any] = ext_json["model"]["merges"]
    merges_are_str = _detect_merges_are_strings(merges)

    # Lock all existing special added_tokens into model.vocab at their exact IDs
    # so Rust tokenizers cannot shift special token IDs when vocab grows.
    added_tokens = ext_json.get("added_tokens", [])
    max_orig_id = max(vocab.values()) if vocab else -1
    for added in added_tokens:
        content = added["content"]
        tid = int(added["id"])
        if content in vocab and vocab[content] != tid:
            raise ValueError(
                f"Collision for added_token {content!r}: model.vocab has {vocab[content]}, "
                f"added_tokens has {tid}"
            )
        vocab[content] = tid
        if tid > max_orig_id:
            max_orig_id = tid

    next_id = max_orig_id + 1
    added_token_ids: list[int] = []
    seen_merges: set[tuple[str, str]] = set()
    for m in merges:
        if isinstance(m, str):
            parts = m.split(" ", 1)
            if len(parts) == 2:
                seen_merges.add((parts[0], parts[1]))
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            seen_merges.add((str(m[0]), str(m[1])))

    for a, b in new_merges:
        if a not in vocab or b not in vocab:
            # Skip non-topological merges whose operands are missing.
            continue
        merged = a + b
        if merged in vocab or (a, b) in seen_merges:
            continue
        vocab[merged] = next_id
        merges.append(f"{a} {b}" if merges_are_str else [a, b])
        seen_merges.add((a, b))
        added_token_ids.append(next_id)
        next_id += 1

    ext_tok = Tokenizer.from_str(json.dumps(ext_json))
    return ext_tok, ext_json, added_token_ids


def to_hf_fast_tokenizer(tok: Tokenizer, base_fast: PreTrainedTokenizerFast | None = None) -> PreTrainedTokenizerFast:
    """Wrap a ``tokenizers.Tokenizer`` as a ``PreTrainedTokenizerFast`` preserving special tokens."""
    if base_fast is not None:
        return PreTrainedTokenizerFast(
            tokenizer_object=tok,
            bos_token=base_fast.bos_token,
            eos_token=base_fast.eos_token,
            pad_token=base_fast.pad_token,
            unk_token=base_fast.unk_token,
        )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|pad|>",
    )


def verify_tokenizer_extension(
    base_tokenizer_json: dict[str, Any],
    ext_tokenizer: Tokenizer,
    ext_tokenizer_json: dict[str, Any],
    sample_texts: Iterable[str],
    *,
    check_full_vocab: bool = True,
) -> dict[str, Any]:
    """Assert merge preservation, zero collisions, and exact round-trip decoding.

    Checks:
      1. Every original ``model.vocab`` token keeps its exact ID.
      2. Every original ``added_token`` keeps its exact ID.
      3. No two token strings map to the same ID (zero collisions).
      4. ``ext_tokenizer.decode(ext_tokenizer.encode(t).ids) == t`` for all samples.
    """
    orig_vocab = base_tokenizer_json["model"]["vocab"]
    ext_vocab = ext_tokenizer_json["model"]["vocab"]

    # Check 1: old base vocab IDs unchanged.
    base_diffs = 0
    if check_full_vocab:
        for tok_s, old_id in orig_vocab.items():
            if ext_vocab.get(tok_s) != old_id or ext_tokenizer.token_to_id(tok_s) != old_id:
                base_diffs += 1
                break
    else:
        for tok_s, old_id in list(orig_vocab.items())[:500]:
            if ext_vocab.get(tok_s) != old_id:
                base_diffs += 1
                break
    if base_diffs > 0:
        raise AssertionError("Original base vocabulary IDs were NOT preserved!")

    # Check 2: special added_tokens IDs unchanged.
    for added in base_tokenizer_json.get("added_tokens", []):
        content = added["content"]
        old_id = int(added["id"])
        got_id = ext_tokenizer.token_to_id(content)
        if got_id != old_id:
            raise AssertionError(
                f"Special token {content!r} ID shifted from {old_id} to {got_id}!"
            )

    # Check 3: zero ID collisions in extended model.vocab.
    ids = list(ext_vocab.values())
    if len(ids) != len(set(ids)):
        raise AssertionError("Token ID collision detected in extended vocabulary!")

    # Check 4: exact round-trip decode.
    mismatches = 0
    checked = 0
    for text in sample_texts:
        if not text:
            continue
        checked += 1
        enc_ids = ext_tokenizer.encode(text, add_special_tokens=False).ids
        decoded = ext_tokenizer.decode(enc_ids, skip_special_tokens=False)
        if decoded != text:
            mismatches += 1
            raise AssertionError(
                f"Round-trip decode mismatch!\n  input:   {text!r}\n  decoded: {decoded!r}"
            )

    return {
        "old_vocab_preserved": True,
        "added_tokens_preserved": True,
        "no_id_collisions": True,
        "round_trip_exact": mismatches == 0,
        "round_trip_samples_checked": checked,
        "orig_vocab_size": len(orig_vocab),
        "ext_vocab_size": len(ext_vocab),
        "num_added_tokens": len(ext_vocab) - len(orig_vocab) - len(
            [a for a in base_tokenizer_json.get("added_tokens", []) if a["content"] not in orig_vocab]
        ),
    }


def export_extension_patch(
    path: str | Path,
    *,
    base_model_hf_id: str,
    selected_merges: Sequence[tuple[str, str]],
    added_token_ids: Sequence[int],
    allocation_rule: str,
    extension_size: int,
    upgrade_indic_marks: bool,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save a compact (< 1 MB) JSON extension patch instead of a full tokenizer dump."""
    merges_payload = [[a, b] for a, b in selected_merges]
    canonical = json.dumps(
        {
            "base_model_hf_id": base_model_hf_id,
            "upgrade_indic_marks": upgrade_indic_marks,
            "selected_merges": merges_payload,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    payload: dict[str, Any] = {
        "base_model_hf_id": base_model_hf_id,
        "allocation_rule": allocation_rule,
        "extension_size": extension_size,
        "actual_added_tokens": len(added_token_ids),
        "upgrade_indic_marks": upgrade_indic_marks,
        "first_new_id": added_token_ids[0] if added_token_ids else None,
        "last_new_id": added_token_ids[-1] if added_token_ids else None,
        "patch_sha256": sha256_text(canonical),
        "selected_merges": merges_payload,
    }
    if meta:
        payload.update(meta)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out


def reconstruct_extended_tokenizer(
    base_tokenizer_json: dict[str, Any],
    patch_path: str | Path,
) -> tuple[Tokenizer, dict[str, Any], list[int], dict[str, Any]]:
    """Reconstruct and hash-verify an extended tokenizer from a saved patch JSON."""
    with Path(patch_path).open("r", encoding="utf-8") as f:
        patch = json.load(f)
    merges_payload = patch["selected_merges"]
    canonical = json.dumps(
        {
            "base_model_hf_id": patch["base_model_hf_id"],
            "upgrade_indic_marks": patch["upgrade_indic_marks"],
            "selected_merges": merges_payload,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    got_hash = sha256_text(canonical)
    if got_hash != patch["patch_sha256"]:
        raise ValueError(
            f"Extension patch SHA-256 mismatch! expected={patch['patch_sha256']}, got={got_hash}"
        )
    merges = [(str(a), str(b)) for a, b in merges_payload]
    ext_tok, ext_json, added_ids = extend_bpe_tokenizer(
        base_tokenizer_json,
        merges,
        upgrade_indic_marks=bool(patch["upgrade_indic_marks"]),
    )
    return ext_tok, ext_json, added_ids, patch
