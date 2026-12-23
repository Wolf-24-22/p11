"""Offline unit tests for tokenizer.extend (merge preservation, collisions, round-trip)."""

from __future__ import annotations

from pathlib import Path

import pytest

from data.corpora import build_tiny_corpora
from data.parallel import build_tiny_parallel
from tokenizer.extend import (
    export_extension_patch,
    extend_bpe_tokenizer,
    reconstruct_extended_tokenizer,
    verify_tokenizer_extension,
)
from tokenizer.train_bpe import build_tiny_base_tokenizer_json, learn_continued_bpe_merges


def test_extend_preserves_old_and_special_ids_and_round_trips(tmp_path: Path) -> None:
    base_json = build_tiny_base_tokenizer_json()
    corpora = build_tiny_corpora(train_paras=16, dev_paras=4, test_paras=4)
    parallel = build_tiny_parallel(dev_tune_size=6, dev_pivot_size=6, devtest_size=6)["dev_tune"]
    merges = learn_continued_bpe_merges(base_json, corpora["train"]["te"], num_merges=24)

    ext_tok, ext_json, added_ids = extend_bpe_tokenizer(base_json, merges, upgrade_indic_marks=True)
    assert len(added_ids) == 24
    # Special tokens occupy 286..289, so new IDs must start at 290.
    assert added_ids[0] == 290

    samples = [ex.get(lang) for ex in parallel for lang in ("en", "hi", "te", "ta")]
    ver = verify_tokenizer_extension(base_json, ext_tok, ext_json, samples, check_full_vocab=True)
    assert ver["old_vocab_preserved"] is True
    assert ver["added_tokens_preserved"] is True
    assert ver["no_id_collisions"] is True
    assert ver["round_trip_exact"] is True

    # Verify patch round-trip and tamper detection.
    patch_path = export_extension_patch(
        tmp_path / "patch.json",
        base_model_hf_id="local/tiny-gpt2",
        selected_merges=merges,
        added_token_ids=added_ids,
        allocation_rule="fertility_balanced",
        extension_size=24,
        upgrade_indic_marks=True,
    )
    rebuilt_tok, _, rebuilt_ids, _ = reconstruct_extended_tokenizer(base_json, patch_path)
    assert rebuilt_ids == added_ids
    assert rebuilt_tok.encode(parallel[0].te).ids == ext_tok.encode(parallel[0].te).ids

    tampered = patch_path.read_text(encoding="utf-8").replace("local/tiny-gpt2", "other/model")
    patch_path.write_text(tampered, encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        reconstruct_extended_tokenizer(base_json, patch_path)
