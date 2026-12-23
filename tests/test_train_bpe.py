"""Offline unit tests for tokenizer.train_bpe."""

from __future__ import annotations

import json

from tokenizers import Tokenizer

from data.corpora import build_tiny_corpora
from tokenizer.train_bpe import (
    build_tiny_base_tokenizer,
    build_tiny_base_tokenizer_json,
    learn_continued_bpe_merges,
    upgrade_pretokenizer_indic_marks,
)


def test_tiny_base_tokenizer_round_trips_all_scripts() -> None:
    tok = build_tiny_base_tokenizer()
    assert tok.vocab_size == 290
    samples = [
        "Hello world testing 123!",
        "नमस्ते दुनिया, यह परीक्षण है।",
        "నమస్కారం ప్రపంచం, ఇది పరీక్ష.",
        "வணக்கம் உலகம், இது சோதனை.",
    ]
    for s in samples:
        ids = tok.encode(s, add_special_tokens=False)
        assert tok.decode(ids, skip_special_tokens=False) == s


def test_upgrade_pretokenizer_preserves_english_and_keeps_indic_marks() -> None:
    base_json = build_tiny_base_tokenizer_json()
    up_json = upgrade_pretokenizer_indic_marks(base_json)
    base_tok = Tokenizer.from_str(json.dumps(base_json))
    up_tok = Tokenizer.from_str(json.dumps(up_json))

    en = "Scientists predict Daniel will strengthen on Wednesday."
    assert base_tok.pre_tokenizer.pre_tokenize_str(en) == up_tok.pre_tokenizer.pre_tokenize_str(en)

    hi = "वास्तविक नियंत्रण"
    assert len(up_tok.pre_tokenizer.pre_tokenize_str(hi)) < len(
        base_tok.pre_tokenizer.pre_tokenize_str(hi)
    )


def test_learn_continued_bpe_merges_valid_and_deterministic() -> None:
    base_json = build_tiny_base_tokenizer_json()
    corpora = build_tiny_corpora(train_paras=16, dev_paras=4, test_paras=4)
    m1 = learn_continued_bpe_merges(base_json, corpora["train"]["hi"], num_merges=20, min_pair_freq=2)
    m2 = learn_continued_bpe_merges(base_json, corpora["train"]["hi"], num_merges=20, min_pair_freq=2)
    assert m1 == m2
    assert len(m1) == 20
    known = set(base_json["model"]["vocab"].keys())
    for a, b in m1:
        assert a in known and b in known
        assert (a + b) not in known
        known.add(a + b)
