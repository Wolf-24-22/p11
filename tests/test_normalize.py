"""Offline unit tests for data.normalize."""

from __future__ import annotations

import unicodedata

from data.normalize import normalize_for_dedup, normalize_for_qa_eval, normalize_text, split_words


def test_preserves_indic_combining_marks() -> None:
    hi = "वास्तविक उद्देश्य नियंत्रण"
    te = "శాస్త్రవేత్త సూర్యగ్రహణాన్ని అధ్యయనం"
    ta = "விஞ்ஞானிகள் சூறாவளியை வலுப்படுத்தும்"
    for lang, text in [("hi", hi), ("te", te), ("ta", ta)]:
        out = normalize_text(text, lang=lang)
        assert any(unicodedata.category(c).startswith("M") for c in out)
        assert out == unicodedata.normalize("NFKC", text)


def test_strips_control_chars_and_collapses_whitespace() -> None:
    raw = "नमस्ते\u200b\u0007   दुनिया\t\t!\r\n\r\n\r\nदूसरी   पंक्ति"
    out = normalize_text(raw, lang="hi", keep_newlines=True)
    assert "\u200b" not in out
    assert "\u0007" not in out
    assert "नमस्ते दुनिया !" in out
    assert "\n\n\n" not in out


def test_zwnj_kept_inside_indic_but_removed_at_boundary() -> None:
    raw = "\u200cक्\u200dष\u200c\u200c"
    out = normalize_text(raw, lang="hi")
    assert "\u200d" in out
    assert not out.startswith("\u200c")
    assert not out.endswith("\u200c")


def test_split_words_ignores_pure_punctuation() -> None:
    assert split_words("Hello , world !", lang="en") == ["Hello", "world"]
    assert split_words("यह एक परीक्षण है ।", lang="hi") == ["यह", "एक", "परीक्षण", "है"]


def test_normalize_for_qa_and_dedup() -> None:
    assert normalize_for_qa_eval("The Kaveri River!", "en") == "kaveri river"
    assert normalize_for_qa_eval("कावेरी नदी।", "hi") == "कावेरी नदी"
    assert normalize_for_dedup("Hello, World!") == normalize_for_dedup("hello world")
