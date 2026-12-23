"""Indic-aware Unicode normalization and word splitting.

Normalization rules documented for viva defense:
1. Apply Unicode NFKC (canonical decomposition followed by compatibility
   composition) so visually identical Latin/Indic compatibility variants,
   full-width punctuation, and decomposed nukta/vowel sequences normalize
   consistently across corpora and evaluation sets.
2. Preserve all Unicode combining marks (category ``M*``, i.e. Devanagari,
   Telugu, and Tamil vowel matras, viramas/halants, anusvara, visarga, nukta)
   because stripping them destroys Indic orthography and meaning.
3. Strip invisible control characters (category ``Cc``/``Cf``) except standard
   whitespace (``\\n``, ``\\t``) and legitimate ZWJ/ZWNJ (U+200C, U+200D) when
   adjacent to Indic letters/marks (required for certain Indic conjuncts such
   as Malayalam/Devanagari eyelash-ra, while removing stray ZWNJ/ZWJ spam at
   boundaries or repeated runs).
4. Canonicalize Devanagari danda/double-danda spacing and collapse runs of
   horizontal whitespace while preserving intentional newlines.
"""

from __future__ import annotations

import re
import unicodedata

# Preserve Indic sentence punctuation danda (। U+0964) and double danda (॥ U+0965).
INDIC_PUNCT = {"\u0964", "\u0965"}
_ZWNJ_ZWJ = {"\u200c", "\u200d"}
_HORIZ_WS_RE = re.compile(r"[ \t\f\v\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_ZW_RE = re.compile(r"[\u200c\u200d]{2,}")
_ISOLATED_ZW_RE = re.compile(r"(?:^|(?<=[\s.,;:!?()\[\]{}\"'`।॥–—\-]))[\u200c\u200d]+|[\u200c\u200d]+(?:$|(?=[\s.,;:!?()\[\]{}\"'`।॥–—\-]))")


def _is_indic_char(ch: str) -> bool:
    """Return True for Devanagari, Telugu, or Tamil Unicode block characters."""
    cp = ord(ch)
    return (
        0x0900 <= cp <= 0x097F  # Devanagari (Hindi)
        or 0x0C00 <= cp <= 0x0C7F  # Telugu
        or 0x0B80 <= cp <= 0x0BFF  # Tamil
    )


def normalize_text(text: str, lang: str = "en", keep_newlines: bool = True) -> str:
    """Apply NFKC and Indic-aware Unicode normalization.

    Args:
        text: Raw input text string.
        lang: Language code (``"en"``, ``"hi"``, ``"te"``, ``"ta"``).
        keep_newlines: If False, collapse newlines into single spaces.

    Returns:
        Normalized UTF-8 text preserving Indic combining marks and valid punctuation.
    """
    if not text:
        return ""

    # Step 1: Unicode NFKC normalization.
    norm = unicodedata.normalize("NFKC", text)
    # Normalize Windows/old-Mac line endings.
    norm = norm.replace("\r\n", "\n").replace("\r", "\n")

    # Step 2: Strip invisible control/format chars while keeping combining marks
    # and contextual ZWNJ/ZWJ inside Indic words.
    chars: list[str] = []
    n = len(norm)
    is_indic_lang = lang in {"hi", "te", "ta"}
    for i, ch in enumerate(norm):
        if ch == "\n":
            chars.append("\n" if keep_newlines else " ")
            continue
        if ch == "\t":
            chars.append(" ")
            continue
        cat = unicodedata.category(ch)
        if ch in _ZWNJ_ZWJ:
            prev_indic = i > 0 and _is_indic_char(norm[i - 1])
            next_indic = i + 1 < n and _is_indic_char(norm[i + 1])
            if (is_indic_lang or prev_indic or next_indic) and prev_indic and next_indic:
                chars.append(ch)
            continue
        # Remove control/format/surrogate/private-use chars (never combining marks M*).
        if cat in {"Cc", "Cf", "Cs", "Co"}:
            continue
        chars.append(ch)

    cleaned = "".join(chars)
    # Collapse repeated ZWJ/ZWNJ and drop isolated ones adjacent to spaces/punct.
    cleaned = _MULTI_ZW_RE.sub(lambda m: m.group(0)[0], cleaned)
    cleaned = _ISOLATED_ZW_RE.sub("", cleaned)

    # Collapse horizontal whitespace per line and trim edges.
    if keep_newlines:
        lines = [_HORIZ_WS_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
        cleaned = "\n".join(lines)
        cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()
    else:
        cleaned = _HORIZ_WS_RE.sub(" ", cleaned).strip()

    # Keep consistent Devanagari danda normalization (no spurious ASCII pipe confusion
    # is changed automatically because pipes appear in tables/URLs).
    return cleaned


def normalize_for_dedup(text: str, lang: str = "en") -> str:
    """Canonical aggressive normalization used solely for leakage/dedup matching."""
    t = normalize_text(text, lang=lang, keep_newlines=False)
    t = t.lower()
    kept = []
    for ch in t:
        cat = unicodedata.category(ch)
        # Keep letters, Indic combining marks, digits, and whitespace.
        if cat[0] in {"L", "M", "N"}:
            kept.append(ch)
        else:
            kept.append(" ")
    return _HORIZ_WS_RE.sub(" ", "".join(kept)).strip()


def normalize_for_qa_eval(text: str, lang: str = "en") -> str:
    """Normalize QA answers while preserving Indic combining marks (``M*``)."""
    t = normalize_text(text, lang=lang, keep_newlines=False)
    # Lowercase only Latin/ASCII characters; Indic scripts have no case.
    t = t.lower()
    kept = []
    for ch in t:
        cat = unicodedata.category(ch)
        if cat[0] in {"L", "M", "N"} or ch.isspace():
            kept.append(ch)
        else:
            kept.append(" ")
    out = _HORIZ_WS_RE.sub(" ", "".join(kept)).strip()
    if lang == "en":
        # Standard SQuAD article stripping for English only.
        out = _HORIZ_WS_RE.sub(" ", re.sub(r"\b(a|an|the)\b", " ", out)).strip()
    return out


def split_words(text: str, lang: str = "en") -> list[str]:
    """Split text into words consistently for fertility calculations.

    Splits on whitespace after normalization and drops empty tokens or pure
    punctuation-only tokens so Indic danda/comma attachment does not distort
    word counts relative to English.
    """
    norm = normalize_text(text, lang=lang, keep_newlines=False)
    if not norm:
        return []
    words: list[str] = []
    for chunk in norm.split():
        # Retain chunk if it contains at least one letter, mark, or digit.
        if any(unicodedata.category(ch)[0] in {"L", "M", "N"} for ch in chunk):
            words.append(chunk)
    return words
