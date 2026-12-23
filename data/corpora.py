"""Monolingual tokenizer-training and LM-warmup corpora loaders.

Real source (verified ungated, CC-BY-SA-3.0 & GFDL):
  ``wikimedia/wikipedia`` (configs ``20231101.hi``, ``20231101.te``,
  ``20231101.ta``, ``20231101.en``), streamed deterministically and sliced into
  strictly disjoint ``train``, ``dev`` (LM BPC eval), and ``test`` (post-freeze
  LM BPC eval) sets after filtering out any overlap with FLORES or task texts.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

from data.normalize import normalize_for_dedup, normalize_text
from data.splits import assert_no_leakage

LANG_TO_WIKI_CONFIG = {
    "hi": "20231101.hi",
    "te": "20231101.te",
    "ta": "20231101.ta",
    "en": "20231101.en",
}


def _extract_paragraphs(article_text: str, lang: str, min_chars: int = 80, max_chars: int = 1200) -> list[str]:
    norm = normalize_text(article_text, lang=lang, keep_newlines=True)
    out: list[str] = []
    for block in norm.split("\n"):
        line = block.strip()
        if min_chars <= len(line) <= max_chars:
            out.append(line)
    return out


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps({"text": line}, ensure_ascii=False) + "\n")


def _read_lines(path: Path) -> list[str]:
    out: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line)["text"])
    return out


def load_monolingual_corpora(
    langs: Iterable[str],
    cache_dir: str | Path = "data_cache",
    *,
    train_chars_per_lang: dict[str, int] | None = None,
    dev_paras_per_lang: int = 200,
    test_paras_per_lang: int = 200,
    forbidden_texts: Iterable[str] = (),
    include_test: bool = False,
    seed: int = 42,
) -> dict[str, dict[str, list[str]]]:
    """Stream and cache leakage-filtered Wikipedia paragraphs per language.

    Args:
        langs: Language codes to load (e.g. ``["hi", "te", "ta", "en"]``).
        cache_dir: Root cache directory (gitignored).
        train_chars_per_lang: Target character budget for the ``train`` split.
        dev_paras_per_lang: Held-out paragraph count for DEV BPC evaluation.
        test_paras_per_lang: Held-out paragraph count for post-freeze TEST BPC.
        forbidden_texts: Benchmark/parallel texts that must never appear in corpora.
        include_test: When False (pre-freeze default), omit ``test`` from returned dict.
        seed: Deterministic shuffle seed for train/dev/test slicing.

    Returns:
        ``{split: {lang: [paragraphs...]}}`` for requested splits.
    """
    train_budgets = train_chars_per_lang or {"hi": 1800000, "te": 1800000, "ta": 1800000, "en": 600000}
    forbidden_norm = {normalize_for_dedup(t) for t in forbidden_texts if len(normalize_for_dedup(t)) >= 8}
    root = Path(cache_dir) / "corpora"

    result: dict[str, dict[str, list[str]]] = {"train": {}, "dev": {}}
    if include_test:
        result["test"] = {}

    for lang in langs:
        tr_path = root / f"wiki_{lang}_train.jsonl"
        dv_path = root / f"wiki_{lang}_dev.jsonl"
        te_path = root / f"wiki_{lang}_test.jsonl"

        if tr_path.exists() and dv_path.exists() and te_path.exists():
            tr_paras = _read_lines(tr_path)
            dv_paras = _read_lines(dv_path)
            te_paras = _read_lines(te_path)
        else:
            from datasets import load_dataset

            wiki_cfg = LANG_TO_WIKI_CONFIG[lang]
            try:
                ds = load_dataset("wikimedia/wikipedia", wiki_cfg, split="train", streaming=True)
            except Exception as e:
                raise RuntimeError(
                    f"[H1] Could not stream wikimedia/wikipedia ({wiki_cfg}): {e}"
                ) from e

            target_train_chars = int(train_budgets.get(lang, 1000000))
            # Collect extra paragraphs upfront so dev/test slices are strictly disjoint.
            collected: list[str] = []
            seen: set[str] = set()
            total_chars = 0
            # Buffer overhead for dev + test paragraphs (~300 chars each avg).
            overhead_chars = (dev_paras_per_lang + test_paras_per_lang) * 600
            for row in ds:
                for para in _extract_paragraphs(row.get("text", ""), lang=lang):
                    key = normalize_for_dedup(para, lang=lang)
                    if len(key) < 20 or key in seen or key in forbidden_norm:
                        continue
                    seen.add(key)
                    collected.append(para)
                    total_chars += len(para)
                    if total_chars >= target_train_chars + overhead_chars and len(collected) > (
                        dev_paras_per_lang + test_paras_per_lang + 50
                    ):
                        break
                if total_chars >= target_train_chars + overhead_chars and len(collected) > (
                    dev_paras_per_lang + test_paras_per_lang + 50
                ):
                    break

            rng = random.Random(f"{seed}:{lang}")
            rng.shuffle(collected)
            te_paras = collected[:test_paras_per_lang]
            dv_paras = collected[test_paras_per_lang : test_paras_per_lang + dev_paras_per_lang]
            tr_paras = []
            tr_chars = 0
            for para in collected[test_paras_per_lang + dev_paras_per_lang :]:
                tr_paras.append(para)
                tr_chars += len(para)
                if tr_chars >= target_train_chars:
                    break

            _write_lines(tr_path, tr_paras)
            _write_lines(dv_path, dv_paras)
            _write_lines(te_path, te_paras)

        # Always guard against train/dev/test corpus leakage.
        assert_no_leakage({"lm_train": tr_paras, "lm_dev": dv_paras, "lm_test": te_paras})
        result["train"][lang] = tr_paras
        result["dev"][lang] = dv_paras
        if include_test:
            result["test"][lang] = te_paras

    return result


# Offline synthetic Indic + English vocabulary banks for tiny CPU corpus generation.
_TINY_TOPICS: dict[str, list[str]] = {
    "en": [
        "renewable energy grid", "coastal mangrove forest", "regional rail network",
        "primary school science", "irrigation canal sensor", "mountain weather station",
        "municipal water filter", "digital archive catalog", "ceramic craft museum",
        "urban bicycle corridor", "botanical seed bank", "lunar orbit telescope",
    ],
    "hi": [
        "नवीकरणीय ऊर्जा ग्रिड", "तटीय मैंग्रोव वन", "क्षेत्रीय रेल नेटवर्क",
        "प्राथमिक विद्यालय विज्ञान", "सिंचाई नहर सेंसर", "पर्वतीय मौसम केंद्र",
        "नगर जल फिल्टर", "डिजिटल अभिलेखागार सूची", "मिट्टी शिल्प संग्रहालय",
        "शहरी साइकिल मार्ग", "वनस्पति बीज बैंक", "चंद्र कक्षा दूरबीन",
    ],
    "te": [
        "పునరుత్పాదక శక్తి గ్రిడ్", "తీరప్రాంత మడ అడవి", "ప్రాంతీయ రైలు నెట్వర్క్",
        "ప్రాథమిక పాఠశాల విజ్ఞానం", "నీటిపారుదల కాలువ సెన్సార్", "పర్వత వాతావరణ కేంద్రం",
        "పురపాలక నీటి ఫిల్టర్", "డిజిటల్ ఆర్కైవ్ జాబితా", "మట్టి కళా ప్రదర్శనశాల",
        "నగర సైకిల్ మార్గం", "వృక్ష విత్తన బ్యాంకు", "చంద్ర కక్ష్య టెలిస్కోప్",
    ],
    "ta": [
        "புதுப்பிக்கத்தக்க ஆற்றல் கட்டமைப்பு", "கடலோர சதுப்புநில காடு", "பிராந்திய ரயில் வலையமைப்பு",
        "ஆரம்ப பள்ளி அறிவியல்", "நீர்ப்பாசன கால்வாய் உணரி", "மலை வானிலை நிலையம்",
        "நகராட்சி நீர் வடிகட்டி", "டிஜிட்டல் ஆவண பட்டியல்", "மண்பாண்ட கலை அருங்காட்சியகம்",
        "நகர மிதிவண்டி பாதை", "தாவர விதை வங்கி", "நிலவு சுற்றுப்பாதை தொலைநோக்கி",
    ],
}

_TINY_FRAMES: dict[str, list[str]] = {
    "en": [
        "Reports published in cycle {k} describe how the {topic} improved local reliability and lowered operating expense across districts.",
        "Teams working on the {topic} during period {k} measured steady gains in maintenance scheduling and public transparency.",
    ],
    "hi": [
        "चक्र {k} में प्रकाशित रिपोर्ट बताती हैं कि {topic} ने स्थानीय विश्वसनीयता बढ़ाई और सभी जिलों में संचालन खर्च घटाया।",
        "अवधि {k} के दौरान {topic} पर काम कर रहे दलों ने रखरखाव योजना और सार्वजनिक पारदर्शिता में लगातार सुधार दर्ज किया।",
    ],
    "te": [
        "చక్రం {k}లో ప్రచురితమైన నివేదికలు {topic} స్థానిక విశ్వసనీయతను పెంచి జిల్లాల్లో నిర్వహణ వ్యయాన్ని తగ్గించిందని పేర్కొన్నాయి.",
        "కాలం {k} సమయంలో {topic}పై పనిచేస్తున్న బృందాలు నిర్వహణ ప్రణాళిక మరియు పారదర్శకతలో స్థిరమైన పురోగతిని నమోదు చేశాయి.",
    ],
    "ta": [
        "சுழற்சி {k} இல் வெளியிடப்பட்ட அறிக்கைகள் {topic} உள்ளூர் நம்பகத்தன்மையை உயர்த்தி மாவட்டங்களில் செலவைக் குறைத்ததாகக் கூறுகின்றன.",
        "காலம் {k} போது {topic} திட்டத்தில் பணிபுரிந்த குழுக்கள் பராமரிப்பு திட்டமிடல் மற்றும் வெளிப்படைத்தன்மையில் முன்னேற்றம் கண்டன.",
    ],
}


def build_tiny_corpora(
    train_paras: int = 24,
    dev_paras: int = 8,
    test_paras: int = 8,
    langs: Iterable[str] = ("en", "hi", "te", "ta"),
) -> dict[str, dict[str, list[str]]]:
    """Build deterministic, strictly disjoint offline monolingual corpora."""
    out: dict[str, dict[str, list[str]]] = {"train": {}, "dev": {}, "test": {}}
    split_specs = [("train", train_paras, 100), ("dev", dev_paras, 500), ("test", test_paras, 900)]
    for lang in langs:
        topics = _TINY_TOPICS[lang]
        frames = _TINY_FRAMES[lang]
        for split_name, count, offset in split_specs:
            paras: list[str] = []
            for i in range(count):
                topic = topics[i % len(topics)]
                frame = frames[i % len(frames)]
                paras.append(normalize_text(frame.format(k=offset + i, topic=topic), lang=lang, keep_newlines=False))
            out[split_name][lang] = paras
    return out
