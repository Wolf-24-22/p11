"""4-way parallel sentence loaders (FLORES-style) for fertility parity and pivot similarity.

Real source (verified ungated, CC-BY-SA-4.0):
  ``google/IndicGenBench_flores_in`` JSON files:
    - ``flores_{hi,te,ta}_en_dev.json`` (997 4-way aligned sentences)
      -> split deterministically (seed=42) into disjoint:
         * ``dev_tune`` (500): D1 fertility-balanced allocation & vocab size choice
         * ``dev_pivot`` (497): D2 pivot similarity & unseen-by-allocation dev check
    - ``flores_{hi,te,ta}_en_test.json`` (1,012 4-way aligned sentences)
      -> ``devtest``: strictly HELD OUT until post-freeze one-shot evaluation!
"""

from __future__ import annotations

import json
import random
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from data.normalize import normalize_text
from data.splits import assert_no_leakage

FLORES_BASE_URL = "https://huggingface.co/datasets/google/IndicGenBench_flores_in/resolve/main"
INDIC_LANGS = ("hi", "te", "ta")


class DatasetAccessError(RuntimeError):
    """Raised when a remote dataset is gated, missing, or unreachable ([H1])."""


@dataclass(frozen=True)
class ParallelExample:
    """One 4-way aligned sentence across English, Hindi, Telugu, and Tamil."""

    idx: int
    split: str
    en: str
    hi: str
    te: str
    ta: str

    def get(self, lang: str) -> str:
        """Return sentence text for the requested language code."""
        if lang not in {"en", "hi", "te", "ta"}:
            raise KeyError(f"Unsupported language code: {lang!r}")
        return getattr(self, lang)


def _write_jsonl(path: Path, rows: list[ParallelExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[ParallelExample]:
    rows: list[ParallelExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(ParallelExample(**json.loads(line)))
    return rows


def _download_flores_json(filename: str, raw_dir: Path) -> dict[str, Any]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    local_path = raw_dir / filename
    if not local_path.exists():
        url = f"{FLORES_BASE_URL}/{filename}"
        req = urllib.request.Request(url, headers={"User-Agent": "p11-indic-fertility/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
        except urllib.error.HTTPError as e:
            if e.code in {401, 403}:
                raise DatasetAccessError(
                    f"[H1] Dataset file {url} returned HTTP {e.code} (gated/auth required)."
                ) from e
            raise DatasetAccessError(f"[H1] Failed to download {url}: HTTP {e.code}") from e
        except OSError as e:
            raise DatasetAccessError(f"[H1] Network error downloading {url}: {e}") from e
        local_path.write_bytes(data)
    with local_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _join_flores_split(raw_dir: Path, hf_split: str, split_label: str) -> list[ParallelExample]:
    by_en: dict[str, dict[str, str]] = {}
    for lang in INDIC_LANGS:
        payload = _download_flores_json(f"flores_{lang}_en_{hf_split}.json", raw_dir)
        for ex in payload["examples"]:
            en_raw = normalize_text(ex["target"], lang="en", keep_newlines=False)
            src_raw = normalize_text(ex["source"], lang=lang, keep_newlines=False)
            if not en_raw or not src_raw:
                continue
            by_en.setdefault(en_raw, {"en": en_raw})[lang] = src_raw

    rows: list[ParallelExample] = []
    idx = 0
    for en_text in sorted(by_en.keys()):
        entry = by_en[en_text]
        if all(k in entry for k in ("en", "hi", "te", "ta")):
            rows.append(
                ParallelExample(
                    idx=idx,
                    split=split_label,
                    en=entry["en"],
                    hi=entry["hi"],
                    te=entry["te"],
                    ta=entry["ta"],
                )
            )
            idx += 1
    return rows


def load_flores_dev(
    cache_dir: str | Path = "data_cache",
    *,
    dev_tune_size: int = 500,
    seed: int = 42,
) -> dict[str, list[ParallelExample]]:
    """Load FLORES ``dev`` ONLY and split into disjoint ``dev_tune`` and ``dev_pivot``.

    Never touches ``flores_devtest`` so pre-freeze work cannot leak held-out data.
    """
    cache_root = Path(cache_dir) / "parallel"
    tune_path = cache_root / "flores_dev_tune.jsonl"
    pivot_path = cache_root / "flores_dev_pivot.jsonl"
    if tune_path.exists() and pivot_path.exists():
        dev_tune = _read_jsonl(tune_path)
        dev_pivot = _read_jsonl(pivot_path)
    else:
        raw_dir = cache_root / "raw"
        all_dev = _join_flores_split(raw_dir, hf_split="dev", split_label="dev")
        if len(all_dev) <= dev_tune_size:
            raise ValueError(f"Expected > {dev_tune_size} FLORES dev sentences, got {len(all_dev)}")
        rng = random.Random(seed)
        indices = list(range(len(all_dev)))
        rng.shuffle(indices)
        tune_idx = sorted(indices[:dev_tune_size])
        pivot_idx = sorted(indices[dev_tune_size:])
        dev_tune = [
            ParallelExample(i, "dev_tune", all_dev[k].en, all_dev[k].hi, all_dev[k].te, all_dev[k].ta)
            for i, k in enumerate(tune_idx)
        ]
        dev_pivot = [
            ParallelExample(i, "dev_pivot", all_dev[k].en, all_dev[k].hi, all_dev[k].te, all_dev[k].ta)
            for i, k in enumerate(pivot_idx)
        ]
        _write_jsonl(tune_path, dev_tune)
        _write_jsonl(pivot_path, dev_pivot)

    # Guarantee strict disjointness between dev_tune and dev_pivot across all 4 languages.
    for lang in ("en", "hi", "te", "ta"):
        assert_no_leakage(
            {
                "dev_tune": [ex.get(lang) for ex in dev_tune],
                "dev_pivot": [ex.get(lang) for ex in dev_pivot],
            }
        )
    return {"dev_tune": dev_tune, "dev_pivot": dev_pivot}


def load_flores_devtest(
    cache_dir: str | Path = "data_cache",
    *,
    allow_heldout_devtest: bool = False,
) -> list[ParallelExample]:
    """Load held-out FLORES ``devtest`` (1,012 4-way sentences).

    Hard guard: refuses to load unless ``allow_heldout_devtest=True`` (used only
    by ``eval/run_test.py`` after Phase 7 protocol freeze and H3 resume).
    """
    if not allow_heldout_devtest:
        raise PermissionError(
            "FLORES devtest is strictly held out until after the Phase 7 freeze commit "
            "and H3 human-audit resume. Pass allow_heldout_devtest=True only in run_test.py."
        )
    cache_root = Path(cache_dir) / "parallel"
    devtest_path = cache_root / "flores_devtest.jsonl"
    if devtest_path.exists():
        return _read_jsonl(devtest_path)
    rows = _join_flores_split(cache_root / "raw", hf_split="test", split_label="devtest")
    _write_jsonl(devtest_path, rows)
    return rows


# Authentic offline Devanagari, Telugu, Tamil, and English templates for tiny CPU smoke/tests.
_TINY_TEMPLATES: tuple[tuple[str, str, str, str], ...] = (
    (
        "The scientist studied the solar eclipse carefully in {city} during {season}.",
        "वैज्ञानिक ने {season} के दौरान {city} में सूर्य ग्रहण का ध्यानपूर्वक अध्ययन किया।",
        "శాస్త్రవేత్త {season} సమయంలో {city}లో సూర్యగ్రహణాన్ని జాగ్రత్తగా అధ్యయనం చేశారు.",
        "விஞ்ஞானி {season} காலத்தில் {city} நகரில் சூரிய கிரகணத்தை கவனமாக ஆய்வு செய்தார்.",
    ),
    (
        "Public libraries provide free textbooks and quiet reading rooms for students in {city} during {season}.",
        "सार्वजनिक पुस्तकालय {season} के दौरान {city} में छात्रों के लिए मुफ्त पाठ्यपुस्तकें और शांत वाचनालय देते हैं।",
        "ప్రజా గ్రంథాలయాలు {season} సమయంలో {city}లోని విద్యార్థులకు ఉచిత పాఠ్యపుస్తకాలు మరియు నిశ్శబ్ద పఠన గదులను అందిస్తాయి.",
        "பொது நூலகங்கள் {season} காலத்தில் {city} மாணவர்களுக்கு இலவச பாடப்புத்தகங்கள் மற்றும் அமைதியான வாசிப்பு அறைகளை வழங்குகின்றன.",
    ),
    (
        "Farmers near {city} planted drought-resistant millet varieties before {season} arrived.",
        "{city} के पास किसानों ने {season} आने से पहले सूखा-रोधी बाजरा की किस्में बोईं।",
        "{city} సమీపంలోని రైతులు {season} రాకముందే కరువును తట్టుకునే చిరుధాన్య రకాలను నాటారు.",
        "{city} அருகே உள்ள விவசாயிகள் {season} வருவதற்கு முன்பே வறட்சியைத் தாங்கும் சிறுதானியங்களை விதைத்தனர்.",
    ),
    (
        "Electric trains reduced daily commuting delays across {city} throughout {season}.",
        "बिजली की ट्रेनों ने पूरे {season} में {city} भर में दैनिक यात्रा की देरी कम की।",
        "విద్యుత్ రైళ్లు {season} అంతటా {city}లో రోజువారీ ప్రయాణ ఆలస్యాలను తగ్గించాయి.",
        "மின்சார ரயில்கள் {season} முழுவதும் {city} நகரில் தினசரி பயண தாமதங்களைக் குறைத்தன.",
    ),
    (
        "Community hospitals expanded vaccination clinics in {city} ahead of {season}.",
        "सामुदायिक अस्पतालों ने {season} से पहले {city} में टीकाकरण केंद्रों का विस्तार किया।",
        "కమ్యూనిటీ ఆసుపత్రులు {season}కు ముందే {city}లో టీకా కేంద్రాలను విస్తరించాయి.",
        "சமூக மருத்துவமனைகள் {season} காலத்திற்கு முன்பே {city} நகரில் தடுப்பூசி மையங்களை விரிவுபடுத்தின.",
    ),
    (
        "Engineers tested low-cost solar pumps for small orchards outside {city} in {season}.",
        "इंजीनियरों ने {season} में {city} के बाहर छोटे बागों के लिए कम लागत वाले सौर पंपों का परीक्षण किया।",
        "ఇంజనీర్లు {season}లో {city} వెలుపల చిన్న తోటల కోసం తక్కువ ఖర్చుతో కూడిన సౌర పంపులను పరీక్షించారు.",
        "பொறியாளர்கள் {season} காலத்தில் {city} வெளியே சிறிய தோட்டங்களுக்காக குறைந்த செலவு சூரிய குழாய்களை சோதித்தனர்.",
    ),
)

_CITIES_BY_SPLIT = {
    "dev_tune": [
        ("Pune", "पुणे", "పుణే", "புனே"),
        ("Jaipur", "जयपुर", "జైపూర్", "ஜெய்ப்பூர்"),
        ("Kochi", "कोच्चि", "కొచ్చి", "கொச்சி"),
        ("Bhopal", "भोपाल", "భోపాల్", "போபால்"),
    ],
    "dev_pivot": [
        ("Mysuru", "मैसूरु", "మైసూరు", "மைசூரு"),
        ("Madurai", "मदुरै", "మదురై", "மதுரை"),
        ("Vizag", "विशाखापत्तनम", "విశాఖపట్నం", "விசாகப்பட்டினம்"),
        ("Lucknow", "लखनऊ", "లక్నో", "லக்னோ"),
    ],
    "devtest": [
        ("Nagpur", "नागपुर", "నాగ్పూర్", "நாக்பூர்"),
        ("Coimbatore", "कोयंबटूर", "కోయంబత్తూర్", "கோயம்புத்தூர்"),
        ("Warangal", "वारंगल", "వరంగల్", "வாரங்கல்"),
        ("Patna", "पटना", "పాట్నా", "பாட்னா"),
    ],
}

_SEASONS_BY_SPLIT = {
    "dev_tune": [
        ("spring", "वसंत", "వసంతం", "வசந்த"),
        ("autumn", "शरद", "శరదృతువు", "இலையுதிர்"),
        ("winter", "सर्दी", "శీతాకాలం", "குளிர்"),
    ],
    "dev_pivot": [
        ("monsoon", "मानसून", "వర్షాకాలం", "பருவமழை"),
        ("summer", "गर्मी", "వేసవి", "கோடை"),
        ("harvest", "कटाई", "పంట", "அறுவடை"),
    ],
    "devtest": [
        ("early rain", "पहली बारिश", "తొలి వాన", "முதல் மழை"),
        ("midyear", "मध्य वर्ष", "మధ్య సంవత్సరం", "நடு ஆண்டு"),
        ("year end", "वर्ष अंत", "సంవత్సరాంతం", "ஆண்டு இறுதி"),
    ],
}


def build_tiny_parallel(
    dev_tune_size: int = 12,
    dev_pivot_size: int = 12,
    devtest_size: int = 12,
) -> dict[str, list[ParallelExample]]:
    """Build deterministic, strictly disjoint offline 4-way parallel sentences."""
    out: dict[str, list[ParallelExample]] = {}
    counts = {"dev_tune": dev_tune_size, "dev_pivot": dev_pivot_size, "devtest": devtest_size}
    for split, target_n in counts.items():
        cities = _CITIES_BY_SPLIT[split]
        seasons = _SEASONS_BY_SPLIT[split]
        rows: list[ParallelExample] = []
        idx = 0
        for c in cities:
            for s in seasons:
                for tmpl in _TINY_TEMPLATES:
                    if idx >= target_n:
                        break
                    rows.append(
                        ParallelExample(
                            idx=idx,
                            split=split,
                            en=normalize_text(tmpl[0].format(city=c[0], season=s[0]), "en", False),
                            hi=normalize_text(tmpl[1].format(city=c[1], season=s[1]), "hi", False),
                            te=normalize_text(tmpl[2].format(city=c[2], season=s[2]), "te", False),
                            ta=normalize_text(tmpl[3].format(city=c[3], season=s[3]), "ta", False),
                        )
                    )
                    idx += 1
                if idx >= target_n:
                    break
            if idx >= target_n:
                break
        out[split] = rows
    return out
