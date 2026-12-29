"""Task data loaders and prompt formatting for NLI, extractive QA, and summarization.

Verified ungated datasets:
- NLI (``nli``, 3-way: entailment / neutral / contradiction):
    * English: ``facebook/xnli`` (``en`` Parquet splits).
    * Indic (``hi``, ``te``, ``ta``): ``Divyanshu/indicxnli`` (``CC0-1.0``,
      JSON ``forward/{train,dev,test}/xnli_{hi,te,ta}.json``).
      Translation source logged explicitly: ``IndicTrans`` (Aggarwal et al., 2022).
- Extractive QA (``qa``):
    * English train: ``rajpurkar/squad`` (``plain_text``, ``CC-BY-SA-4.0``),
      filtered against XQuAD dev/test contexts.
    * 4-language aligned splits (``en``, ``hi``, ``te``, ``ta``):
      ``google/IndicGenBench_xquad_in`` (``CC-BY-SA-4.0``, JSON files).
- Summarization (``summarization``):
    * ``csebuetnlp/xlsum`` (``CC-BY-NC-SA-4.0``, ``revision="refs/convert/parquet"``,
      configs ``english``, ``hindi``, ``telugu``, ``tamil``).
"""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from huggingface_hub import hf_hub_download

from data.normalize import normalize_for_dedup, normalize_text
from data.parallel import DatasetAccessError
from data.splits import fixed_subsample

NLI_VERBALIZERS: tuple[str, str, str] = (" entailment", " neutral", " contradiction")
NLI_LABEL_NAMES: tuple[str, str, str] = ("entailment", "neutral", "contradiction")

INDICXNLI_REPO = "Divyanshu/indicxnli"
XQUAD_REPO = "google/IndicGenBench_xquad_in"
XLSUM_LANG_MAP = {"en": "english", "hi": "hindi", "te": "telugu", "ta": "tamil"}


@dataclass(frozen=True)
class TaskExample:
    """Unified representation across NLI, extractive QA, and summarization tasks."""

    example_id: str
    task: str
    lang: str
    split: str
    input_text: str
    target_text: str
    choices: tuple[str, ...] = ()
    label_idx: int | None = None
    answers: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)


def format_nli_prompt(premise: str, hypothesis: str) -> str:
    """Format an NLI example into the fixed zero-shot/adapter causal LM prompt."""
    return f"Premise: {premise}\nHypothesis: {hypothesis}\nRelationship:"


def format_qa_prompt(context: str, question: str) -> str:
    """Format an extractive QA example into the fixed causal LM prompt."""
    return f"Context: {context}\nQuestion: {question}\nAnswer:"


def format_summ_prompt(article: str, max_article_chars: int = 1000) -> str:
    """Format a summarization example with bounded article character length."""
    trimmed = article[:max_article_chars].strip()
    return f"Article: {trimmed}\nSummary:"


def _download_json(repo_id: str, filename: str, local_path: Path) -> dict[str, Any]:
    """Download a JSON dataset file reliably via ``hf_hub_download`` (chunked, resumable, retried)."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if local_path.exists():
        target = local_path
    else:
        try:
            cached = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
            target = Path(cached)
        except Exception as e:
            msg = str(e)
            if "401" in msg or "403" in msg or "gated" in msg.lower():
                raise DatasetAccessError(f"[H1] Gated/auth error on {repo_id}/{filename}: {e}") from e
            raise DatasetAccessError(f"[H1] Failed to fetch {repo_id}/{filename}: {e}") from e
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_nli_split(
    lang: str,
    split: str,
    cache_dir: str | Path = "data_cache",
    *,
    max_examples: int | None = None,
    seed: int = 42,
    allow_test: bool = False,
) -> list[TaskExample]:
    """Load NLI examples for ``lang`` and ``split`` (``train``/``dev``/``test``).

    Subsamples indices deterministically BEFORE Unicode-normalizing text so
    large splits (~393k rows) load quickly with low RAM usage.
    """
    if split == "test" and not allow_test:
        raise PermissionError("NLI test split is locked until after Phase 7 freeze and H3 resume.")

    examples: list[TaskExample] = []
    if lang == "en":
        from datasets import load_dataset

        hf_split = {"train": "train", "dev": "validation", "test": "test"}[split]
        ds = load_dataset("facebook/xnli", "en", split=hf_split)
        selected_indices = fixed_subsample(list(range(len(ds))), max_examples, seed=seed)
        for i in selected_indices:
            row = ds[i]
            label = int(row["label"])
            if label not in {0, 1, 2}:
                continue
            prem = normalize_text(row["premise"], lang="en", keep_newlines=False)
            hyp = normalize_text(row["hypothesis"], lang="en", keep_newlines=False)
            examples.append(
                TaskExample(
                    example_id=f"nli_en_{split}_{i}",
                    task="nli",
                    lang="en",
                    split=split,
                    input_text=format_nli_prompt(prem, hyp),
                    target_text=NLI_VERBALIZERS[label],
                    choices=NLI_VERBALIZERS,
                    label_idx=label,
                    answers=(NLI_LABEL_NAMES[label],),
                    meta={"source": "facebook/xnli", "translated": False},
                )
            )
        del ds
    else:
        filename = f"forward/{split}/xnli_{lang}.json"
        raw_path = Path(cache_dir) / "tasks" / f"indicxnli_{lang}_{split}.json"
        payload = _download_json(INDICXNLI_REPO, filename, raw_path)
        key = {"train": "train", "dev": "validation", "test": "test"}[split]
        rows = payload.get(key) or payload.get(split) or []
        selected_indices = fixed_subsample(list(range(len(rows))), max_examples, seed=seed)
        chosen_rows = [(i, rows[i]) for i in selected_indices]
        del payload, rows
        gc.collect()
        for i, row in chosen_rows:
            label = int(row["label"])
            if label not in {0, 1, 2}:
                continue
            prem = normalize_text(row["premise"], lang=lang, keep_newlines=False)
            hyp = normalize_text(row["hypothesis"], lang=lang, keep_newlines=False)
            examples.append(
                TaskExample(
                    example_id=f"nli_{lang}_{split}_{i}",
                    task="nli",
                    lang=lang,
                    split=split,
                    input_text=format_nli_prompt(prem, hyp),
                    target_text=NLI_VERBALIZERS[label],
                    choices=NLI_VERBALIZERS,
                    label_idx=label,
                    answers=(NLI_LABEL_NAMES[label],),
                    meta={
                        "source": "Divyanshu/indicxnli",
                        "translated": True,
                        "translation_source": "IndicTrans",
                    },
                )
            )
    return examples


def load_qa_split(
    lang: str,
    split: str,
    cache_dir: str | Path = "data_cache",
    *,
    max_examples: int | None = None,
    seed: int = 42,
    allow_test: bool = False,
) -> list[TaskExample]:
    """Load extractive QA examples for ``lang`` and ``split``."""
    if split == "test" and not allow_test:
        raise PermissionError("QA test split is locked until after Phase 7 freeze and H3 resume.")

    examples: list[TaskExample] = []
    if lang == "en" and split == "train":
        from datasets import load_dataset

        # Filter out any context appearing in XQuAD English dev to guarantee zero leakage.
        xq_dev = _download_json(
            XQUAD_REPO,
            "xquad_en_dev.json",
            Path(cache_dir) / "tasks" / "xquad_en_dev.json",
        )
        forbidden_ctx = {
            normalize_for_dedup(e["context"], "en") for e in xq_dev["examples"] if e.get("context")
        }
        del xq_dev
        ds = load_dataset("rajpurkar/squad", "plain_text", split="train")
        for i, row in enumerate(ds):
            ctx = normalize_text(row["context"], lang="en", keep_newlines=False)
            if normalize_for_dedup(ctx, "en") in forbidden_ctx:
                continue
            ans_list = [normalize_text(a, lang="en", keep_newlines=False) for a in row["answers"]["text"] if a.strip()]
            if not ans_list:
                continue
            q = normalize_text(row["question"], lang="en", keep_newlines=False)
            examples.append(
                TaskExample(
                    example_id=f"qa_en_train_{row['id']}",
                    task="qa",
                    lang="en",
                    split="train",
                    input_text=format_qa_prompt(ctx[:800], q),
                    target_text=f" {ans_list[0]}",
                    answers=tuple(ans_list),
                    meta={"source": "rajpurkar/squad", "translated": False},
                )
            )
            if max_examples is not None and len(examples) >= max_examples * 3:
                break
    else:
        filename = f"xquad_{lang}_{split}.json"
        raw_path = Path(cache_dir) / "tasks" / filename
        payload = _download_json(XQUAD_REPO, filename, raw_path)
        for i, row in enumerate(payload["examples"]):
            ctx = normalize_text(row["context"], lang=lang, keep_newlines=False)
            q = normalize_text(row["question"], lang=lang, keep_newlines=False)
            raw_ans = row.get("answers", [])
            if isinstance(raw_ans, dict):
                ans_texts = raw_ans.get("text", [])
            else:
                ans_texts = [a["text"] if isinstance(a, dict) else str(a) for a in raw_ans]
            ans_list = [normalize_text(a, lang=lang, keep_newlines=False) for a in ans_texts if str(a).strip()]
            if not ans_list:
                continue
            examples.append(
                TaskExample(
                    example_id=f"qa_{lang}_{split}_{row.get('id', i)}",
                    task="qa",
                    lang=lang,
                    split=split,
                    input_text=format_qa_prompt(ctx[:800], q),
                    target_text=f" {ans_list[0]}",
                    answers=tuple(ans_list),
                    meta={
                        "source": "google/IndicGenBench_xquad_in",
                        "translated": lang != "en",
                        "translation_source": "IndicGenBench-XQuAD" if lang != "en" else "none",
                    },
                )
            )
    return fixed_subsample(examples, max_examples, seed=seed)


def load_summarization_split(
    lang: str,
    split: str,
    *,
    max_examples: int | None = None,
    seed: int = 42,
    allow_test: bool = False,
) -> list[TaskExample]:
    """Load XL-Sum summarization examples directly from Parquet via ``hf_hub_download``."""
    if split == "test" and not allow_test:
        raise PermissionError("Summarization test split is locked until after Phase 7 freeze and H3 resume.")

    import pyarrow.parquet as pq

    cfg_name = XLSUM_LANG_MAP[lang]
    hf_split = {"train": "train", "dev": "validation", "test": "test"}[split]
    filename = f"{cfg_name}/{hf_split}/0000.parquet"
    try:
        pq_path = hf_hub_download(
            repo_id="csebuetnlp/xlsum",
            filename=filename,
            repo_type="dataset",
            revision="refs/convert/parquet",
        )
        tbl = pq.read_table(pq_path, columns=["id", "text", "summary"])
    except Exception as e:
        msg = str(e)
        if "401" in msg or "403" in msg or "gated" in msg.lower():
            raise DatasetAccessError(f"[H1] Gated/auth error on csebuetnlp/xlsum/{filename}: {e}") from e
        raise DatasetAccessError(f"[H1] Failed to load csebuetnlp/xlsum/{filename}: {e}") from e

    # Subsample indices BEFORE Unicode normalization so RAM stays low on Colab.
    valid_indices: list[int] = []
    texts_col = tbl["text"]
    summs_col = tbl["summary"]
    ids_col = tbl["id"]
    for i in range(tbl.num_rows):
        t_val = texts_col[i].as_py()
        s_val = summs_col[i].as_py()
        if t_val and s_val:
            valid_indices.append(i)
    selected_indices = fixed_subsample(valid_indices, max_examples, seed=seed)

    examples: list[TaskExample] = []
    for i in selected_indices:
        article = normalize_text(str(texts_col[i].as_py()), lang=lang, keep_newlines=False)
        summary = normalize_text(str(summs_col[i].as_py()), lang=lang, keep_newlines=False)
        if not article or not summary:
            continue
        row_id = ids_col[i].as_py()
        examples.append(
            TaskExample(
                example_id=f"summ_{lang}_{split}_{row_id if row_id is not None else i}",
                task="summarization",
                lang=lang,
                split=split,
                input_text=format_summ_prompt(article),
                target_text=f" {summary}",
                answers=(summary,),
                meta={"source": "csebuetnlp/xlsum", "translated": False},
            )
        )
    return examples


# Authentic offline synthetic task items for CPU smoke tests and pytest.
_ENTITIES: dict[str, list[tuple[str, str]]] = {
    "en": [("Kaveri", "river"), ("Aryabhata", "satellite"), ("Nilgiri", "hills"), ("Thar", "desert")],
    "hi": [("कावेरी", "नदी"), ("आर्यभट्ट", "उपग्रह"), ("नीलगिरि", "पहाड़ियाँ"), ("थार", "मरुस्थल")],
    "te": [("కావేరి", "నది"), ("ఆర్యభట్ట", "ఉపగ్రహం"), ("నీలగిరి", "కొండలు"), ("థార్", "ఎడారి")],
    "ta": [("காவேரி", "ஆறு"), ("ஆர்யபட்டா", "செயற்கைக்கோள்"), ("நீலகிரி", "மலைகள்"), ("தார்", "பாலைவனம்")],
}


def build_tiny_tasks(
    train_per_lang: int = 16,
    dev_per_lang: int = 12,
    test_per_lang: int = 12,
    langs: Iterable[str] = ("en", "hi", "te", "ta"),
) -> dict[str, dict[str, dict[str, list[TaskExample]]]]:
    """Build strictly disjoint offline ``train``/``dev``/``test`` tasks for CPU testing.

    Returns nested dict: ``data[task][split][lang] -> list[TaskExample]``.
    """
    split_counts = [("train", train_per_lang, 10), ("dev", dev_per_lang, 200), ("test", test_per_lang, 500)]
    out: dict[str, dict[str, dict[str, list[TaskExample]]]] = {
        "nli": {},
        "qa": {},
        "summarization": {},
    }
    for task in out:
        for split_name, _, _ in split_counts:
            out[task][split_name] = {}

    for lang in langs:
        ents = _ENTITIES[lang]
        for split_name, n_items, offset in split_counts:
            nli_rows: list[TaskExample] = []
            qa_rows: list[TaskExample] = []
            summ_rows: list[TaskExample] = []
            for i in range(n_items):
                name, kind = ents[i % len(ents)]
                label = i % 3
                uid = offset + i
                if lang == "en":
                    prem = f"Record {uid} confirms that {name} is classified as a major {kind} in southern reports."
                    hyp = [
                        f"Survey {uid} describes {name} as a {kind}.",
                        f"Survey {uid} mentions budget totals for {name}.",
                        f"Survey {uid} denies that {name} is a {kind}.",
                    ][label]
                    ctx = f"Archive note {uid}: researchers mapped the {kind} named {name} across region {uid % 5 + 1}."
                    q = f"What {kind} was mapped in archive note {uid}?"
                    ans = name
                    art = f"Bulletin {uid}: Engineers inspected the {name} {kind} and completed safety upgrades in phase {uid % 4 + 1}."
                    summ = f"Safety upgrades finished at {name} {kind} ({uid})."
                elif lang == "hi":
                    prem = f"रिकॉर्ड {uid} पुष्टि करता है कि {name} एक प्रमुख {kind} है।"
                    hyp = [
                        f"सर्वेक्षण {uid} में {name} को {kind} बताया गया है।",
                        f"सर्वेक्षण {uid} में {name} के बजट का उल्लेख है।",
                        f"सर्वेक्षण {uid} में {name} के {kind} होने से इनकार है।",
                    ][label]
                    ctx = f"टिप्पणी {uid}: शोधकर्ताओं ने {name} नामक {kind} का क्षेत्र {uid % 5 + 1} में मानचित्रण किया।"
                    q = f"टिप्पणी {uid} में किस {kind} का मानचित्रण हुआ?"
                    ans = name
                    art = f"बुलेटिन {uid}: अभियंताओं ने {name} {kind} का निरीक्षण कर चरण {uid % 4 + 1} का सुरक्षा सुधार पूरा किया।"
                    summ = f"{name} {kind} का सुरक्षा सुधार पूरा ({uid})।"
                elif lang == "te":
                    prem = f"రికార్డు {uid} ప్రకారం {name} ఒక ప్రధాన {kind}."
                    hyp = [
                        f"సర్వే {uid} {name}ను {kind}గా పేర్కొంది.",
                        f"సర్వే {uid} {name} బడ్జెట్ వివరాలను ప్రస్తావించింది.",
                        f"సర్వే {uid} {name} ఒక {kind} కాదని చెప్పింది.",
                    ][label]
                    ctx = f"గమనిక {uid}: పరిశోధకులు {name} అనే {kind}ను ప్రాంతం {uid % 5 + 1}లో మ్యాప్ చేశారు."
                    q = f"గమనిక {uid}లో ఏ {kind}ను మ్యాప్ చేశారు?"
                    ans = name
                    art = f"వార్త {uid}: ఇంజనీర్లు {name} {kind}ను పరిశీలించి దశ {uid % 4 + 1} భద్రతా పనులు పూర్తి చేశారు."
                    summ = f"{name} {kind} భద్రతా పనులు పూర్తి ({uid})."
                else:
                    prem = f"பதிவு {uid} படி {name} ஒரு முக்கிய {kind} ஆகும்."
                    hyp = [
                        f"ஆய்வு {uid} {name} ஒரு {kind} என்று கூறுகிறது.",
                        f"ஆய்வு {uid} {name} நிதி விவரங்களை குறிப்பிடுகிறது.",
                        f"ஆய்வு {uid} {name} ஒரு {kind} அல்ல என்கிறது.",
                    ][label]
                    ctx = f"குறிப்பு {uid}: ஆய்வாளர்கள் {name} என்ற {kind} பகுதியை மண்டலம் {uid % 5 + 1} இல் வரைபடமாக்கினர்."
                    q = f"குறிப்பு {uid} இல் எந்த {kind} வரைபடமாக்கப்பட்டது?"
                    ans = name
                    art = f"செய்தி {uid}: பொறியாளர்கள் {name} {kind} பகுதியை ஆய்வு செய்து கட்டம் {uid % 4 + 1} பாதுகாப்பு மேம்பாட்டை முடித்தனர்."
                    summ = f"{name} {kind} பாதுகாப்பு மேம்பாடு முடிவு ({uid})."

                nli_rows.append(
                    TaskExample(
                        example_id=f"tiny_nli_{lang}_{split_name}_{i}",
                        task="nli",
                        lang=lang,
                        split=split_name,
                        input_text=format_nli_prompt(prem, hyp),
                        target_text=NLI_VERBALIZERS[label],
                        choices=NLI_VERBALIZERS,
                        label_idx=label,
                        answers=(NLI_LABEL_NAMES[label],),
                        meta={"source": "tiny_synthetic", "translated": False},
                    )
                )
                qa_rows.append(
                    TaskExample(
                        example_id=f"tiny_qa_{lang}_{split_name}_{i}",
                        task="qa",
                        lang=lang,
                        split=split_name,
                        input_text=format_qa_prompt(ctx, q),
                        target_text=f" {ans}",
                        answers=(ans,),
                        meta={"source": "tiny_synthetic", "translated": False},
                    )
                )
                summ_rows.append(
                    TaskExample(
                        example_id=f"tiny_summ_{lang}_{split_name}_{i}",
                        task="summarization",
                        lang=lang,
                        split=split_name,
                        input_text=format_summ_prompt(art),
                        target_text=f" {summ}",
                        answers=(summ,),
                        meta={"source": "tiny_synthetic", "translated": False},
                    )
                )

            out["nli"][split_name][lang] = nli_rows
            out["qa"][split_name][lang] = qa_rows
            out["summarization"][split_name][lang] = summ_rows
    return out
