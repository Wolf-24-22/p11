"""Offline Streamlit demo comparing original vs fertility-aligned extended tokenizers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from tokenizers import Tokenizer

from data.normalize import split_words
from tokenizer.extend import reconstruct_extended_tokenizer
from tokenizer.train_bpe import build_tiny_base_tokenizer_json

st.set_page_config(
    page_title="Indic subword fertility & adapter merging demo",
    layout="wide",
)

EXAMPLE_SENTENCES: dict[str, str] = {
    "hi": "वैज्ञानिकों ने स्थानीय स्कूलों के लिए कम लागत वाले सौर ऊर्जा उपकरणों का सफलतापूर्वक परीक्षण किया।",
    "te": "శాస్త్రవేత్తలు స్థానిక పాఠశాలల కోసం తక్కువ ఖర్చుతో కూడిన సౌర శక్తి పరికరాలను విజయవంతంగా పరీక్షించారు.",
    "ta": "விஞ்ஞானிகள் உள்ளூர் பள்ளிகளுக்காக குறைந்த செலவு சூரிய ஆற்றல் கருவிகளை வெற்றிகரமாக சோதித்தனர்.",
    "en": "Scientists successfully tested low-cost solar energy devices for local schools.",
}


@st.cache_resource
def load_tokenizer_pair() -> tuple[Tokenizer, Tokenizer, str, dict[str, Any]]:
    """Load cached Qwen2.5-0.5B + Phase 2 extended tokenizer offline (or tiny fallback)."""
    qwen_path = Path("data_cache/tokenizers/qwen2_5_0_5b_tokenizer.json")
    real_patch = Path("results/phase2_intrinsic/selected_extension_patch.json")
    if qwen_path.exists() and real_patch.exists():
        base_json = json.loads(qwen_path.read_text(encoding="utf-8"))
        base_tok = Tokenizer.from_str(json.dumps(base_json))
        ext_tok, _, _, patch = reconstruct_extended_tokenizer(base_json, real_patch)
        return base_tok, ext_tok, "Qwen/Qwen2.5-0.5B (cached offline)", patch

    base_json = build_tiny_base_tokenizer_json()
    base_tok = Tokenizer.from_str(json.dumps(base_json))
    smoke_patch = Path("results_smoke/phase2_intrinsic/selected_extension_patch.json")
    if smoke_patch.exists():
        ext_tok, _, _, patch = reconstruct_extended_tokenizer(base_json, smoke_patch)
        return base_tok, ext_tok, "Offline tiny BPE fallback (SMOKE - NOT RESULTS)", patch
    return base_tok, base_tok, "Offline tiny BPE baseline only", {"allocation_rule": "none", "actual_added_tokens": 0}


@st.cache_data
def load_csv_if_exists(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return pd.read_csv(p, comment="#")


def tokenize_preview(tok: Tokenizer, text: str, lang: str) -> tuple[list[str], int, float, float]:
    enc = tok.encode(text, add_special_tokens=False)
    words = split_words(text, lang=lang)
    n_tok = len(enc.ids)
    n_word = max(len(words), 1)
    n_chars = len(text)
    pieces: list[str] = []
    for tid in enc.ids:
        piece = tok.decode([tid], skip_special_tokens=False)
        pieces.append(piece if piece else f"[{tid}]")
    return pieces, n_tok, n_tok / n_word, (n_chars / max(n_tok, 1))


st.title("Subword fertility alignment and pivot-guided adapter merging")
st.caption("Offline comparison of original vs. fertility-balanced extended tokenization for Hindi, Telugu, and Tamil.")

base_tok, ext_tok, tok_source, patch_info = load_tokenizer_pair()
st.info(
    f"Loaded tokenizer pair: {tok_source} | Rule: {patch_info.get('allocation_rule', 'n/a')} "
    f"| Added tokens: {patch_info.get('actual_added_tokens', 0)}",
    title="Offline tokenizer status",
)

lang_choice = st.segmented_control(
    "Select language",
    options=["hi", "te", "ta", "en"],
    default="te",
    format_func=lambda x: {"hi": "Hindi (hi)", "te": "Telugu (te)", "ta": "Tamil (ta)", "en": "English (en)"}[x],
)
selected_lang = lang_choice or "te"

user_text = st.text_area(
    "Input sentence to tokenize side by side",
    value=EXAMPLE_SENTENCES[selected_lang],
    height=90,
)

if user_text.strip():
    orig_pieces, orig_n, orig_fert, orig_cpt = tokenize_preview(base_tok, user_text.strip(), selected_lang)
    ext_pieces, ext_n, ext_fert, ext_cpt = tokenize_preview(ext_tok, user_text.strip(), selected_lang)
    reduction_pct = (1.0 - (ext_n / max(orig_n, 1))) * 100.0
    ctx_mult = ext_cpt / max(orig_cpt, 1e-9)

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Original tokens", orig_n)
    col_m2.metric("Extended tokens", ext_n, delta=f"{-reduction_pct:.1f}% tokens")
    col_m3.metric("Fertility (orig → ext)", f"{orig_fert:.2f} → {ext_fert:.2f}")
    col_m4.metric("Effective context multiplier", f"{ctx_mult:.2f}x")

    left, right = st.columns(2)
    with left:
        st.subheader("Original tokenizer pieces")
        st.code(" | ".join(orig_pieces), language=None)
    with right:
        st.subheader("Extended tokenizer pieces")
        st.code(" | ".join(ext_pieces), language=None)

st.divider()
st.header("Phase 2 dev fertility curves (from results/)")
curve_df = load_csv_if_exists("results/phase2_intrinsic/fertility_curve_dev.csv")
if curve_df is not None and not curve_df.empty:
    tune_df = curve_df[curve_df["split"] == "dev_tune"].copy()
    plot_lang = selected_lang if selected_lang in {"hi", "te", "ta"} else "te"
    col_name = f"{plot_lang}_fertility"
    wide_df = tune_df[tune_df["strategy"] != "baseline"].pivot(
        index="extension_size", columns="strategy", values=col_name
    ).reset_index()
    wide_df["extension_size"] = wide_df["extension_size"].astype(str)
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": wide_df},
            "xAxis": {"type": "category", "name": "Added tokens"},
            "yAxis": {"type": "value", "name": "Fertility (tokens/word)"},
            "series": [
                {"type": "line", "name": c, "encode": {"x": "extension_size", "y": c}}
                for c in wide_df.columns[1:]
            ],
        },
        alt=f"{plot_lang.upper()} fertility across extension budgets and allocation strategies on FLORES dev_tune",
    )
    st.dataframe(
        tune_df[["strategy", "extension_size", "en_fertility", "hi_fertility", "te_fertility", "ta_fertility", "max_parity_ratio"]],
        alt="Phase 2 dev_tune fertility and parity summary across strategies",
    )
else:
    st.warning("No real Phase 2 results found in results/phase2_intrinsic/fertility_curve_dev.csv yet.")

st.divider()
st.header("Cached system outputs and factorial comparison")
fact_df = load_csv_if_exists("results/dev/tables/table_factorial_main.csv")
fail_df = load_csv_if_exists("results/dev/tables/table_failure_samples.csv")
if fact_df is not None:
    st.dataframe(fact_df, alt="Stage A dev 2x7 factorial evaluation results table")
else:
    st.info(
        "Stage A GPU DEV evaluation outputs are not ingested yet. "
        "Run notebooks/stageA_colab.ipynb on a free T4 GPU and ingest stageA_bundle.tar.gz to populate this panel.",
        title="Waiting for Stage A results",
    )
if fail_df is not None and not fail_df.empty:
    st.subheader("Sample system outputs (cached)")
    st.dataframe(fail_df, alt="Cached low-scoring summarization sample outputs for error inspection")
