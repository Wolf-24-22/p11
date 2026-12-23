"""Offline unit tests for eval.tasks_eval."""

from __future__ import annotations

from data.tasks import build_tiny_tasks
from eval.tasks_eval import (
    compute_chrf_pp,
    compute_rouge_l,
    evaluate_nli,
    evaluate_qa,
    evaluate_summarization,
)
from tokenizer.embed_init import build_tiny_gpt2_model
from tokenizer.train_bpe import build_tiny_base_tokenizer


def test_chrf_pp_and_rouge_l_properties() -> None:
    hi_ref = "कावेरी नदी का सुरक्षा सुधार पूरा हुआ।"
    hi_partial = "कावेरी नदी सुरक्षा सुधार हुआ।"
    hi_wrong = "completely unrelated ascii text"
    assert compute_chrf_pp(hi_ref, hi_ref, lang="hi") > 99.9
    assert compute_chrf_pp(hi_partial, hi_ref, lang="hi") > compute_chrf_pp(hi_wrong, hi_ref, lang="hi")
    assert compute_rouge_l(hi_ref, hi_ref, lang="hi") > 99.9
    assert compute_rouge_l(hi_partial, hi_ref, lang="hi") > compute_rouge_l(hi_wrong, hi_ref, lang="hi")


def test_eval_nli_qa_summ_on_tiny_model() -> None:
    tok = build_tiny_base_tokenizer()
    model = build_tiny_gpt2_model(vocab_size=290, seed=42)
    tasks = build_tiny_tasks(train_per_lang=4, dev_per_lang=4, test_per_lang=4)

    nli = evaluate_nli(model, tok, tasks["nli"]["dev"]["hi"], max_seq_len=96, device="cpu")
    assert 0.0 <= nli["accuracy"] <= 1.0
    assert len(nli["per_example_scores"]) == 4

    qa = evaluate_qa(model, tok, tasks["qa"]["dev"]["te"], max_new_tokens=6, max_seq_len=96, device="cpu")
    assert 0.0 <= qa["f1"] <= 1.0
    assert len(qa["per_example_scores"]) == 4

    summ = evaluate_summarization(model, tok, tasks["summarization"]["dev"]["ta"], max_new_tokens=6, max_seq_len=96, device="cpu")
    assert 0.0 <= summ["chrf_pp"] <= 100.0
    assert 0.0 <= summ["rouge_l"] <= 100.0
    assert len(summ["predictions"]) == 4
