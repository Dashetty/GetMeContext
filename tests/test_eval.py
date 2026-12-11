"""Tests for the evaluation harness.

The metric functions are pure, so they are tested directly against
hand-computed values. The retrieval suite is exercised end-to-end on the real
corpus fixtures with a deterministic embedder, which keeps the harness honest
without an API key or a network call in CI.
"""

from __future__ import annotations

import pathlib

import pytest

from eval.metrics import (
    AnswerRow,
    RetrievalRow,
    citation_report,
    first_relevant_rank,
    normalise_text,
    percentile,
    summarize_answers,
    summarize_retrieval,
    unique_pages,
)
from eval.runner import HashEmbeddings, build_library, load_golden, run_retrieval

GOLDEN = pathlib.Path(__file__).resolve().parents[1] / "eval" / "golden.json"


# ── page ranking ─────────────────────────────────────────────────────
def test_unique_pages_keeps_first_occurrence_order():
    found = [("a.pdf", 2), ("a.pdf", 2), ("b.pdf", 1), ("a.pdf", 2)]
    assert unique_pages(found) == [("a.pdf", 2), ("b.pdf", 1)]


def test_first_relevant_rank_is_one_based():
    found = [("a.pdf", 1), ("a.pdf", 2)]
    assert first_relevant_rank(found, ("a.pdf", 2)) == 2


def test_first_relevant_rank_ignores_repeated_pages():
    """Duplicate chunks from an earlier page must not inflate the rank."""
    found = [("a.pdf", 1), ("a.pdf", 1), ("a.pdf", 1), ("a.pdf", 2)]
    assert first_relevant_rank(found, ("a.pdf", 2)) == 2


def test_first_relevant_rank_absent_returns_none():
    assert first_relevant_rank([("a.pdf", 1)], ("b.pdf", 9)) is None


def test_summarize_retrieval_computes_recall_and_mrr():
    rows = [
        RetrievalRow("q1", "?", ("a.pdf", 1), [("a.pdf", 1)], 1),
        RetrievalRow("q2", "?", ("a.pdf", 2), [("b.pdf", 1), ("a.pdf", 2)], 2),
        RetrievalRow("q3", "?", ("a.pdf", 3), [("b.pdf", 1)], None),
    ]
    summary = summarize_retrieval(rows, k=5)
    assert summary["questions"] == 3
    assert summary["recall_at_k"] == pytest.approx(0.6667, abs=1e-4)
    assert summary["mrr"] == pytest.approx(0.5, abs=1e-4)  # (1 + 1/2 + 0) / 3
    assert summary["hit_at_1"] == pytest.approx(0.3333, abs=1e-4)
    assert summary["misses"] == ["q3"]


def test_summarize_retrieval_handles_empty_input():
    assert summarize_retrieval([], k=5)["recall_at_k"] == 0.0


# ── citations ────────────────────────────────────────────────────────
def test_citation_report_accepts_known_indexes():
    report = citation_report("Answer [1] and [3].", [1, 2, 3])
    assert report == {"cited": [1, 3], "invalid": [], "valid": True}


def test_citation_report_flags_dangling_index():
    report = citation_report("Answer [2].", [1])
    assert report["invalid"] == [2]
    assert report["valid"] is False


def test_citation_report_with_no_citations_is_valid():
    assert citation_report("No sources used.", [1])["valid"] is True


# ── answer metrics ───────────────────────────────────────────────────
def _answer(**overrides):
    defaults = dict(
        id="q",
        question="?",
        answerable=True,
        answer="24 days [1].",
        refused=False,
        citations=[("a.pdf", 2)],
        expected=("a.pdf", 2),
        fact="24 days",
    )
    defaults.update(overrides)
    return AnswerRow(**defaults)


def test_normalise_text_folds_hyphenation_and_case():
    assert normalise_text("a 24-hour block") == normalise_text("A 24 Hour Block")


def test_fact_present_tolerates_hyphenation():
    row = _answer(answer="Results in a 24-hour block [1].", fact="24 hour block")
    assert row.fact_present is True


def test_fact_present_detects_genuine_miss():
    row = _answer(answer="Results in a permanent ban [1].", fact="24 hour block")
    assert row.fact_present is False


def test_fact_present_is_none_without_a_fact():
    assert _answer(fact=None).fact_present is None


def test_refusal_is_only_correct_for_unanswerable_questions():
    assert _answer(answerable=False, refused=True).refusal_correct is True
    assert _answer(answerable=False, refused=False).refusal_correct is False
    assert _answer(answerable=True, refused=True).refusal_correct is False
    assert _answer(answerable=True, refused=False).refusal_correct is True


def test_cited_expected_page_requires_a_real_citation():
    assert _answer().cited_expected_page is True
    assert _answer(citations=[("a.pdf", 5)]).cited_expected_page is False


def test_cited_expected_page_is_not_applicable_for_refusals():
    row = _answer(answerable=False, refused=True)
    assert row.cited_expected_page is None


def test_summarize_answers_separates_false_refusals_from_false_answers():
    rows = [
        _answer(id="good", answerable=True, refused=False),
        _answer(id="timid", answerable=True, refused=True),
        _answer(id="correct-refusal", answerable=False, refused=True),
        _answer(id="overconfident", answerable=False, refused=False),
    ]
    summary = summarize_answers(rows)
    assert summary["refusal_accuracy"] == 0.5
    assert summary["false_refusals"] == ["timid"]
    assert summary["false_answers"] == ["overconfident"]


def test_summarize_answers_reports_dangling_citations():
    rows = [_answer(invalid_citations=[4])]
    assert summarize_answers(rows)["invalid_citations"] == {"q": [4]}


# ── percentile ───────────────────────────────────────────────────────
def test_percentile_of_single_value():
    assert percentile([2.5], 50) == 2.5


def test_percentile_median_uses_interpolation():
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5


def test_percentile_of_empty_sample_is_zero():
    assert percentile([], 95) == 0.0


# ── end to end on the fixture corpus ─────────────────────────────────
def test_retrieval_suite_runs_on_real_pdfs(tmp_path):
    """The harness must work on the committed fixtures, not just on mocks.

    Uses the deterministic hash embedder so CI needs no model download, and
    asserts only that the machinery behaves — semantic quality is measured by
    the ``local`` and ``gemini`` embedders, not this one.
    """
    golden = load_golden(GOLDEN)
    library, _names = build_library(golden, HashEmbeddings(), tmp_path)

    assert library.count_chunks() > 0
    documents = {document.name: document for document in library.documents()}
    assert set(documents) == set(golden["corpus"])
    for name in golden["corpus"]:
        assert documents[name].pages == 8

    rows = run_retrieval(library, golden, k=golden["top_k"])
    assert len(rows) == sum(1 for item in golden["questions"] if item["answerable"])
    assert any(row.hit for row in rows)
    for row in rows:
        assert len(row.found) > 0


def test_golden_expectations_point_at_real_pages(tmp_path):
    """Every expected page must exist, or the golden set is lying."""
    golden = load_golden(GOLDEN)
    library, _names = build_library(golden, HashEmbeddings(), tmp_path)
    for item in golden["questions"]:
        expect = item.get("expect")
        if not expect:
            assert not item["answerable"], f"{item['id']} is answerable but has no expect"
            continue
        text = library.read_page(expect["document"], int(expect["page"]))
        assert expect["fact"].lower() in text.lower(), (
            f"{item['id']}: fact {expect['fact']!r} is not on page {expect['page']} "
            f"of {expect['document']}"
        )
