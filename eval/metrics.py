"""Pure metric functions for the evaluation harness.

Kept free of I/O and provider calls so they can be unit-tested directly, and so
the same functions serve the retrieval suite and the generation suite.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "PageRef",
    "RetrievalRow",
    "AnswerRow",
    "normalise_text",
    "unique_pages",
    "first_relevant_rank",
    "summarize_retrieval",
    "citation_report",
    "summarize_answers",
    "percentile",
]

#: A citation target: (document name, 1-based page number).
PageRef = tuple[str, int]


def unique_pages(pages: Iterable[PageRef]) -> list[PageRef]:
    """De-duplicate retrieved pages while preserving rank order.

    Several chunks usually come from the same page, so page-level metrics must
    not count the same page twice.
    """
    seen: set[PageRef] = set()
    ordered: list[PageRef] = []
    for page in pages:
        if page not in seen:
            seen.add(page)
            ordered.append(page)
    return ordered


def first_relevant_rank(found: Sequence[PageRef], expected: PageRef) -> int | None:
    """1-based rank of the first correct page, or ``None`` when it is absent."""
    for position, page in enumerate(unique_pages(found), start=1):
        if page == expected:
            return position
    return None


@dataclass
class RetrievalRow:
    """One question's retrieval outcome."""

    id: str
    question: str
    expected: PageRef
    found: list[PageRef]
    rank: int | None

    @property
    def hit(self) -> bool:
        return self.rank is not None


@dataclass
class AnswerRow:
    """One question's generation outcome."""

    id: str
    question: str
    answerable: bool
    answer: str
    refused: bool
    citations: list[PageRef]
    expected: PageRef | None = None
    fact: str | None = None
    latency_s: float = 0.0
    invalid_citations: list[int] = field(default_factory=list)

    @property
    def refusal_correct(self) -> bool:
        """A refusal is correct only for unanswerable questions."""
        return self.refused == (not self.answerable)

    @property
    def fact_present(self) -> bool | None:
        """Whether the expected key fact appears in the answer (None if n/a)."""
        if not self.fact:
            return None
        return normalise_text(self.fact) in normalise_text(self.answer)

    @property
    def cited_expected_page(self) -> bool | None:
        """Whether the answer cited the page that actually contains the fact."""
        if self.expected is None or self.refused:
            return None
        return self.expected in self.citations


def summarize_retrieval(rows: Sequence[RetrievalRow], k: int) -> dict:
    """Aggregate retrieval rows into recall@k, MRR, and rank-1 accuracy."""
    total = len(rows)
    if total == 0:
        return {"questions": 0, "k": k, "recall_at_k": 0.0, "mrr": 0.0, "hit_at_1": 0.0}

    hits = sum(1 for row in rows if row.hit)
    reciprocal = sum(1.0 / row.rank for row in rows if row.rank)
    rank_one = sum(1 for row in rows if row.rank == 1)
    return {
        "questions": total,
        "k": k,
        "hits": hits,
        "recall_at_k": round(hits / total, 4),
        "mrr": round(reciprocal / total, 4),
        "hit_at_1": round(rank_one / total, 4),
        "misses": [row.id for row in rows if not row.hit],
    }


def citation_report(answer: str, source_indexes: Iterable[int]) -> dict:
    """Check that every ``[n]`` in the answer resolves to a real source.

    A dangling citation is worse than no citation: it looks precise while
    pointing at nothing.
    """
    import re

    available = set(source_indexes)
    cited = sorted({int(match) for match in re.findall(r"\[(\d+)\]", answer or "")})
    invalid = [index for index in cited if index not in available]
    return {"cited": cited, "invalid": invalid, "valid": not invalid}


def summarize_answers(rows: Sequence[AnswerRow]) -> dict:
    """Aggregate answer rows into the accuracy numbers worth quoting."""
    total = len(rows)
    if total == 0:
        return {"questions": 0}

    answerable = [row for row in rows if row.answerable]
    unanswerable = [row for row in rows if not row.answerable]

    def rate(numerator: int, denominator: int) -> float:
        return round(numerator / denominator, 4) if denominator else 0.0

    with_citations = [row for row in answerable if not row.refused]
    return {
        "questions": total,
        "refusal_accuracy": rate(sum(row.refusal_correct for row in rows), total),
        "false_refusals": [row.id for row in answerable if row.refused],
        "false_answers": [row.id for row in unanswerable if not row.refused],
        "fact_recall": rate(sum(bool(row.fact_present) for row in with_citations), len(with_citations)),
        "cited_expected_page": rate(
            sum(bool(row.cited_expected_page) for row in with_citations), len(with_citations)
        ),
        "invalid_citations": {row.id: row.invalid_citations for row in rows if row.invalid_citations},
        "latency_p50_s": percentile([row.latency_s for row in rows], 50),
        "latency_p95_s": percentile([row.latency_s for row in rows], 95),
    }


def normalise_text(text: str) -> str:
    """Fold away formatting differences that are not factual differences.

    The first version of this metric compared raw substrings, so a correct
    answer saying "a 24-hour block" scored as a miss against the fact
    "24 hour block". Hyphenation and punctuation are presentation, not
    content, so they are removed before comparison.
    """
    lowered = (text or "").lower()
    # Treat hyphens, slashes, and underscores as word separators.
    separated = "".join(
        " " if character in "-_/" else character for character in lowered
    )
    cleaned = "".join(
        character if character.isalnum() or character == "." else " "
        for character in separated
    )
    return " ".join(cleaned.split())


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile; returns 0.0 for an empty sample."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    position = (len(ordered) - 1) * (p / 100.0)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 3)
