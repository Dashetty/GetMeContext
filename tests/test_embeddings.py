"""Tests for the asymmetric embedder and its rate-limit handling.

The free tier meters embeddings per text, so ingesting a few hundred chunks
hits 429 partway through. These tests pin the behaviour that keeps a large
ingest from dying: parse the delay the API gives us, wait, retry, and give up
cleanly on errors that waiting cannot fix.
"""

from __future__ import annotations

import pytest
from langchain_core.embeddings import Embeddings

from getmecontext.embeddings import GeminiEmbeddings, retry_delay


class StubEmbeddings(Embeddings):
    """Records calls and fails on demand."""

    def __init__(self, failures: int = 0, error: Exception | None = None):
        self.failures = failures
        self.error = error or RuntimeError("boom")
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        if self.failures > 0:
            self.failures -= 1
            raise self.error
        return [[float(len(text))] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        if self.failures > 0:
            self.failures -= 1
            raise self.error
        return [float(len(text))]


QUOTA_ERROR = RuntimeError(
    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: "
    "embed_content_free_tier_requests, limit: 100 ... Please retry in 42.409655616s."
)


def make(failures: int = 0, error: Exception | None = None):
    stub = StubEmbeddings(failures=failures, error=error)
    waits: list[float] = []
    embedder = GeminiEmbeddings(
        "models/gemini-embedding-001",
        document_embeddings=stub,
        query_embeddings=stub,
        sleep=waits.append,
    )
    return embedder, stub, waits


# ── delay parsing ────────────────────────────────────────────────────
def test_parses_prose_retry_delay():
    assert retry_delay(QUOTA_ERROR) == pytest.approx(43.4, abs=0.01)


def test_parses_structured_retry_delay():
    error = RuntimeError('{"retryDelay": "42s", "status": "RESOURCE_EXHAUSTED"}')
    assert retry_delay(error) == 43.0


def test_rate_limit_without_hint_uses_default():
    assert retry_delay(RuntimeError("429 Too Many Requests")) == 20.0


def test_other_errors_are_not_retried():
    assert retry_delay(RuntimeError("400 invalid model name")) is None


def test_delay_is_capped_so_we_do_not_hang_all_day():
    assert retry_delay(RuntimeError("429 retry in 600s")) <= 70.0


# ── retry behaviour ──────────────────────────────────────────────────
def test_retries_documents_after_a_rate_limit():
    embedder, stub, waits = make(failures=1, error=QUOTA_ERROR)
    vectors = embedder.embed_documents(["hello", "world"])

    assert vectors == [[5.0], [5.0]]
    assert len(stub.document_calls) == 2
    assert len(waits) == 1 and waits[0] > 40


def test_retries_queries_after_a_rate_limit():
    embedder, stub, waits = make(failures=1, error=QUOTA_ERROR)
    assert embedder.embed_query("hi") == [2.0]
    assert len(waits) == 1


def test_gives_up_after_max_retries():
    embedder, stub, waits = make(failures=99, error=QUOTA_ERROR)
    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
        embedder.embed_documents(["hello"])
    assert len(stub.document_calls) == 5  # initial attempt + 4 retries
    assert len(waits) == 4


def test_does_not_retry_a_non_retryable_error():
    embedder, stub, waits = make(failures=99, error=RuntimeError("400 bad request"))
    with pytest.raises(RuntimeError, match="400"):
        embedder.embed_documents(["hello"])
    assert len(stub.document_calls) == 1
    assert waits == []
