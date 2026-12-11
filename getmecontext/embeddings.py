"""Embeddings.

Asymmetric Gemini embeddings: documents and queries are embedded with different
task types, which improves retrieval without a second model or a second index.

The free tier meters embeddings at ~100 *texts* per minute, so a library of a
few hundred chunks cannot be embedded in a single burst. Rather than fail the
ingest, the embedder honours the retry delay the API returns.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Callable, TypeVar

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from getmecontext.config import Settings, get_settings

__all__ = ["GeminiEmbeddings", "get_embeddings"]

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: Longest wait we will accept from a retry hint; longer means "give up now".
MAX_RETRY_DELAY_S = 65.0
#: Wait used when a rate-limit error carries no delay hint.
DEFAULT_RETRY_DELAY_S = 20.0

_DELAY_PATTERNS = (
    re.compile(r"retry(?:Delay)?[\"']?\s*[:=]\s*[\"']?(\d+(?:\.\d+)?)s", re.IGNORECASE),
    re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE),
)


def retry_delay(exc: BaseException) -> float | None:
    """Seconds to wait before retrying, or ``None`` if the error is not a 429.

    Gemini reports the wait in two shapes: ``"retryDelay": "42s"`` inside the
    error details, and human prose like ``Please retry in 42.4s``.
    """
    text = str(exc)
    exhausted = "429" in text or "RESOURCE_EXHAUSTED" in text
    if not exhausted:
        return None
    for pattern in _DELAY_PATTERNS:
        match = pattern.search(text)
        if match:
            delay = float(match.group(1)) + 1.0
            return min(delay, MAX_RETRY_DELAY_S + 5.0)
    return DEFAULT_RETRY_DELAY_S


class GeminiEmbeddings(Embeddings):
    """Routes document calls to ``retrieval_document`` and queries to ``retrieval_query``.

    Chroma accepts only a single embedding function, so the routing lives here.
    """

    def __init__(
        self,
        model: str,
        document_embeddings: Embeddings | None = None,
        query_embeddings: Embeddings | None = None,
        *,
        max_retries: int = 4,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._document = document_embeddings or GoogleGenerativeAIEmbeddings(
            model=model, task_type="retrieval_document"
        )
        self._query = query_embeddings or GoogleGenerativeAIEmbeddings(
            model=model, task_type="retrieval_query"
        )
        self._max_retries = max_retries
        self._sleep = sleep

    def _with_retry(self, call: Callable[[], T]) -> T:
        for attempt in range(self._max_retries + 1):
            try:
                return call()
            except Exception as exc:  # noqa: BLE001 - decide by inspection
                delay = retry_delay(exc)
                if delay is None or attempt == self._max_retries:
                    raise
                logger.warning(
                    "Embedding rate limit hit; waiting %.1fs (attempt %d/%d)",
                    delay,
                    attempt + 1,
                    self._max_retries,
                )
                self._sleep(delay)
        raise AssertionError("unreachable")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._with_retry(lambda: self._document.embed_documents(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._with_retry(lambda: self._query.embed_query(text))


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    """Initialise the Gemini embedding model."""
    settings = settings or get_settings()
    return GeminiEmbeddings(settings.embedding_model)
