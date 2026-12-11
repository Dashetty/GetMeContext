"""Embeddings.

Asymmetric Gemini embeddings: documents and queries are embedded with different
task types, which improves retrieval without a second model or a second index.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from getmecontext.config import Settings, get_settings

__all__ = ["GeminiEmbeddings", "get_embeddings"]


class GeminiEmbeddings(Embeddings):
    """Routes document calls to ``retrieval_document`` and queries to ``retrieval_query``.

    Chroma accepts only a single embedding function, so the routing lives here.
    """

    def __init__(
        self,
        model: str,
        document_embeddings: Embeddings | None = None,
        query_embeddings: Embeddings | None = None,
    ):
        self._document = document_embeddings or GoogleGenerativeAIEmbeddings(
            model=model, task_type="retrieval_document"
        )
        self._query = query_embeddings or GoogleGenerativeAIEmbeddings(
            model=model, task_type="retrieval_query"
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._document.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._query.embed_query(text)


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    """Initialise the Gemini embedding model."""
    settings = settings or get_settings()
    return GeminiEmbeddings(settings.embedding_model)
