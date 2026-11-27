"""Vector store management.

Pipeline: split documents into overlapping chunks → embed with Gemini →
store in a session-scoped ChromaDB index.

The index lives in memory rather than on disk on purpose:

- the app rebuilds the index whenever the uploaded PDF set changes, so there
  is nothing to persist between uploads;
- every build uses a uniquely named collection, so concurrent visitors can
  never read or overwrite each other's documents (Chroma reuses one shared
  in-memory system across ephemeral clients, so the collection name is what
  actually isolates each index);
- keeping SQLite off the filesystem avoids file-lock failures on network or
  NTFS mounts and on ephemeral cloud filesystems.
"""

from __future__ import annotations

import uuid
from typing import List, Optional, Tuple

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.config import Settings, get_settings


class GeminiEmbeddings(Embeddings):
    """Asymmetric Gemini embeddings.

    Gemini optimises retrieval when documents and queries use different task
    types. Chroma only accepts a single embedding function, so this wrapper
    routes each call to the matching task type.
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


def split_documents(
    documents: List[Document],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Document]:
    """Split documents into overlapping chunks, preserving page metadata."""
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def delete_collection(collection_name: Optional[str]) -> None:
    """Remove an in-memory collection, ignoring missing/already-closed ones."""
    if not collection_name:
        return
    try:
        chromadb.EphemeralClient().delete_collection(name=collection_name)
    except Exception:  # noqa: BLE001 - cleanup must never break the app
        pass


def build_vector_store(
    documents: List[Document],
    collection_name: Optional[str] = None,
    replace_collection: Optional[str] = None,
) -> Tuple[Chroma, List[Document], str]:
    """Chunk, embed, and index documents in an in-memory Chroma collection.

    Every call creates a uniquely named collection. This is essential because
    Chroma's ephemeral clients share one system: a fixed name would let one
    session's upload collide with another's.

    Returns:
        ``(vector_store, chunks, collection_name)``. The caller keeps the name
        so it can delete the collection when the index is replaced or reset.
    """
    settings = get_settings()
    if not documents:
        raise ValueError("No documents to index.")

    chunks = split_documents(documents)
    if not chunks:
        raise ValueError("No text chunks could be created from the uploaded PDFs.")

    client = chromadb.EphemeralClient()
    delete_collection(replace_collection)
    name = f"{collection_name or settings.collection_name}-{uuid.uuid4().hex[:12]}"
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(settings),
        client=client,
        collection_name=name,
    )
    return vector_store, chunks, name
