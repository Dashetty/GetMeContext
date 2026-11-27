import hashlib

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from utils.vector_store import (
    GeminiEmbeddings,
    build_vector_store,
    delete_collection,
    split_documents,
)


class HashEmbeddings(Embeddings):
    """Deterministic local embeddings so tests never call the Gemini API."""

    def __init__(self, size: int = 16):
        self.size = size

    def _embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [byte / 255 for byte in digest[: self.size]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_split_documents_preserves_metadata_and_overlaps():
    text = "Sentence about retrieval. " * 60
    document = Document(page_content=text, metadata={"source": "notes.pdf", "page": 4})

    chunks = split_documents([document], chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "notes.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 4 for chunk in chunks)
    assert all(len(chunk.page_content) <= 220 for chunk in chunks)


def test_gemini_embeddings_route_documents_and_queries_separately():
    class RecordingEmbeddings(Embeddings):
        def __init__(self, value):
            self.value = value
            self.seen = []

        def embed_documents(self, texts):
            self.seen.extend(texts)
            return [[self.value] for _ in texts]

        def embed_query(self, text):
            self.seen.append(text)
            return [self.value]

    documents = RecordingEmbeddings(1.0)
    queries = RecordingEmbeddings(2.0)

    embeddings = GeminiEmbeddings(
        "test-model", document_embeddings=documents, query_embeddings=queries
    )

    assert embeddings.embed_documents(["a", "b"]) == [[1.0], [1.0]]
    assert embeddings.embed_query("q") == [2.0]
    assert documents.seen == ["a", "b"]
    assert queries.seen == ["q"]


def test_build_vector_store_indexes_documents(monkeypatch):
    monkeypatch.setattr(
        "utils.vector_store.get_embeddings",
        lambda settings=None: HashEmbeddings(),
    )
    documents = [
        Document(
            page_content="ChromaDB stores embeddings for semantic retrieval.",
            metadata={"source": "a.pdf", "page": 0},
        ),
        Document(
            page_content="Streamlit renders a conversational interface.",
            metadata={"source": "a.pdf", "page": 1},
        ),
    ]

    store, chunks, name = build_vector_store(documents, collection_name="test")

    assert len(chunks) == 2
    assert name.startswith("test-")
    results = store.similarity_search("embeddings", k=1)
    assert results
    assert results[0].metadata["source"] == "a.pdf"


def test_each_build_gets_an_isolated_index(monkeypatch):
    monkeypatch.setattr(
        "utils.vector_store.get_embeddings",
        lambda settings=None: HashEmbeddings(),
    )
    apple = [Document(page_content="apple pie recipe", metadata={"source": "a.pdf"})]
    banana = [Document(page_content="banana bread recipe", metadata={"source": "b.pdf"})]

    first, _, first_name = build_vector_store(apple, collection_name="test")
    second, _, second_name = build_vector_store(banana, collection_name="test")

    assert first_name != second_name
    first_hits = first.similarity_search("apple", k=5)
    second_hits = second.similarity_search("banana", k=5)

    assert all("apple" in hit.page_content for hit in first_hits)
    assert all("banana" in hit.page_content for hit in second_hits)

    # Rebuilding with replace_collection removes the previous index; a missing
    # name is a no-op, which keeps reset paths safe.
    delete_collection(first_name)
    delete_collection(None)
    delete_collection("does-not-exist")

    third, _, third_name = build_vector_store(
        banana, collection_name="test", replace_collection=second_name
    )
    assert third_name != second_name
    assert third.similarity_search("banana", k=1)
