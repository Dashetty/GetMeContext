"""The persistent document library.

Design in one sentence: **the PDFs on disk are the source of truth, and the
vector index is a rebuildable cache derived from them.**

That choice gives us, for free:

* ``read_page`` can return the *authoritative* page text (re-extracted from the
  original PDF) instead of stitching overlapping chunks back together, so an
  agent can verify a citation rather than trust it;
* a corrupt or stale index is fixable with ``rebuild()`` — no re-upload;
* ingest is idempotent: files are hashed, and an unchanged file costs zero
  embedding calls.

Conventions
-----------
* ``metadata["page"]`` is 0-based; every public method takes/returns 1-based
  page numbers.
* Chunk ids are ``"<document>:<sha12>:<chunk_index>"`` so a re-ingest replaces
  rather than duplicates.
* Document names are treated as file names only. Anything that would escape
  :attr:`library_dir` is rejected — an MCP tool takes this argument from a
  language model, so it is untrusted input.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from getmecontext.chunking import split_documents
from getmecontext.config import Settings, get_settings
from getmecontext.embeddings import get_embeddings
from getmecontext.errors import LibraryError
from getmecontext.pdf import load_pdf, page_count, read_page_text

__all__ = ["Library", "DocumentInfo", "Hit", "SNIPPET_CHARS"]

#: Characters of a chunk shown in search results. Small enough that five hits
#: fit comfortably in a model's context.
SNIPPET_CHARS = 240


#: How many candidates to fetch per requested hit before collapsing by page.
SEARCH_OVERSCAN = 3
#: Upper bound on the text of one page included as context.
#: Whole pages make answers precise but cost tokens; a very dense page should not
#: be able to quadruple the prompt on its own.
MAX_PAGE_CHARS = 6000


def _page_key(doc: Document) -> tuple[str, int]:
    return (str(doc.metadata.get("source", "")), int(doc.metadata.get("page", -1)))


def _page_diverse(
    results: Iterable[tuple[Document, float]],
    k: int,
    extra: int = 0,
) -> list[tuple[Document, float]]:
    """Rank pages, then spend leftover budget on the pages that ranked.

    Chunks cut from one page are near-duplicates of each other. Without this a
    single verbose page can fill every slot and bury the page that actually
    answers: on a real failure, "probation period at CAM Industrial Services"
    returned pages [6, 6, 2, 6, 34, 17] and the answering page ranked sixth
    behind three copies of one irrelevant page.

    Collapsing to one chunk per page fixes the ranking, but it also throws away
    depth — with four slots going to page 17, the model saw the whole probation
    section; with one slot it saw a single sentence and answered tangentially.
    So ``extra`` top-up chunks are taken from pages that already made the cut,
    never from pages that did not.

    ``results`` is assumed to be ordered by decreasing relevance.
    """
    grouped: dict[tuple[str, int], list[tuple[Document, float]]] = {}
    order: list[tuple[str, int]] = []
    for doc, score in results:
        key = _page_key(doc)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append((doc, score))

    selected = [grouped[key][0] for key in order[:k]]
    if extra > 0:
        for key in order[:k]:
            for item in grouped[key][1:]:
                if len(selected) >= k + extra:
                    break
                selected.append(item)
    return selected


class PageDiverseRetriever:
    """Retriever that ranks *pages* and returns them whole.

    Citations are page-level, so the context should be too. Chunks are used only
    to score which pages are worth reading; once a page is selected its full text
    is fetched from the original PDF, the same text ``read_page`` returns.

    This removes two failure modes at once: a verbose page crowding the list via
    near-duplicate chunks, and the model answering from a fragment cut mid-rule.
    """

    def __init__(self, library: Library, k: int, overscan: int = SEARCH_OVERSCAN):
        self._library = library
        self.k = max(int(k), 1)
        self._overscan = overscan

    def invoke(self, query: str, config: Any = None, **kwargs: Any) -> list[Document]:
        pool = max(self.k * self._overscan, self.k)
        results = self._library._store.similarity_search_with_relevance_scores(query, k=pool)
        documents: list[Document] = []
        for doc, _score in _page_diverse(results, self.k):
            source = str(doc.metadata.get("source", ""))
            page0 = int(doc.metadata.get("page", -1))
            try:
                text = self._library.read_page(source, page0 + 1)
            except LibraryError:
                # Page disappeared between indexing and retrieval; the chunk is
                # still valid evidence, so degrade rather than fail the answer.
                text = doc.page_content
            if len(text) > MAX_PAGE_CHARS:
                text = text[:MAX_PAGE_CHARS]
            documents.append(
                Document(page_content=text, metadata={"source": source, "page": page0})
            )
        return documents

    def get_relevant_documents(self, query: str) -> list[Document]:
        """Compatibility alias for callers using the pre-``invoke`` interface."""
        return self.invoke(query)


@dataclass(frozen=True)
class DocumentInfo:
    """One indexed PDF, as reported by inventory tools."""

    name: str
    pages: int
    chunks: int
    sha256: str
    indexed_at: str

    @property
    def short_sha(self) -> str:
        return self.sha256[:12]


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk, with the citation a UI or agent needs."""

    document: str
    page: int
    snippet: str
    score: float
    chunk_index: int

    def citation(self) -> str:
        """Human-readable citation, e.g. ``handbook.pdf p.12``."""
        return f"{self.document} p.{self.page}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."


def _safe_name(name: str) -> str:
    """Reject anything that is not a bare file name."""
    candidate = Path(name or "").name
    if not candidate or candidate != name or candidate in {".", ".."}:
        raise LibraryError(f"Invalid document name: {name!r}")
    return candidate


class Library:
    """A persistent, multi-document PDF corpus with a searchable index.

    Args:
        settings: Configuration snapshot; defaults to the cached app settings.
        embeddings: Injected embedder. Tests pass a deterministic local one so
            no API calls are made.
        library_dir: Override for the PDF store (tests use a temp dir).
        index_dir: Override for the Chroma directory (tests use a temp dir).
        collection_name: Override for the Chroma collection name.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        embeddings: Embeddings | None = None,
        *,
        library_dir: str | Path | None = None,
        index_dir: str | Path | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.library_dir = Path(library_dir or self.settings.library_dir)
        self.index_dir = Path(index_dir or self.settings.index_dir)
        self.collection_name = collection_name or self.settings.collection_name
        self.embeddings = embeddings or get_embeddings(self.settings)

        self.library_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=str(self.index_dir))
        self._store = Chroma(
            client=self._client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            # Cosine space makes relevance scores interpretable in [0, 1].
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
        self._collection = self._store._collection

    # ── introspection ────────────────────────────────────────────────
    def count_chunks(self) -> int:
        """Number of indexed chunks."""
        return int(self._collection.count())

    def documents(self) -> list[DocumentInfo]:
        """Inventory derived from chunk metadata, sorted by name.

        Every chunk carries its document's page count and hash, so inventory
        needs no second store and can never disagree with the index.
        """
        rows = self._collection.get(include=["metadatas"]).get("metadatas") or []
        grouped: dict[str, dict[str, Any]] = {}
        for metadata in rows:
            if not metadata:
                continue
            name = str(metadata.get("source", ""))
            if not name:
                continue
            entry = grouped.setdefault(
                name,
                {
                    "name": name,
                    "pages": int(metadata.get("pages", 0) or 0),
                    "chunks": 0,
                    "sha256": str(metadata.get("sha256", "")),
                    "indexed_at": str(metadata.get("indexed_at", "")),
                },
            )
            entry["chunks"] += 1
        return sorted((DocumentInfo(**entry) for entry in grouped.values()), key=lambda d: d.name.lower())

    def document(self, name: str) -> DocumentInfo | None:
        """Return one document's entry, or ``None``."""
        target = _safe_name(name)
        for info in self.documents():
            if info.name == target:
                return info
        return None

    def stats(self) -> dict[str, Any]:
        """Summary used by the CLI, the sidebar, and a ``library_stats`` tool."""
        documents = self.documents()
        return {
            "documents": len(documents),
            "pages": sum(d.pages for d in documents),
            "chunks": sum(d.chunks for d in documents),
            "embedding_model": self.settings.embedding_model,
            "library_dir": str(self.library_dir),
            "index_dir": str(self.index_dir),
        }

    # ── retrieval ────────────────────────────────────────────────────
    def search(
        self,
        query: str,
        k: int | None = None,
        document: str | None = None,
    ) -> list[Hit]:
        """Semantic search across the library, optionally scoped to one file.

        Returns hits ordered by decreasing relevance, at most one per page, so a
        verbose page cannot crowd out the rest of the library. Fewer than ``k``
        hits means the library simply does not have ``k`` distinct pages for this
        query. ``score`` is cosine relevance in ``[0, 1]``.
        """
        text = (query or "").strip()
        if not text:
            return []

        limit = int(k if k is not None else self.settings.top_k)
        if limit < 1:
            raise LibraryError("k must be at least 1.")

        where: dict[str, Any] | None = None
        if document is not None:
            name = _safe_name(document)
            if self.document(name) is None:
                available = ", ".join(d.name for d in self.documents()) or "none"
                raise LibraryError(f"Unknown document {name!r}. Indexed documents: {available}.")
            where = {"source": name}

        if self.count_chunks() == 0:
            return []

        results = self._store.similarity_search_with_relevance_scores(
            text, k=max(limit * SEARCH_OVERSCAN, limit), filter=where
        )
        return [
            Hit(
                document=str(doc.metadata.get("source", "document")),
                page=int(doc.metadata.get("page", -1)) + 1,
                snippet=_snippet(doc.page_content),
                score=round(float(score), 4),
                chunk_index=int(doc.metadata.get("chunk_index", 0)),
            )
            for doc, score in _page_diverse(results, limit)[:limit]
        ]

    def read_page(self, document: str, page: int) -> str:
        """Return the authoritative text of one page (1-based)."""
        name = _safe_name(document)
        if self.document(name) is None:
            available = ", ".join(d.name for d in self.documents()) or "none"
            raise LibraryError(f"Unknown document {name!r}. Indexed documents: {available}.")
        path = self.library_dir / name
        if not path.exists():
            raise LibraryError(
                f"{name} is indexed but its source PDF is missing from {self.library_dir}. "
                "Restore the file and run `rebuild`."
            )
        return read_page_text(path, int(page))

    def retriever(self, k: int | None = None) -> Any:
        """Page-diverse retriever over this library, for the RAG pipeline."""
        return PageDiverseRetriever(self, int(k if k is not None else self.settings.top_k))

    # ── writes ───────────────────────────────────────────────────────
    def ingest_file(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        force: bool = False,
    ) -> tuple[DocumentInfo, bool]:
        """Add one PDF to the library.

        Copies the file into :attr:`library_dir`, then chunks and embeds it.

        Returns:
            ``(info, changed)``. ``changed`` is ``False`` when the file was
            already indexed with an identical hash, in which case no embedding
            calls were made.
        """
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"PDF file not found: {source}")

        safe = _safe_name(name or source.name)
        payload = source.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()

        existing = self.document(safe)
        if existing and existing.sha256 == digest and not force:
            return existing, False

        target = self.library_dir / safe
        if source.resolve() != target.resolve():
            target.write_bytes(payload)

        pages = load_pdf(target, display_name=safe)
        chunks = split_documents(pages)
        if not chunks:
            raise LibraryError(f"No text chunks could be created from {safe}.")

        if existing:
            self._delete_chunks(safe)

        stamp = _now()
        for index, chunk in enumerate(chunks):
            chunk.metadata.update(
                {
                    "source": safe,
                    "chunk_index": index,
                    "sha256": digest,
                    "pages": len(pages),
                    "indexed_at": stamp,
                }
            )

        ids = [f"{safe}:{digest[:12]}:{index}" for index in range(len(chunks))]
        self._store.add_documents(chunks, ids=ids)

        info = DocumentInfo(
            name=safe,
            pages=len(pages),
            chunks=len(chunks),
            sha256=digest,
            indexed_at=stamp,
        )
        return info, True

    def ingest_paths(self, paths: Iterable[str | Path]) -> list[tuple[DocumentInfo, bool]]:
        """Ingest several files, reporting each outcome independently."""
        return [self.ingest_file(path) for path in paths]

    def remove(self, document: str) -> bool:
        """Delete a document from the index and the library directory."""
        name = _safe_name(document)
        existed = self.document(name) is not None
        self._delete_chunks(name)
        path = self.library_dir / name
        if path.exists():
            path.unlink()
            existed = True
        return existed

    def clear(self) -> list[str]:
        """Remove every document. Returns the names that were present."""
        names = [info.name for info in self.documents()]
        self._client.delete_collection(name=self.collection_name)
        self._store = Chroma(
            client=self._client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
        self._collection = self._store._collection
        for name in names:
            path = self.library_dir / name
            if path.exists():
                path.unlink()
        return names

    def rebuild(self) -> list[tuple[DocumentInfo, bool]]:
        """Re-derive the whole index from the PDFs in :attr:`library_dir`."""
        pdfs = sorted(self.library_dir.glob("*.pdf"))
        if not pdfs:
            raise LibraryError(f"No PDFs found in {self.library_dir}.")
        return [self.ingest_file(pdf, force=True) for pdf in pdfs]

    def page_count(self, document: str) -> int:
        """Page count straight from the PDF file (authoritative)."""
        name = _safe_name(document)
        path = self.library_dir / name
        if not path.exists():
            raise LibraryError(f"{name} is not in {self.library_dir}.")
        return page_count(path)

    # ── internals ────────────────────────────────────────────────────
    def _delete_chunks(self, name: str) -> None:
        self._collection.delete(where={"source": name})
