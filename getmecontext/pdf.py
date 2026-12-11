"""PDF loading.

Uses pypdf directly (no deprecated community loader) and normalises metadata so
every chunk can be traced back to the file and page it came from.

Conventions
-----------
``metadata["page"]`` is **0-based**, matching pypdf's page list. Every public
API in this project (citations, tools, UI) reports **1-based** pages, because
that is what a reader checks in a PDF viewer.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from getmecontext.errors import PDFLoadError

__all__ = ["PDFLoadError", "load_pdf", "page_count", "read_page_text"]


def _open(path: Path) -> PdfReader:
    """Open a PDF, decrypting the common empty-owner-password case."""
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001 - normalise to our error type
            raise PDFLoadError(f"{path.name} is password-protected and cannot be read.") from exc
    return reader


def load_pdf(file_path: str | Path, display_name: str | None = None) -> list[Document]:
    """Load a PDF and return one LangChain ``Document`` per page."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    name = display_name or path.name

    try:
        reader = _open(path)
        pages = [page.extract_text() or "" for page in reader.pages]
    except PDFLoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface a friendly, typed error
        raise PDFLoadError(f"Could not read {name}: {exc}") from exc

    if not pages:
        raise PDFLoadError(f"{name} contains no readable pages.")

    documents = [
        Document(page_content=text, metadata={"source": name, "page": index})
        for index, text in enumerate(pages)
    ]

    if not any(document.page_content.strip() for document in documents):
        raise PDFLoadError(
            f"{name} contains no extractable text. Scanned PDFs need OCR before upload."
        )

    return documents


def page_count(file_path: str | Path) -> int:
    """Return the number of pages in a PDF."""
    return len(_open(Path(file_path)).pages)


def read_page_text(file_path: str | Path, page: int) -> str:
    """Return the text of one page, using a 1-based page number.

    This is the authoritative page text: it is re-extracted from the original
    PDF, not stitched together from overlapping chunks, so an agent can verify a
    citation instead of trusting it.
    """
    path = Path(file_path)
    reader = _open(path)
    total = len(reader.pages)
    if page < 1 or page > total:
        raise PDFLoadError(f"{path.name} has {total} pages; page {page} is out of range.")
    return reader.pages[page - 1].extract_text() or ""
