import hashlib
import os
import sys
import tempfile
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

# Make the project root importable when pytest runs from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Keep ChromaDB from attempting telemetry during tests.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# Never let a test touch the real data/library + data/index. Set before any
# test imports getmecontext.config, whose get_settings() caches on first call.
_TMP = Path(tempfile.mkdtemp(prefix="gmc-tests-"))
os.environ.setdefault("GMC_LIBRARY_DIR", str(_TMP / "library"))
os.environ.setdefault("GMC_INDEX_DIR", str(_TMP / "index"))


@pytest.fixture(autouse=True)
def clear_settings_cache():
    """Config is cached; env changes in one test must not leak into the next."""
    from getmecontext.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def anyio_backend():
    """Run async tests on asyncio only; trio is not a dependency."""
    return "asyncio"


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


class FakePage:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


class FakeReader:
    """Stand-in for ``pypdf.PdfReader`` with controllable page text."""

    is_encrypted = False

    def __init__(self, pages):
        self._pages = pages

    @property
    def pages(self):
        return self._pages

    def decrypt(self, _password):
        return 1


@pytest.fixture
def make_pdf(tmp_path, monkeypatch):
    """Create fake PDFs whose extracted text is controlled by the test."""
    state = {"pages": ["page one text", "page two text"], "nonce": 0}

    def _reader(_path):
        return FakeReader([FakePage(text) for text in state["pages"]])

    monkeypatch.setattr("getmecontext.pdf.PdfReader", _reader)

    def _make(name="doc.pdf", pages=None, directory=None):
        target = Path(directory or tmp_path) / name
        # A distinct byte payload per call, so the library's hash-based
        # "unchanged file" check behaves like it would with real PDFs.
        state["nonce"] += 1
        target.write_bytes(b"%PDF-1.4 fake " + str(state["nonce"]).encode())
        if pages is not None:
            state["pages"] = list(pages)
        return target

    return _make


@pytest.fixture
def make_library(tmp_path):
    """Build a Library on a temp index with local embeddings."""
    from getmecontext.library import Library

    def _make(**kwargs):
        kwargs.setdefault("library_dir", tmp_path / "library")
        kwargs.setdefault("index_dir", tmp_path / "index")
        kwargs.setdefault("embeddings", HashEmbeddings())
        return Library(**kwargs)

    return _make
