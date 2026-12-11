"""Central configuration.

Values are resolved in this order:

1. Environment variables (``.env`` locally, or the host's process environment)
2. Streamlit secrets (deployment on Streamlit Community Cloud)
3. Defaults defined below

Path handling is deliberate: relative paths are resolved against the
**project root**, not the current working directory. An MCP host such as Claude
Desktop launches the server from an arbitrary directory, so ``data/index`` must
mean the same place regardless of who started the process.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Load .env once, at import time. Safe to call in every entry point.
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Highest-quota free-tier chat model. Chosen over newer Flash models because a
# public demo exhausts ~20 requests/day almost immediately.
DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"

# Tried in order when the primary model is rate-limited (429) or unavailable.
DEFAULT_LLM_FALLBACKS = ("gemini-3.1-flash-lite", "gemini-2.5-flash-lite")

DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"

# Single persistent collection: the library is shared by the Streamlit UI and
# the MCP server, so it is not per-session.
DEFAULT_COLLECTION = "gmc_library"


def _streamlit_secret(name: str) -> str | None:
    """Read a secret from Streamlit's store when running on Cloud.

    Imported lazily so the package stays usable outside Streamlit (CLI, MCP
    server, tests) where ``st.secrets`` raises on access.
    """
    try:
        import streamlit as st

        value = st.secrets.get(name)
    except Exception:
        return None
    return str(value) if value else None


def get_setting(name: str, default: str | None = None) -> str | None:
    """Resolve a setting from environment, then Streamlit secrets, then default."""
    value = os.getenv(name)
    if value:
        return value

    secret = _streamlit_secret(name)
    if secret:
        # Mirror into os.environ so libraries reading env vars directly
        # (e.g. langchain-google-genai's GOOGLE_API_KEY lookup) still see it.
        os.environ[name] = secret
        return secret

    return default


def _get_int(name: str, default: int) -> int:
    raw = get_setting(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_optional_float(name: str) -> float | None:
    """Return a float, or ``None`` when the user has not set the variable.

    ``None`` means "let the provider decide". Gemini 3.x Flash-Lite uses fixed
    sampling and ignores ``temperature``, so sending a default would only
    produce a warning and a knob that does nothing.
    """
    raw = get_setting(name)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _get_path(name: str, default: str) -> Path:
    """Resolve a path setting, relative to the project root when not absolute."""
    raw = get_setting(name, default) or default
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _get_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = get_setting(name)
    if raw is None:
        return default
    items = [part.strip() for part in raw.split(",") if part.strip()]
    # De-duplicate while preserving order, so a repeated fallback never causes
    # the same model to be tried twice.
    unique = list(dict.fromkeys(items))
    return tuple(unique) or default


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of the application configuration."""

    google_api_key: str | None
    llm_model: str
    llm_fallbacks: tuple[str, ...]
    embedding_model: str
    temperature: float | None
    chunk_size: int
    chunk_overlap: int
    top_k: int
    conversation_window: int
    collection_name: str
    library_dir: Path
    index_dir: Path
    max_upload_mb: int

    @property
    def has_api_key(self) -> bool:
        key = (self.google_api_key or "").strip()
        return bool(key) and key != "your_google_api_key_here"

    @property
    def llm_candidates(self) -> tuple[str, ...]:
        """Primary model followed by fallbacks, de-duplicated, order preserved."""
        seen: list[str] = []
        for model in (self.llm_model, *self.llm_fallbacks):
            if model and model not in seen:
                seen.append(model)
        return tuple(seen)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings.

    Call ``get_settings.cache_clear()`` in tests after changing environment
    variables.
    """
    return Settings(
        google_api_key=get_setting("GOOGLE_API_KEY"),
        llm_model=get_setting("GOOGLE_LLM_MODEL", DEFAULT_LLM_MODEL) or DEFAULT_LLM_MODEL,
        llm_fallbacks=_get_list("GOOGLE_LLM_FALLBACKS", DEFAULT_LLM_FALLBACKS),
        embedding_model=(
            get_setting("GOOGLE_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
            or DEFAULT_EMBEDDING_MODEL
        ),
        temperature=_get_optional_float("LLM_TEMPERATURE"),
        chunk_size=_get_int("CHUNK_SIZE", 1000),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 200),
        top_k=_get_int("TOP_K", 5),
        conversation_window=_get_int("CONVERSATION_WINDOW", 3),
        collection_name=get_setting("CHROMA_COLLECTION", DEFAULT_COLLECTION) or DEFAULT_COLLECTION,
        library_dir=_get_path("GMC_LIBRARY_DIR", "data/library"),
        index_dir=_get_path("GMC_INDEX_DIR", "data/index"),
        max_upload_mb=_get_int("MAX_UPLOAD_MB", 50),
    )
