import pytest

from getmecontext.config import (
    DEFAULT_COLLECTION,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_FALLBACKS,
    DEFAULT_LLM_MODEL,
    PROJECT_ROOT,
    get_settings,
)

CONFIGURABLE = [
    "GOOGLE_API_KEY",
    "GOOGLE_LLM_MODEL",
    "GOOGLE_LLM_FALLBACKS",
    "GOOGLE_EMBEDDING_MODEL",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "TOP_K",
    "CONVERSATION_WINDOW",
    "CHROMA_COLLECTION",
    "GMC_LIBRARY_DIR",
    "GMC_INDEX_DIR",
]


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_defaults_when_nothing_is_configured(monkeypatch):
    for name in CONFIGURABLE:
        monkeypatch.delenv(name, raising=False)

    settings = get_settings()

    assert settings.llm_model == DEFAULT_LLM_MODEL
    assert settings.llm_fallbacks == DEFAULT_LLM_FALLBACKS
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 200
    assert settings.top_k == 5
    assert settings.conversation_window == 3
    assert settings.collection_name == DEFAULT_COLLECTION
    assert settings.has_api_key is False


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_LLM_MODEL", "models/gemini-test")
    monkeypatch.setenv("GOOGLE_EMBEDDING_MODEL", "models/embedding-test")
    monkeypatch.setenv("TOP_K", "9")
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CONVERSATION_WINDOW", "0")

    settings = get_settings()

    assert settings.llm_model == "models/gemini-test"
    assert settings.embedding_model == "models/embedding-test"
    assert settings.top_k == 9
    assert settings.chunk_size == 500
    assert settings.conversation_window == 0
    assert settings.has_api_key is True


def test_placeholder_api_key_is_not_treated_as_configured(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "your_google_api_key_here")

    assert get_settings().has_api_key is False


def test_invalid_integer_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("TOP_K", "not-a-number")

    assert get_settings().top_k == 5


def test_fallbacks_are_parsed_from_a_comma_list(monkeypatch):
    monkeypatch.setenv("GOOGLE_LLM_FALLBACKS", "model-a, model-b ,, model-a")

    settings = get_settings()

    assert settings.llm_fallbacks == ("model-a", "model-b")


def test_candidates_put_the_primary_model_first_without_duplicates(monkeypatch):
    monkeypatch.setenv("GOOGLE_LLM_MODEL", "primary")
    monkeypatch.setenv("GOOGLE_LLM_FALLBACKS", "fallback,primary,other")

    assert get_settings().llm_candidates == ("primary", "fallback", "other")


def test_relative_data_paths_resolve_against_the_project_root(monkeypatch):
    monkeypatch.setenv("GMC_LIBRARY_DIR", "somewhere/library")
    monkeypatch.setenv("GMC_INDEX_DIR", "somewhere/index")

    settings = get_settings()

    assert settings.library_dir == (PROJECT_ROOT / "somewhere/library").resolve()
    assert settings.index_dir == (PROJECT_ROOT / "somewhere/index").resolve()


def test_absolute_data_paths_are_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("GMC_LIBRARY_DIR", str(tmp_path / "lib"))
    monkeypatch.setenv("GMC_INDEX_DIR", str(tmp_path / "idx"))

    settings = get_settings()

    assert settings.library_dir == (tmp_path / "lib").resolve()
    assert settings.index_dir == (tmp_path / "idx").resolve()
