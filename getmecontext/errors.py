"""Typed errors and provider-error classification.

Two jobs:

* give every failure a type the UI and the MCP server can act on;
* recognise Gemini's quota/model errors so the chat model can fail over to a
  fallback model instead of surfacing a dead end mid-interview.
"""

from __future__ import annotations


class GetMeContextError(Exception):
    """Base class for every error this project raises on purpose."""


class PDFLoadError(GetMeContextError, ValueError):
    """A PDF cannot be read, or contains no extractable text."""


class LibraryError(GetMeContextError):
    """The document library is missing, empty, or inconsistent."""


class ConfigurationError(GetMeContextError):
    """Required configuration (usually the API key) is absent."""


# Markers are matched case-insensitively against ``"<ExceptionType>: <message>"``.
_QUOTA_MARKERS = ("resource_exhausted", "429", "quota", "rate limit", "rate_limit")
_API_KEY_MARKERS = ("api key", "api_key_invalid", "unauthenticated", "permission_denied", "401", "403")
_MODEL_MARKERS = ("404", "not found", "not_found", "unsupported model", "does not exist", "no longer available")


def _haystack(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}".lower()


def is_quota_error(exc: Exception) -> bool:
    """True when the provider rejected the call for rate/quota reasons."""
    text = _haystack(exc)
    return any(marker in text for marker in _QUOTA_MARKERS)


def is_model_unavailable_error(exc: Exception) -> bool:
    """True when the configured model does not exist or is retired."""
    text = _haystack(exc)
    return any(marker in text for marker in _MODEL_MARKERS) and not is_quota_error(exc)


def is_retryable_model_error(exc: Exception) -> bool:
    """True when trying the next model in the fallback chain could succeed."""
    return is_quota_error(exc) or is_model_unavailable_error(exc)


def explain_api_error(exc: Exception) -> str:
    """Turn a provider/library exception into an actionable message."""
    if is_quota_error(exc):
        return (
            "The model's free-tier quota is exhausted (HTTP 429). Wait for the "
            "per-minute window to reset, or change GOOGLE_LLM_MODEL to a higher-quota "
            "model such as gemini-3.5-flash-lite. Daily quotas reset at midnight Pacific."
        )
    text = _haystack(exc)
    if any(marker in text for marker in _API_KEY_MARKERS):
        return (
            "The Google API key is missing, invalid, or lacks access to the selected "
            "model. Check GOOGLE_API_KEY in .env or Streamlit secrets."
        )
    if is_model_unavailable_error(exc):
        return (
            "The configured model is unavailable. Set GOOGLE_LLM_MODEL to a current "
            "model such as gemini-3.5-flash-lite, or list them with "
            "`python -m getmecontext.cli models`."
        )
    return "The AI service request failed. Check the error details and try again."
