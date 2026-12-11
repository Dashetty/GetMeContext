"""GetMeContext — Streamlit front end over the shared document library.

The UI is a *reader* of ``getmecontext.library``: documents ingested here (or by
the CLI, or by ``data/library`` being committed) are the same ones the MCP server
answers from. There is one library, not one index per browser tab.

Uploading PDFs adds them to the library, so the flow is:

    upload in the UI  →  ask in the UI  →  ask the same question in Claude Desktop
"""

from __future__ import annotations

import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import streamlit as st

from getmecontext.config import Settings, get_settings
from getmecontext.errors import PDFLoadError, explain_api_error
from getmecontext.helpers import (
    document_summary,
    format_transcript,
    upload_signature,
)
from getmecontext.library import Library
from getmecontext.rag import REFUSAL_MESSAGE, RAGPipeline, Source, build_pipeline, cited_sources

st.set_page_config(
    page_title="GetMeContext — PDF Q&A",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  .block-container { padding-top: 2.2rem; padding-bottom: 8rem; max-width: 860px; }
  .gmc-title {
      font-size: 2.6rem; font-weight: 800; letter-spacing: -0.02em;
      background: linear-gradient(90deg, #0f766e 0%, #1d4ed8 100%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      margin-bottom: 0.15rem;
  }
  .gmc-subtitle { color: #5b6572; font-size: 1.05rem; margin-bottom: 1.6rem; }
  .gmc-step { border: 1px solid #e5e7eb; border-radius: 12px; padding: 1rem 1.1rem; height: 100%; }
  .gmc-step h4 { margin: 0 0 0.25rem 0; font-size: 0.95rem; }
  .gmc-step p { margin: 0; color: #6b7280; font-size: 0.85rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Library access
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def open_library(library_dir: str, index_dir: str) -> Library:
    """One Library per process. Cached because opening Chroma is not free."""
    return Library(library_dir=library_dir, index_dir=index_dir)


def library() -> Library:
    settings = get_settings()
    return open_library(str(settings.library_dir), str(settings.index_dir))


def init_state() -> None:
    defaults: dict[str, Any] = {
        "messages": [],
        "upload_signature": None,
        "ingested_files": [],
        "ingest_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def forget_uploads() -> None:
    """Reset the uploader without touching the library or the conversation."""
    st.session_state.upload_signature = None
    st.session_state.ingested_files = []
    st.session_state.ingest_error = None
    if "pdf_uploader" in st.session_state:
        del st.session_state["pdf_uploader"]


def reset_conversation() -> None:
    st.session_state.messages = []


# ──────────────────────────────────────────────
# Ingestion
# ──────────────────────────────────────────────
def ingest_uploads(files: Sequence[Any], max_upload_mb: int) -> tuple[list[dict], list[str]]:
    """Add uploaded PDFs to the library. Returns ``(summaries, warnings)``."""
    store = library()
    summaries: list[dict[str, int | str]] = []
    warnings: list[str] = []

    with tempfile.TemporaryDirectory() as temp_dir:
        for position, uploaded in enumerate(files):
            safe_name = Path(uploaded.name).name or f"document-{position + 1}.pdf"
            size_mb = getattr(uploaded, "size", 0) / (1024 * 1024)
            if size_mb > max_upload_mb:
                warnings.append(f"{safe_name} is larger than {max_upload_mb} MB — skipped.")
                continue

            path = Path(temp_dir) / f"{position}-{safe_name}"
            path.write_bytes(uploaded.getvalue())
            try:
                info, changed = store.ingest_file(path, name=safe_name)
            except (PDFLoadError, OSError) as exc:
                warnings.append(str(exc))
                continue
            summaries.append(
                {
                    "name": info.name,
                    "pages": info.pages,
                    "chunks": info.chunks,
                    "changed": changed,
                }
            )

    if not summaries:
        detail = " ".join(warnings)
        raise PDFLoadError(
            "None of the uploaded files could be indexed." + (f" {detail}" if detail else "")
        )
    return summaries, warnings


# ──────────────────────────────────────────────
# Chat
# ──────────────────────────────────────────────
def render_sources(sources: Sequence[Source | Mapping[str, Any]]) -> None:
    """Render the citation list under an answer."""
    if not sources:
        return

    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            if isinstance(source, Source):
                index, document, page, snippet = (
                    source.index,
                    source.document,
                    source.page,
                    source.snippet,
                )
            else:
                index = source.get("index", "?")
                document = source.get("document", "document")
                page = source.get("page", 0)
                snippet = source.get("snippet", "")

            page_label = f"page {page}" if page else "page unknown"
            st.markdown(f"**[{index}] {document}** — {page_label}")
            if snippet:
                st.caption(snippet)


def render_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources") or [])


def answer_question(question: str, pipeline: RAGPipeline) -> None:
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        parts: list[str] = []
        sources: list[dict[str, Any]] = []

        try:
            prepared = pipeline.prepare(question, history)
            for token in pipeline.stream(prepared):
                parts.append(token)
                placeholder.markdown("".join(parts) + "▌")

            answer = "".join(parts).strip()
            if not answer:
                raise ValueError("The model returned an empty answer.")

            placeholder.markdown(answer)
            # Only the chunks the answer actually cited, so the citation panel
            # is a claim the reader can check rather than top-k spray.
            used = cited_sources(answer, prepared.sources)
            render_sources(used)
            if not used and answer != REFUSAL_MESSAGE:
                st.caption("The model answered without citing a source.")
            sources = [asdict(source) for source in used]
        except Exception as exc:  # noqa: BLE001 - show a friendly failure in the UI
            answer = explain_api_error(exc)
            placeholder.error(answer)
            with st.expander("Error details"):
                st.code(f"{type(exc).__name__}: {exc}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
def render_sidebar(settings: Settings) -> None:
    with st.sidebar:
        st.markdown("### GetMeContext")
        st.caption("Grounded PDF Q&A over one shared library")

        if settings.has_api_key:
            st.success("Google API key configured", icon="✅")
        else:
            st.error("Google API key missing", icon="🔑")

        st.divider()

        store = library()
        documents = store.documents()
        if documents:
            st.markdown("**Indexed documents**")
            for info in documents:
                noun = "page" if info.pages == 1 else "pages"
                st.markdown(f"- 📄 {info.name} · {info.pages} {noun}")

            left, right = st.columns(2)
            left.metric("Pages", sum(d.pages for d in documents))
            right.metric("Chunks", sum(d.chunks for d in documents))

            if st.button("Refresh library", use_container_width=True):
                st.cache_resource.clear()
                st.rerun()

            with st.expander("Danger zone"):
                confirm = st.checkbox("I want to delete every indexed PDF")
                if st.button("Clear library", disabled=not confirm, use_container_width=True):
                    store.clear()
                    st.cache_resource.clear()
                    forget_uploads()
                    reset_conversation()
                    st.rerun()
        else:
            st.caption("No documents indexed yet.")
            st.code("python -m getmecontext.cli ingest data/library", language="bash")

        if st.session_state.messages:
            st.divider()
            st.download_button(
                "Download conversation",
                data=format_transcript(st.session_state.messages),
                file_name="getmecontext-conversation.md",
                mime="text/markdown",
                use_container_width=True,
            )
            st.button("Clear conversation", on_click=reset_conversation, use_container_width=True)

        st.divider()
        st.caption(f"LLM: `{settings.llm_model}`")
        if len(settings.llm_candidates) > 1:
            st.caption("Fallbacks: " + ", ".join(f"`{m}`" for m in settings.llm_candidates[1:]))
        st.caption(f"Embeddings: `{settings.embedding_model}`")
        st.caption(
            "Documents live in the project's `data/library` folder and are shared with "
            "the MCP server. The search index in `data/index` is derived from them."
        )


# ──────────────────────────────────────────────
# Page
# ──────────────────────────────────────────────
def render_missing_key() -> None:
    st.error("**Google API key not configured.** The app cannot run without one.")
    st.markdown(
        "**Local development** — add your key to `.env`:\n\n"
        "```bash\nGOOGLE_API_KEY=your_key_here\n```\n\n"
        "**Streamlit Community Cloud** — add it under "
        "*App settings → Secrets*:\n\n"
        '```toml\nGOOGLE_API_KEY = "your_key_here"\n```'
    )
    st.info("Get a free key at https://aistudio.google.com/app/apikey, then reload the app.")


def render_empty_state() -> None:
    st.info("Upload PDFs below, or ingest a folder with the CLI, to get started.")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            '<div class="gmc-step"><h4>1 · Add</h4>'
            "<p>Upload here or run the <code>ingest</code> CLI.</p></div>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            '<div class="gmc-step"><h4>2 · Index</h4>'
            "<p>Text is chunked and embedded with Gemini.</p></div>",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            '<div class="gmc-step"><h4>3 · Ask</h4>'
            "<p>Grounded answers with page-level citations.</p></div>",
            unsafe_allow_html=True,
        )


def handle_uploads(uploaded_files: Sequence[Any], settings: Settings) -> bool:
    """Ingest new uploads once. Returns ``True`` when the page should stop."""
    if not uploaded_files:
        return False

    signature = upload_signature(uploaded_files)
    if signature != st.session_state.upload_signature:
        try:
            with st.spinner("Indexing documents… this can take a moment"):
                summaries, warnings = ingest_uploads(uploaded_files, settings.max_upload_mb)
        except Exception as exc:  # noqa: BLE001 - surface any ingestion failure
            message = str(exc) if isinstance(exc, PDFLoadError) else explain_api_error(exc)
            st.session_state.upload_signature = signature
            st.session_state.ingest_error = message
            st.error(f"Could not index the uploads: {message}")
            return True
        st.session_state.upload_signature = signature
        st.session_state.ingest_error = None
        st.session_state.ingested_files = summaries
        st.cache_resource.clear()
        for warning in warnings:
            st.warning(warning)

    if st.session_state.ingest_error:
        st.error(f"Could not index the uploads: {st.session_state.ingest_error}")
        return True

    summaries = st.session_state.ingested_files
    if summaries:
        added = sum(1 for item in summaries if item.get("changed"))
        unchanged = len(summaries) - added
        message = f"Indexed {document_summary(summaries)}"
        if unchanged:
            message += f" · {unchanged} already up to date"
        st.success(message)

    return False


def main() -> None:
    settings = get_settings()
    init_state()

    render_sidebar(settings)
    st.markdown('<div class="gmc-title">GetMeContext</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="gmc-subtitle">Ask questions across your PDFs — answers grounded '
        "in the source, with page-level citations.</div>",
        unsafe_allow_html=True,
    )

    if not settings.has_api_key:
        render_missing_key()
        st.stop()

    uploaded_files = st.file_uploader(
        "Add PDFs to the library",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
        help=f"Up to {settings.max_upload_mb} MB per file.",
    )
    st.caption(
        "Free-tier keys may use submitted content to improve Google's products — "
        "avoid uploading confidential documents."
    )

    if handle_uploads(uploaded_files, settings):
        return

    store = library()
    if store.count_chunks() == 0:
        render_empty_state()
        return

    st.divider()
    render_history()

    question = st.chat_input("Ask something about your documents…")
    if question:
        answer_question(question, build_pipeline(store.retriever(), settings))


main()
