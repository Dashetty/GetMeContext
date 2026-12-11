"""Retrieval-Augmented Generation with page-level citations.

Pipeline:

1. Condense a follow-up question into a standalone search query (chat memory).
2. Retrieve the top-k most similar chunks.
3. Number them so the answer can cite deterministically.
4. Stream a grounded answer, refusing when the sources do not contain it.

``FallbackLLM`` wraps the Gemini candidates from configuration and fails over on
quota (429) or retired-model (404) errors, which is the failure a free-tier demo
actually hits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, List, Mapping, Sequence, Tuple

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from getmecontext.config import Settings, get_settings
from getmecontext.errors import is_retryable_model_error

__all__ = [
    "REFUSAL_MESSAGE",
    "SYSTEM_PROMPT",
    "FallbackLLM",
    "RAGPipeline",
    "PreparedAnswer",
    "Source",
    "build_messages",
    "cited_indexes",
    "cited_sources",
    "sanitize_citations",
    "build_pipeline",
    "format_context",
    "get_llm",
    "message_text",
    "to_chat_messages",
]

#: The exact sentence the model must return when the sources cannot answer.
REFUSAL_MESSAGE = "The answer is not available in the uploaded document."

SYSTEM_PROMPT = f"""You are GetMeContext, a careful document analyst. Answer questions \
using ONLY the numbered sources provided.

Rules:
- Use only the sources. Never use outside knowledge or make assumptions.
- Cite the sources you rely on with bracketed numbers, e.g. [1] or [2][3].
- Only use numbers that appear in SOURCES above. Never invent a citation number.
- If the answer is not in the sources, reply exactly:
  "{REFUSAL_MESSAGE}"
- Be concise but complete. Use bullet points for lists and steps.
- Use the conversation history only to understand follow-up questions; \
never treat it as a source of facts."""

ANSWER_TEMPLATE = """SOURCES:
{context}

QUESTION: {question}"""

CONDENSE_PROMPT = """Rewrite the follow-up question as a standalone search query for \
document retrieval. Keep all specific names, numbers, and topics from the conversation. \
Return only the rewritten question, with no explanation.

Conversation:
{history}

Follow-up question: {question}

Standalone question:"""


@dataclass(frozen=True)
class Source:
    """A citation the answer can reference, numbered to match the prompt."""

    index: int
    document: str
    page: int  # 1-based; 0 means page unknown
    snippet: str


@dataclass
class PreparedAnswer:
    """Everything needed to stream an answer and display its citations."""

    messages: List[BaseMessage]
    sources: List[Source]


def message_text(message: Any) -> str:
    """Extract plain text from an LLM response or streamed chunk.

    Gemini can return either a string or a list of content blocks depending on
    the SDK version, so normalise both shapes.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        return str(content.get("text", ""))
    if isinstance(content, Sequence):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping):
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content or "")


def format_history(history: Sequence[Mapping[str, Any]], window: int) -> str:
    """Render the last ``window`` turns as plain text for question condensing."""
    if window <= 0 or not history:
        return ""
    turns = list(history)[-window * 2 :]
    lines = []
    for message in turns:
        role = "User" if message.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {message.get('content', '')}")
    return "\n".join(lines)


def to_chat_messages(
    history: Sequence[Mapping[str, Any]], window: int
) -> List[BaseMessage]:
    """Convert session-state history dicts into LangChain chat messages."""
    if window <= 0 or not history:
        return []
    messages: List[BaseMessage] = []
    for message in list(history)[-window * 2 :]:
        text = str(message.get("content", ""))
        if message.get("role") == "user":
            messages.append(HumanMessage(content=text))
        else:
            messages.append(AIMessage(content=text))
    return messages


def cited_indexes(answer: str) -> set[int]:
    """Citation numbers the answer actually used, e.g. ``{"1", "2"}`` for [1][2]."""
    return {int(match) for match in re.findall(r"\[(\d+)\]", answer or "")}


def sanitize_citations(answer: str, sources: Sequence[Source]) -> str:
    """Drop bracketed numbers that do not resolve to a real source.

    Longer contexts tempt a model to invent a high number like [26] when only
    five sources exist. A dangling citation is worse than no citation: it looks
    precise while pointing at nothing, so it is removed rather than passed on.
    """
    available = {source.index for source in sources}

    def replace(match: re.Match[str]) -> str:
        return match.group(0) if int(match.group(1)) in available else ""

    cleaned = re.sub(r"\[(\d+)\]", replace, answer or "")
    # Removing a marker can leave a double space before the full stop.
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def cited_sources(answer: str, sources: Sequence[Source]) -> List[Source]:
    """Keep only the sources the answer cited, in prompt order.

    Retrieval returns top-k chunks; the answer usually relies on a subset.
    Reporting only the cited ones makes the citation claim verifiable instead
    of decorative. Returns an empty list when the answer cites nothing.
    """
    used = cited_indexes(answer)
    return [source for source in sources if source.index in used]


def format_context(documents: Iterable[Document]) -> Tuple[str, List[Source]]:
    """Build the numbered context block and the matching citation list."""
    blocks: List[str] = []
    sources: List[Source] = []

    for index, document in enumerate(documents, start=1):
        metadata = document.metadata or {}
        name = str(metadata.get("source", "document"))
        page = int(metadata.get("page", -1)) + 1
        content = (document.page_content or "").strip()
        snippet = " ".join(content.split())
        if len(snippet) > 240:
            snippet = snippet[:237].rstrip() + "..."

        sources.append(Source(index=index, document=name, page=page, snippet=snippet))
        blocks.append(f"[{index}] {name} — page {page}\n{content}")

    return "\n\n".join(blocks), sources


def build_messages(
    context: str,
    question: str,
    history: Sequence[Mapping[str, Any]] = (),
    window: int = 3,
) -> List[BaseMessage]:
    """Assemble the final chat messages sent to the LLM."""
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        *to_chat_messages(history, window),
        HumanMessage(content=ANSWER_TEMPLATE.format(context=context, question=question)),
    ]


class FallbackLLM:
    """Chat model that fails over across a list of Gemini models.

    Only retryable provider errors (quota, retired model) move to the next
    candidate; anything else is raised immediately so genuine bugs stay visible.

    For ``stream``, failover happens on the *first* chunk, because a stream that
    has already emitted tokens cannot be replayed without duplicating text.
    """

    def __init__(
        self,
        candidates: Sequence[Any],
        on_fallback: Callable[[Any, Exception], None] | None = None,
    ) -> None:
        if not candidates:
            raise ValueError("At least one chat model is required.")
        self._candidates = list(candidates)
        self._on_fallback = on_fallback
        self.last_error: Exception | None = None

    @property
    def candidates(self) -> list[Any]:
        return list(self._candidates)

    def _next(self, exc: Exception) -> None:
        self.last_error = exc
        if self._on_fallback is not None:
            self._on_fallback(exc)

    def invoke(self, messages: Any) -> Any:
        for position, model in enumerate(self._candidates):
            try:
                return model.invoke(messages)
            except Exception as exc:  # noqa: BLE001 - classified below
                if not is_retryable_model_error(exc) or position == len(self._candidates) - 1:
                    raise
                self._next(exc)
        raise self.last_error or RuntimeError("No chat model produced a response.")

    def stream(self, messages: Any) -> Iterator[Any]:
        for position, model in enumerate(self._candidates):
            try:
                iterator = model.stream(messages)
                first = next(iterator)
            except StopIteration:
                return
            except Exception as exc:  # noqa: BLE001 - classified below
                if not is_retryable_model_error(exc) or position == len(self._candidates) - 1:
                    raise
                self._next(exc)
                continue
            yield first
            yield from iterator
            return


def get_llm(settings: Settings | None = None) -> FallbackLLM:
    """Build the chat model, primary first, with configured fallbacks behind it."""
    settings = settings or get_settings()
    candidates = []
    for model in settings.llm_candidates:
        kwargs: dict[str, Any] = {"model": model, "max_retries": 1}
        # Omitted unless explicitly configured: current Flash-Lite models use
        # fixed sampling and warn when a temperature is supplied.
        if settings.temperature is not None:
            kwargs["temperature"] = settings.temperature
        candidates.append(ChatGoogleGenerativeAI(**kwargs))
    return FallbackLLM(candidates)


class RAGPipeline:
    """Stateful RAG pipeline bound to a retriever and an LLM."""

    def __init__(self, retriever: Any, llm: Any, conversation_window: int = 3):
        self.retriever = retriever
        self.llm = llm
        self.conversation_window = conversation_window

    def standalone_question(
        self, question: str, history: Sequence[Mapping[str, Any]]
    ) -> str:
        """Rewrite a follow-up question so retrieval does not depend on context."""
        history_text = format_history(history, self.conversation_window)
        if not history_text:
            return question

        prompt = CONDENSE_PROMPT.format(history=history_text, question=question)
        try:
            rewritten = message_text(self.llm.invoke(prompt)).strip()
        except Exception:  # noqa: BLE001 - retrieval should still work without it
            return question
        return rewritten or question

    def retrieve(
        self, question: str, history: Sequence[Mapping[str, Any]]
    ) -> List[Document]:
        """Retrieve relevant chunks for a question, resolving follow-ups first."""
        query = self.standalone_question(question, history)
        return list(self.retriever.invoke(query))

    def prepare(
        self, question: str, history: Sequence[Mapping[str, Any]]
    ) -> PreparedAnswer:
        """Retrieve context and build the prompt, before any tokens are streamed."""
        documents = self.retrieve(question, history)
        context, sources = format_context(documents)
        messages = build_messages(
            context=context,
            question=question,
            history=history,
            window=self.conversation_window,
        )
        return PreparedAnswer(messages=messages, sources=sources)

    def stream(self, prepared: PreparedAnswer) -> Iterator[str]:
        """Yield answer tokens as they arrive from Gemini."""
        for chunk in self.llm.stream(prepared.messages):
            text = message_text(chunk)
            if text:
                yield text

    def answer(
        self, question: str, history: Sequence[Mapping[str, Any]] = ()
    ) -> Tuple[str, List[Source]]:
        """Non-streaming convenience method used by tools, scripts, and tests.

        Unresolvable citation markers are stripped, so callers never receive a
        reference they cannot follow. Streamed text is left untouched because a
        marker can be split across chunks.
        """
        prepared = self.prepare(question, history)
        text = "".join(self.stream(prepared))
        return sanitize_citations(text, prepared.sources), prepared.sources


def build_pipeline(retriever: Any, settings: Settings | None = None) -> RAGPipeline:
    """Wire a retriever into a ready-to-use RAG pipeline."""
    settings = settings or get_settings()
    return RAGPipeline(
        retriever=retriever,
        llm=get_llm(settings),
        conversation_window=settings.conversation_window,
    )
