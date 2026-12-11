"""Command-line interface.

The CLI is the only writer of the library. The Streamlit app and the MCP server
both read the same on-disk state, so a document ingested once here is
immediately answerable from Claude Desktop and from the UI.

Usage::

    python -m getmecontext.cli ingest ./mypdfs
    python -m getmecontext.cli list
    python -m getmecontext.cli search "revenue guidance" --k 3
    python -m getmecontext.cli ask "What did they say about risk?"
    python -m getmecontext.cli models
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from getmecontext.config import Settings, get_settings
from getmecontext.errors import (
    ConfigurationError,
    GetMeContextError,
    explain_api_error,
)
from getmecontext.library import Library
from getmecontext.rag import REFUSAL_MESSAGE, build_pipeline, cited_sources

__all__ = ["main"]


def _pdfs_from(paths: Sequence[str]) -> list[Path]:
    """Expand files and directories into a sorted list of PDF paths."""
    found: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            found.extend(sorted(path.rglob("*.pdf")))
        elif path.exists():
            found.append(path)
        else:
            raise FileNotFoundError(f"No such file or directory: {path}")
    unique: dict[str, Path] = {}
    for path in found:
        unique[str(path.resolve())] = path
    if not unique:
        raise FileNotFoundError("No PDF files found in the given paths.")
    return list(unique.values())


def _require_key(settings: Settings) -> None:
    if not settings.has_api_key:
        raise ConfigurationError(
            "GOOGLE_API_KEY is not set. Add it to .env (see .env.example) or export it."
        )


def _emit(payload: Any, as_json: bool, human: str) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(human)


# ── commands ────────────────────────────────────────────────────────
def cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    _require_key(settings)
    library = Library(settings)
    paths = _pdfs_from(args.paths)

    results = []
    for path in paths:
        try:
            info, changed = library.ingest_file(path, force=args.force)
        except GetMeContextError as exc:
            results.append({"file": path.name, "error": str(exc)})
            continue
        results.append(
            {
                "file": info.name,
                "pages": info.pages,
                "chunks": info.chunks,
                "changed": changed,
            }
        )

    for row in results:
        if "error" in row:
            print(f"  skipped  {row['file']}: {row['error']}", file=sys.stderr)
        else:
            status = "ingested" if row["changed"] else "unchanged"
            print(f"  {status:9} {row['file']}  ({row['pages']} pages, {row['chunks']} chunks)")

    stats = library.stats()
    print(f"\nLibrary: {stats['documents']} documents · {stats['pages']} pages · {stats['chunks']} chunks")
    return 0 if any("error" not in r for r in results) else 1


def cmd_list(args: argparse.Namespace, settings: Settings) -> int:
    library = Library(settings)
    documents = [dataclasses.asdict(info) for info in library.documents()]
    if args.json:
        _emit(documents, True, "")
        return 0
    if not documents:
        print("Library is empty. Add PDFs with:\n  python -m getmecontext.cli ingest ./data/library")
        return 0
    for info in library.documents():
        print(
            f"  {info.name:40} {info.pages:>4} pages {info.chunks:>5} chunks  "
            f"{info.short_sha}  {info.indexed_at}"
        )
    print(f"\n{library.stats()['documents']} documents")
    return 0


def cmd_search(args: argparse.Namespace, settings: Settings) -> int:
    _require_key(settings)
    library = Library(settings)
    hits = library.search(args.query, k=args.k, document=args.document)
    if args.json:
        _emit([dataclasses.asdict(hit) for hit in hits], True, "")
        return 0
    if not hits:
        print("No matches.")
        return 0
    for position, hit in enumerate(hits, start=1):
        print(f"\n[{position}] {hit.citation()}   score={hit.score}")
        print(f"    {hit.snippet}")
    return 0


def cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    _require_key(settings)
    library = Library(settings)
    if library.count_chunks() == 0:
        raise GetMeContextError("The library is empty. Ingest some PDFs first.")
    pipeline = build_pipeline(library.retriever(args.k), settings)

    if args.json:
        answer, sources = pipeline.answer(args.question)
        _emit(
            {
                "answer": answer,
                "sources": [
                    dataclasses.asdict(source)
                    for source in cited_sources(answer, sources)
                ],
                "refused": answer.strip() == REFUSAL_MESSAGE,
            },
            True,
            "",
        )
        return 0

    prepared = pipeline.prepare(args.question, [])
    parts: list[str] = []
    for token in pipeline.stream(prepared):
        parts.append(token)
        print(token, end="", flush=True)
    answer = "".join(parts).strip()
    print()

    used = cited_sources(answer, prepared.sources)
    if used:
        print("\nSources:")
        for source in used:
            page = source.page or "?"
            print(f"  [{source.index}] {source.document} — page {page}")
    elif answer != REFUSAL_MESSAGE:
        print("\n(no sources cited)")
    return 0


def cmd_stats(args: argparse.Namespace, settings: Settings) -> int:
    library = Library(settings)
    _emit(library.stats(), args.json, json.dumps(library.stats(), indent=2))
    return 0


def cmd_remove(args: argparse.Namespace, settings: Settings) -> int:
    library = Library(settings)
    removed = library.remove(args.document)
    print(f"{'removed' if removed else 'not found'}: {args.document}")
    return 0 if removed else 1


def cmd_rebuild(args: argparse.Namespace, settings: Settings) -> int:
    _require_key(settings)
    library = Library(settings)
    results = library.rebuild()
    for info, _ in results:
        print(f"  rebuilt   {info.name}  ({info.pages} pages, {info.chunks} chunks)")
    print(f"\nRebuilt {len(results)} documents.")
    return 0


def cmd_models(args: argparse.Namespace, settings: Settings) -> int:
    """List models available to this API key, marking the configured ones."""
    _require_key(settings)
    from google import genai

    client = genai.Client(api_key=settings.google_api_key)
    configured = set(settings.llm_candidates) | {settings.embedding_model.split("/")[-1]}
    rows = []
    for model in client.models.list():
        name = model.name.split("/")[-1]
        actions = getattr(model, "supported_actions", None) or []
        if not any("generateContent" in a or "embedContent" in a for a in actions):
            continue
        rows.append({"name": name, "actions": actions, "configured": name in configured})

    if args.json:
        _emit(rows, True, "")
        return 0
    for row in sorted(rows, key=lambda r: r["name"]):
        marker = "  <- configured" if row["configured"] else ""
        print(f"  {row['name']}{marker}")
    return 0


# ── parser ──────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="getmecontext",
        description="Ingest PDFs, search them, and ask grounded questions.",
    )
    # Every subcommand accepts --json, so it works after the verb:
    #   python -m getmecontext.cli list --json
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="Emit JSON instead of text.")

    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", parents=[common], help="Add PDFs to the library.")
    ingest.add_argument("paths", nargs="+", help="Files or directories to ingest.")
    ingest.add_argument("--force", action="store_true", help="Re-embed even if unchanged.")
    ingest.set_defaults(func=cmd_ingest)

    listing = sub.add_parser("list", parents=[common], help="List indexed documents.")
    listing.set_defaults(func=cmd_list)

    search = sub.add_parser("search", parents=[common], help="Semantic search across the library.")
    search.add_argument("query")
    search.add_argument("--k", type=int, default=None, help="Number of hits.")
    search.add_argument("--document", default=None, help="Restrict to one document.")
    search.set_defaults(func=cmd_search)

    ask = sub.add_parser("ask", parents=[common], help="Ask a grounded question.")
    ask.add_argument("question")
    ask.add_argument("--k", type=int, default=None, help="Chunks to retrieve.")
    ask.set_defaults(func=cmd_ask)

    stats = sub.add_parser("stats", parents=[common], help="Show library statistics.")
    stats.set_defaults(func=cmd_stats)

    remove = sub.add_parser("remove", parents=[common], help="Remove one document.")
    remove.add_argument("document")
    remove.set_defaults(func=cmd_remove)

    rebuild = sub.add_parser("rebuild", parents=[common], help="Re-derive the index from the PDFs on disk.")
    rebuild.set_defaults(func=cmd_rebuild)

    models = sub.add_parser("models", parents=[common], help="List models available to your API key.")
    models.set_defaults(func=cmd_models)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    try:
        return int(args.func(args, settings))
    except ConfigurationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except GetMeContextError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - last resort, keep the CLI readable
        print(f"error: {explain_api_error(exc)}", file=sys.stderr)
        if args.command in {"ingest", "ask", "search", "models"}:
            print(f"  detail: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
