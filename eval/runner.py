"""Evaluation harness for GetMeContext.

Two suites, because they answer different questions:

* **retrieval** — given a question whose answer sits on a known page, is that
  page among the top *k* hits? Measures recall@k, MRR, hit@1. Runs offline.
* **answers** — does the pipeline cite the right page, keep only real
  citations, and refuse what the corpus does not support? Needs an LLM.

Embedders:

* ``local`` (default) — chromadb's bundled ONNX MiniLM, 384-d, downloaded once,
  no API key, deterministic. Real semantics, so the retrieval numbers mean
  something without spending quota.
* ``gemini`` — the production embedder. ``--embedder gemini`` reproduces the
  numbers you would quote for the deployed app.
* ``hash`` — a degenerate embedder used by CI to prove the harness runs.

Usage::

    python -m eval.runner                       # retrieval, local embedder
    python -m eval.runner --embedder gemini     # retrieval, production embedder
    python -m eval.runner --live                # + answers (needs API key)
    python -m eval.runner --live --json         # machine-readable
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from langchain_core.embeddings import Embeddings

from eval.metrics import (
    AnswerRow,
    RetrievalRow,
    citation_report,
    first_relevant_rank,
    summarize_answers,
    summarize_retrieval,
)
from getmecontext.config import Settings, get_settings
from getmecontext.library import Library
from getmecontext.rag import REFUSAL_MESSAGE, build_pipeline

HERE = Path(__file__).resolve().parent
DEFAULT_GOLDEN = HERE / "golden.json"
DEFAULT_REPORT = HERE / "report.json"
DEFAULT_CACHE = HERE.parent / ".cache" / "eval"


# ── embedders ────────────────────────────────────────────────────────
class LocalEmbeddings(Embeddings):
    """chromadb's bundled ONNX MiniLM — offline and deterministic."""

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        self._fn = ONNXMiniLM_L6_V2()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(value) for value in vector] for vector in self._fn(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return [float(value) for value in self._fn([text])[0]]


class HashEmbeddings(Embeddings):
    """Degenerate deterministic embedder: proves the wiring, measures nothing."""

    dim = 64

    def _encode(self, text: str) -> list[float]:
        import hashlib

        vector = [0.0] * self.dim
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode()).digest()
            vector[digest[0] % self.dim] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


def make_embeddings(name: str, settings: Settings) -> Embeddings:
    if name == "hash":
        return HashEmbeddings()
    if name == "local":
        return LocalEmbeddings()
    if name == "gemini":
        from getmecontext.embeddings import get_embeddings

        return get_embeddings(settings)
    raise ValueError(f"unknown embedder: {name}")


# ── suites ───────────────────────────────────────────────────────────
def load_golden(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def build_library(
    golden: dict[str, Any],
    embeddings: Embeddings,
    workdir: Path,
    source_dir: Path | None = None,
) -> tuple[Library, list[str]]:
    """Index a corpus into a throwaway index and return ``(library, names)``.

    Defaults to the committed fixtures. Pass ``source_dir`` to evaluate a real
    library instead — the documents are copied into a temp directory, so
    running the harness never mutates what the user is working with.
    """
    corpus_dir = Path(source_dir) if source_dir is not None else HERE / "corpus"
    names = golden.get("corpus") or [path.name for path in sorted(corpus_dir.glob("*.pdf"))]
    if not names:
        raise FileNotFoundError(f"no PDFs found in {corpus_dir}")

    library = Library(
        embeddings=embeddings,
        library_dir=workdir / "library",
        index_dir=workdir / "index",
        collection_name="gmc_eval",
    )
    for name in names:
        source = corpus_dir / name
        if not source.is_file():
            raise FileNotFoundError(f"corpus fixture missing: {source}")
        library.ingest_file(source)
    return library, names


def run_retrieval(library: Library, golden: dict[str, Any], k: int) -> list[RetrievalRow]:
    rows: list[RetrievalRow] = []
    for item in golden["questions"]:
        if not item["answerable"]:
            continue
        expected = (item["expect"]["document"], int(item["expect"]["page"]))
        hits = library.search(item["question"], k=k)
        found = [(hit.document, hit.page) for hit in hits]
        rows.append(
            RetrievalRow(
                id=item["id"],
                question=item["question"],
                expected=expected,
                found=found,
                rank=first_relevant_rank(found, expected),
            )
        )
    return rows


def run_answers(
    library: Library, golden: dict[str, Any], k: int, settings: Settings
) -> list[AnswerRow]:
    pipeline = build_pipeline(library.retriever(k), settings)
    rows: list[AnswerRow] = []
    for item in golden["questions"]:
        started = time.perf_counter()
        answer, sources = pipeline.answer(item["question"])
        elapsed = time.perf_counter() - started

        available = [source.index for source in sources]
        report = citation_report(answer, available)
        citations = [(source.document, source.page) for source in sources]
        expect = item.get("expect") or {}

        rows.append(
            AnswerRow(
                id=item["id"],
                question=item["question"],
                answerable=bool(item["answerable"]),
                answer=answer,
                refused=answer.strip() == REFUSAL_MESSAGE,
                citations=citations,
                expected=(expect["document"], int(expect["page"])) if expect else None,
                fact=expect.get("fact"),
                latency_s=elapsed,
                invalid_citations=report["invalid"],
            )
        )
    return rows


# ── reporting ────────────────────────────────────────────────────────
def render(
    corpus: list[str],
    embedder: str,
    k: int,
    retrieval: dict[str, Any],
    answers: dict[str, Any] | None,
    rows: list[AnswerRow] | None = None,
) -> str:
    lines = [
        f"corpus      {', '.join(corpus)}",
        f"embedder    {embedder}    top_k {k}",
        "",
        "RETRIEVAL",
        f"  answerable Qs      {retrieval['questions']}",
        f"  recall@{k}           {retrieval['recall_at_k']:.2%}",
        f"  MRR                {retrieval['mrr']:.4f}",
        f"  hit@1              {retrieval['hit_at_1']:.2%}",
    ]
    if retrieval.get("misses"):
        lines.append(f"  missed             {', '.join(retrieval['misses'])}")

    if answers is None:
        lines += ["", "ANSWERS    not run (pass --live to spend generation calls)"]
        return "\n".join(lines)

    lines += [
        "",
        "ANSWERS",
        f"  all Qs             {answers['questions']}",
        f"  refusal accuracy   {answers['refusal_accuracy']:.2%}",
        f"  fact recall        {answers['fact_recall']:.2%}",
        f"  cited right page   {answers['cited_expected_page']:.2%}",
        f"  latency p50 / p95  {answers['latency_p50_s']:.2f}s / {answers['latency_p95_s']:.2f}s",
    ]
    if answers["false_refusals"]:
        lines.append(f"  false refusals     {', '.join(answers['false_refusals'])}")
    if answers["false_answers"]:
        lines.append(f"  answered anyway    {', '.join(answers['false_answers'])}")
    if answers["invalid_citations"]:
        lines.append(f"  dangling citations {answers['invalid_citations']}")

    if rows:
        lines += ["", "PER QUESTION"]
        for row in rows:
            if row.refused:
                lines.append(f"  {row.id:26s} {'refused':12s} {'-':9s} {row.latency_s:5.2f}s")
                continue
            verdict = "fact=ok" if row.fact_present else "fact=MISS"
            page = "page=ok" if row.cited_expected_page else "page=MISS"
            lines.append(f"  {row.id:26s} {verdict:12s} {page:9s} {row.latency_s:5.2f}s")
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval.runner", description="Evaluate retrieval and answer quality."
    )
    parser.add_argument("--embedder", choices=["local", "gemini", "hash"], default="local")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument(
        "--library-dir",
        type=Path,
        default=None,
        help="evaluate the PDFs in this directory instead of the fixtures",
    )
    parser.add_argument("--k", type=int, default=None, help="top-k (default: golden file)")
    parser.add_argument("--live", action="store_true", help="also run the answer suite")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--json-out", type=Path, default=None, help="write report JSON here")
    parser.add_argument("--min-recall", type=float, default=0.0)
    parser.add_argument("--min-refusal", type=float, default=0.0)
    parser.add_argument(
        "--index-cache",
        type=Path,
        default=None,
        help="reuse a persistent index across runs (default: .cache/eval/<embedder>)",
    )
    parser.add_argument(
        "--fresh", action="store_true", help="discard the cached index and re-embed"
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    golden = load_golden(args.golden)
    k = int(args.k or golden.get("top_k") or 5)
    settings = get_settings()

    if args.live and not settings.has_api_key:
        print("error: --live needs GOOGLE_API_KEY (see .env.example)", file=sys.stderr)
        return 2

    embeddings = make_embeddings(args.embedder, settings)

    # A stable index per embedder keeps repeat runs free: ingestion is
    # content-addressed, so unchanged documents cause no embedding calls. It is
    # deliberately outside data/index so evaluation never touches the real
    # library.
    cache_dir = args.index_cache or DEFAULT_CACHE / args.embedder
    if args.fresh and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    library, names = build_library(
        golden, embeddings, cache_dir, source_dir=args.library_dir
    )
    retrieval_rows = run_retrieval(library, golden, k)
    retrieval = summarize_retrieval(retrieval_rows, k)

    answer_rows = run_answers(library, golden, k, settings) if args.live else None
    answers = summarize_answers(answer_rows) if answer_rows else None

    report = {
        "embedder": args.embedder,
        "k": k,
        "corpus": names,
        "retrieval": retrieval,
        "answers": answers,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render(names, args.embedder, k, retrieval, answers, answer_rows))

    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    failures: list[str] = []
    if retrieval["recall_at_k"] < args.min_recall:
        failures.append(
            f"recall@{k} {retrieval['recall_at_k']:.2%} < required {args.min_recall:.2%}"
        )
    if answers and answers["refusal_accuracy"] < args.min_refusal:
        failures.append(
            f"refusal accuracy {answers['refusal_accuracy']:.2%} < required "
            f"{args.min_refusal:.2%}"
        )
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
