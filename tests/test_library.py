"""Library tests.

Everything runs offline: fixtures in ``conftest.py`` provide a deterministic hash
embedder and a fake PDF reader, so no API key, no network, and no fixture PDFs
are needed.
"""

import pytest

from getmecontext.errors import LibraryError, PDFLoadError


def test_ingest_reports_pages_and_chunks(make_pdf, make_library):
    library = make_library()
    path = make_pdf("handbook.pdf", pages=["Submit by 15 May.", "Office hours are Fridays."])

    info, changed = library.ingest_file(path)

    assert changed is True
    assert info.name == "handbook.pdf"
    assert info.pages == 2
    assert info.chunks == 2
    assert library.count_chunks() == 2


def test_reingesting_an_unchanged_file_makes_no_embeddings(make_pdf, make_library):
    library = make_library()
    path = make_pdf("handbook.pdf")
    first, _ = library.ingest_file(path)

    second, changed = library.ingest_file(path)

    assert changed is False
    assert second.chunks == first.chunks
    assert library.count_chunks() == first.chunks


def test_reingesting_changed_content_replaces_chunks(make_pdf, make_library):
    library = make_library()
    path = make_pdf("handbook.pdf", pages=["one", "two"])
    library.ingest_file(path)

    make_pdf("handbook.pdf", pages=["one", "two", "three"])
    info, changed = library.ingest_file(path)

    assert changed is True
    assert info.pages == 3
    assert library.count_chunks() == 3
    assert len(library.documents()) == 1


def test_inventory_reflects_indexed_documents(make_pdf, make_library):
    library = make_library()
    library.ingest_file(make_pdf("a.pdf", pages=["alpha"]))
    library.ingest_file(make_pdf("b.pdf", pages=["beta", "gamma"]))

    documents = library.documents()

    assert [d.name for d in documents] == ["a.pdf", "b.pdf"]
    assert [d.pages for d in documents] == [1, 2]
    assert library.stats()["documents"] == 2
    assert library.stats()["pages"] == 3


def test_search_returns_one_based_pages_and_bounded_scores(make_pdf, make_library):
    library = make_library()
    library.ingest_file(
        make_pdf("handbook.pdf", pages=["Office hours are Fridays.", "Submit by 15 May."])
    )

    hits = library.search("Office hours", k=2)

    assert hits
    assert all(1 <= hit.page <= 2 for hit in hits)
    assert all(0.0 <= hit.score <= 1.0 for hit in hits)
    assert hits[0].document == "handbook.pdf"


def test_search_can_be_scoped_to_one_document(make_pdf, make_library):
    library = make_library()
    library.ingest_file(make_pdf("a.pdf", pages=["deadline alpha"]))
    library.ingest_file(make_pdf("b.pdf", pages=["deadline beta"]))

    hits = library.search("deadline", k=5, document="b.pdf")

    assert hits
    assert {hit.document for hit in hits} == {"b.pdf"}


def test_search_on_unknown_document_lists_what_is_available(make_pdf, make_library):
    library = make_library()
    library.ingest_file(make_pdf("a.pdf", pages=["text"]))

    with pytest.raises(LibraryError, match="Unknown document"):
        library.search("text", document="missing.pdf")


def test_search_on_empty_library_returns_nothing(make_library):
    assert make_library().search("anything") == []


def test_read_page_returns_authoritative_page_text(make_pdf, make_library):
    library = make_library()
    library.ingest_file(make_pdf("handbook.pdf", pages=["first page", "second page"]))

    assert library.read_page("handbook.pdf", 2) == "second page"


def test_read_page_rejects_out_of_range_pages(make_pdf, make_library):
    library = make_library()
    library.ingest_file(make_pdf("handbook.pdf", pages=["only page"]))

    with pytest.raises(PDFLoadError, match="out of range"):
        library.read_page("handbook.pdf", 9)


@pytest.mark.parametrize("name", ["../../etc/passwd", "/etc/passwd", "..", ""])
def test_document_names_cannot_escape_the_library(name, make_pdf, make_library):
    library = make_library()
    library.ingest_file(make_pdf("a.pdf", pages=["text"]))

    with pytest.raises(LibraryError):
        library.search("text", document=name)


def test_remove_deletes_chunks_and_file(make_pdf, make_library):
    library = make_library()
    library.ingest_file(make_pdf("a.pdf", pages=["text"]))

    assert library.remove("a.pdf") is True
    assert library.count_chunks() == 0
    assert not (library.library_dir / "a.pdf").exists()
    assert library.documents() == []


def test_clear_empties_the_library(make_pdf, make_library):
    library = make_library()
    library.ingest_file(make_pdf("a.pdf", pages=["one"]))
    library.ingest_file(make_pdf("b.pdf", pages=["two"]))

    removed = library.clear()

    assert sorted(removed) == ["a.pdf", "b.pdf"]
    assert library.count_chunks() == 0
    assert library.documents() == []


def test_rebuild_rederives_the_index_from_disk(make_pdf, make_library, tmp_path):
    library = make_library()
    library.ingest_file(make_pdf("a.pdf", pages=["one", "two"]))
    assert library.count_chunks() == 2

    # A brand-new index directory over the same PDF folder must recover the
    # collection from the files alone: the index is a cache, not the truth.
    fresh = make_library(index_dir=tmp_path / "index-rebuilt")
    assert fresh.count_chunks() == 0

    results = fresh.rebuild()

    assert [info.name for info, _ in results] == ["a.pdf"]
    assert fresh.count_chunks() == 2


def test_retriever_returns_documents_for_the_pipeline(make_pdf, make_library):
    library = make_library()
    library.ingest_file(make_pdf("a.pdf", pages=["the deadline is 15 May"]))

    documents = library.retriever(k=1).invoke("deadline")

    assert len(documents) == 1
    assert documents[0].metadata["source"] == "a.pdf"
