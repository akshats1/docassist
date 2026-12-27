"""Ingestion: loading, splitting, chunk IDs and idempotent storage."""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from pypdf import PdfWriter

from app.ingest import add_section_headers, chunk_ids, clean_pages, index_pdf, load_pdf, split_documents


def test_load_pdf_returns_one_document_per_page_with_1_based_pages(sample_pdf: Path) -> None:
    pages = load_pdf(sample_pdf)

    assert [p.metadata["page"] for p in pages] == [1, 2, 3, 4, 5]
    assert all(p.metadata["document"] == "sample_qc_manual.pdf" for p in pages)
    assert "Nonconforming material" in pages[2].page_content


def test_load_pdf_skips_pages_without_text(tmp_path: Path) -> None:
    blank = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)  # like a scanned page: no text layer
    writer.write(blank)

    assert load_pdf(blank) == []


def test_split_documents_respects_size_and_keeps_page_metadata(sample_pdf: Path) -> None:
    chunks = split_documents(load_pdf(sample_pdf), chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 5  # pages are 480-704 chars, so they must be split
    assert all(len(c.page_content) <= 300 for c in chunks)
    assert all(c.metadata["document"] == "sample_qc_manual.pdf" and 1 <= c.metadata["page"] <= 5 for c in chunks)


def test_chunk_ids_are_stable_unique_and_restart_per_page() -> None:
    chunks = [
        Document(page_content="a", metadata={"document": "m.pdf", "page": 1}),
        Document(page_content="b", metadata={"document": "m.pdf", "page": 1}),
        Document(page_content="c", metadata={"document": "m.pdf", "page": 2}),
    ]

    assert chunk_ids(chunks) == ["m.pdf:p1:c0", "m.pdf:p1:c1", "m.pdf:p2:c0"]


def test_index_pdf_twice_does_not_duplicate_chunks(sample_pdf: Path, fake_store: Chroma) -> None:
    first = index_pdf(sample_pdf, chunk_size=300, chunk_overlap=50, store=fake_store)
    second = index_pdf(sample_pdf, chunk_size=300, chunk_overlap=50, store=fake_store)

    assert first == second
    assert fake_store._collection.count() == first  # replaced, not appended


def test_reindexing_with_bigger_chunks_removes_old_chunks(sample_pdf: Path, fake_store: Chroma) -> None:
    index_pdf(sample_pdf, chunk_size=300, chunk_overlap=50, store=fake_store)
    count = index_pdf(sample_pdf, chunk_size=1000, chunk_overlap=150, store=fake_store)

    assert fake_store._collection.count() == count == 5  # no leftovers from the 300-char run


def _page(n: int, body: str) -> Document:
    text = f"ACME Quality Handbook Rev C\n{body}\nPage {n} of 3 - printed copies are uncontrolled"
    return Document(page_content=text, metadata={"document": "h.pdf", "page": n})


def test_clean_pages_removes_running_headers_and_page_numbers() -> None:
    pages = [_page(1, "1. Scope\nWho this applies to."), _page(2, "2. Audits\nEvery 2 years."), _page(3, "3. Glossary")]

    cleaned = clean_pages(pages)

    assert [p.page_content for p in cleaned] == [
        "1. Scope\nWho this applies to.",
        "2. Audits\nEvery 2 years.",
        "3. Glossary",
    ]
    assert [p.metadata["page"] for p in cleaned] == [1, 2, 3]


def test_clean_pages_leaves_short_documents_alone() -> None:
    pages = [_page(1, "Only page one."), _page(2, "And page two.")]  # 2 pages: nothing repeats reliably

    assert clean_pages(pages) == pages


def test_add_section_headers_gives_later_chunks_their_page_heading() -> None:
    page = Document(
        page_content="8. Review board\nMeets on Tuesday. Decides in 24 hours.",
        metadata={"page": 8, "document": "h.pdf"},
    )
    chunks = [
        Document(page_content="8. Review board\nMeets on Tuesday.", metadata=dict(page.metadata)),
        Document(page_content="Decides in 24 hours.", metadata=dict(page.metadata)),
    ]

    result = add_section_headers(chunks, [page])

    assert [c.page_content for c in result] == [
        "8. Review board\nMeets on Tuesday.",
        "8. Review board\nDecides in 24 hours.",
    ]
