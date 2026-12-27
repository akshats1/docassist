"""Whole-document summaries: page markers and the size limit (no LLM needed)."""

from langchain_core.documents import Document

from app.summary import document_text


def pages(*lengths: int) -> list[Document]:
    return [Document(page_content="a" * n, metadata={"page": i}) for i, n in enumerate(lengths, start=1)]


def test_document_text_marks_every_page() -> None:
    text, used, truncated = document_text(pages(10, 10), max_chars=1000)

    assert text == "[Page 1]\n" + "a" * 10 + "\n\n[Page 2]\n" + "a" * 10
    assert (used, truncated) == (2, False)


def test_document_text_stops_before_the_limit_and_says_so() -> None:
    text, used, truncated = document_text(pages(100, 100, 100), max_chars=250)  # each block is 109 chars

    assert "[Page 2]" in text and "[Page 3]" not in text
    assert (used, truncated) == (2, True)


def test_document_text_keeps_the_start_of_one_huge_page() -> None:
    text, used, truncated = document_text(pages(500), max_chars=100)

    assert text.startswith("[Page 1]\n") and len(text) == 100
    assert (used, truncated) == (1, True)
