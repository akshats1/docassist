"""Ingestion: load a PDF -> split into chunks (-> embed -> store).

Run from backend/:
    .venv/bin/python -m app.ingest tests/fixtures/sample_qc_manual.pdf
"""

import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def load_pdf(path: str | Path) -> list[Document]:
    """Read a PDF and return one Document per page that has text.

    Metadata uses 1-based page numbers, as a human reads them, for citations.
    """
    path = Path(path)
    reader = PdfReader(path)
    docs = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:  # scanned/image-only pages have no text layer; skip them
            docs.append(Document(page_content=text, metadata={"document": path.name, "page": page_number}))
    return docs


def split_documents(docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 150) -> list[Document]:
    """Split page Documents into overlapping chunks; each chunk keeps its page's metadata."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def main() -> None:
    """Usage: python -m app.ingest <pdf> [chunk_size] [chunk_overlap]. Prints every chunk."""
    path = sys.argv[1]
    chunk_size = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    chunk_overlap = int(sys.argv[3]) if len(sys.argv) > 3 else 150

    pages = load_pdf(path)
    chunks = split_documents(pages, chunk_size, chunk_overlap)
    print(f"{len(pages)} pages -> {len(chunks)} chunks (chunk_size={chunk_size}, overlap={chunk_overlap})\n")
    for i, chunk in enumerate(chunks, start=1):
        text = chunk.page_content.replace("\n", " ")
        print(f"#{i:<2} page {chunk.metadata['page']} | {len(chunk.page_content):>4} chars | {text[:55]}...{text[-35:]}")


if __name__ == "__main__":
    main()
