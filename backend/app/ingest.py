"""Ingestion: load a PDF -> split into chunks -> embed -> store in Chroma.

Run from backend/:
    .venv/bin/python -m app.ingest tests/fixtures/sample_qc_manual.pdf          # show chunks
    .venv/bin/python -m app.ingest tests/fixtures/sample_qc_manual.pdf --store  # also index
"""

import os
import sys
import threading
from functools import lru_cache
from pathlib import Path

from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.llm import get_embeddings, repo_path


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


_vectorstore_lock = threading.Lock()


def get_vectorstore() -> Chroma:
    """Return the shared Chroma store. The lock stops parallel threads (e.g. .batch()) opening it twice."""
    with _vectorstore_lock:
        return _open_vectorstore()


@lru_cache
def _open_vectorstore() -> Chroma:
    """Open (or create) the persistent Chroma collection, using cosine distance."""
    return Chroma(
        collection_name=os.getenv("CHROMA_COLLECTION", "docassist"),
        embedding_function=get_embeddings(),
        persist_directory=str(repo_path(os.getenv("CHROMA_DIR", "data/chroma"))),
        collection_metadata={"hnsw:space": "cosine"},
        client_settings=ChromaSettings(anonymized_telemetry=False),
    )


def chunk_ids(chunks: list[Document]) -> list[str]:
    """Stable IDs like 'manual.pdf:p3:c0' (document, page, chunk number within the page)."""
    ids, counters = [], {}
    for chunk in chunks:
        key = (chunk.metadata["document"], chunk.metadata["page"])
        counters[key] = counters.get(key, -1) + 1
        ids.append(f"{key[0]}:p{key[1]}:c{counters[key]}")
    return ids


def index_pdf(path: str | Path, chunk_size: int = 1000, chunk_overlap: int = 150, store: Chroma | None = None) -> int:
    """Load, split, embed and store a PDF. Re-indexing replaces its old chunks. Returns chunk count."""
    chunks = split_documents(load_pdf(path), chunk_size, chunk_overlap)
    store = store or get_vectorstore()
    store.delete(where={"document": Path(path).name})  # idempotent: no duplicates on re-upload
    store.add_documents(chunks, ids=chunk_ids(chunks))
    return len(chunks)


def main() -> None:
    """Usage: python -m app.ingest <pdf> [chunk_size] [chunk_overlap] [--store]."""
    args = [a for a in sys.argv[1:] if a != "--store"]
    path = args[0]
    chunk_size = int(args[1]) if len(args) > 1 else 1000
    chunk_overlap = int(args[2]) if len(args) > 2 else 150

    pages = load_pdf(path)
    chunks = split_documents(pages, chunk_size, chunk_overlap)
    print(f"{len(pages)} pages -> {len(chunks)} chunks (chunk_size={chunk_size}, overlap={chunk_overlap})\n")
    for i, chunk in enumerate(chunks, start=1):
        text = chunk.page_content.replace("\n", " ")
        print(
            f"#{i:<2} page {chunk.metadata['page']} | {len(chunk.page_content):>4} chars | {text[:55]}...{text[-35:]}"
        )

    if "--store" in sys.argv:
        count = index_pdf(path, chunk_size, chunk_overlap)
        print(f"\nStored {count} chunks. Collection now holds {get_vectorstore()._collection.count()} chunks.")


if __name__ == "__main__":
    main()
