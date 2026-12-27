"""Ingestion: load a PDF -> split into chunks -> embed -> store in Chroma.

Run from backend/:
    .venv/bin/python -m app.ingest tests/fixtures/sample_qc_manual.pdf          # show chunks
    .venv/bin/python -m app.ingest tests/fixtures/sample_qc_manual.pdf --store  # also index
"""

import re
import sys
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path

from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import get_settings
from app.llm import get_embeddings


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


def _line_key(line: str) -> str:
    """Compare lines ignoring digits and case, so 'Page 3 of 20' and 'Page 8 of 20' count as the same line."""
    return re.sub(r"\d+", "#", line.strip().lower())


def clean_pages(docs: list[Document], share: float = 0.6, min_pages: int = 3) -> list[Document]:
    """Remove running headers/footers: lines that repeat on at least `share` of the pages.

    That boilerplate (document title, 'Page 3 of 20', 'Controlled copy') lands in every chunk and makes unrelated
    chunks look alike to the embedding model. Short documents are left alone: with 1-2 pages nothing repeats
    reliably.
    """
    if len(docs) < min_pages:
        return docs
    lines_per_page = [{_line_key(ln) for ln in doc.page_content.splitlines() if ln.strip()} for doc in docs]
    counts = Counter(key for page_lines in lines_per_page for key in page_lines)
    repeated = {key for key, n in counts.items() if n >= share * len(docs)}
    cleaned = []
    for doc in docs:
        text = "\n".join(ln for ln in doc.page_content.splitlines() if ln.strip() and _line_key(ln) not in repeated)
        if text.strip():
            cleaned.append(Document(page_content=text.strip(), metadata=dict(doc.metadata)))
    return cleaned


def page_heading(text: str, max_chars: int = 70) -> str:
    """The page's first line if it is short enough to be a section title (e.g. '8. Material Review Board')."""
    lines = text.strip().splitlines()
    first = lines[0].strip() if lines else ""
    return first if 0 < len(first) <= max_chars else ""


def add_section_headers(chunks: list[Document], pages: list[Document]) -> list[Document]:
    """Contextual chunk headers: start every chunk with its page's heading.

    The first chunk of a page already starts with it; later chunks lose it when the page is split. With the
    heading in front, a chunk from the middle of a page still 'says' which section it belongs to.
    """
    headings = {(p.metadata["document"], p.metadata["page"]): page_heading(p.page_content) for p in pages}
    result = []
    for chunk in chunks:
        heading = headings.get((chunk.metadata["document"], chunk.metadata["page"]), "")
        text = chunk.page_content
        if heading and not text.startswith(heading):
            text = f"{heading}\n{text}"
        result.append(Document(page_content=text, metadata=dict(chunk.metadata)))
    return result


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
    settings = get_settings()
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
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


def index_pdf(
    path: str | Path,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    store: Chroma | None = None,
    clean: bool = True,  # measured: no retrieval cost; cleaner quotes and fewer tokens (scripts/eval.py)
    headers: bool = False,  # measured: helps only small chunks, and not consistently -> off by default
) -> int:
    """Load, (clean,) split, (add section headers,) embed and store a PDF. Re-indexing replaces its old chunks.

    Returns the chunk count; 0 means the PDF has no extractable text (nothing is changed then).
    """
    settings = get_settings()
    pages = load_pdf(path)
    if clean:
        pages = clean_pages(pages)
    chunks = split_documents(pages, chunk_size or settings.chunk_size, chunk_overlap or settings.chunk_overlap)
    if headers:
        chunks = add_section_headers(chunks, pages)
    if not chunks:
        return 0
    store = store or get_vectorstore()
    store.delete(where={"document": Path(path).name})  # idempotent: no duplicates on re-upload
    store.add_documents(chunks, ids=chunk_ids(chunks))
    return len(chunks)


def list_documents(store: Chroma | None = None) -> dict[str, int]:
    """Indexed documents and their chunk counts, read from the vector store (the source of truth)."""
    metadatas = (store or get_vectorstore()).get(include=["metadatas"])["metadatas"]
    return dict(sorted(Counter(m["document"] for m in metadatas).items()))


def delete_document(name: str, store: Chroma | None = None) -> int:
    """Remove all chunks of one document. Returns how many chunks were removed (0 = not found)."""
    store = store or get_vectorstore()
    count = list_documents(store).get(name, 0)
    if count:
        store.delete(where={"document": name})
    return count


def main() -> None:
    """Usage: python -m app.ingest <pdf> [chunk_size] [chunk_overlap] [--store]."""
    args = [a for a in sys.argv[1:] if a != "--store"]
    path = args[0]
    settings = get_settings()
    chunk_size = int(args[1]) if len(args) > 1 else settings.chunk_size
    chunk_overlap = int(args[2]) if len(args) > 2 else settings.chunk_overlap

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
