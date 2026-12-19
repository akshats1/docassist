"""Retrieval-augmented generation: retrieval, prompt and LLM chain.

Run from backend/ (after indexing a PDF with `python -m app.ingest <pdf> --store`):
    .venv/bin/python -m app.rag "What happens to rejected lots?"
"""

import os
import sys

from langchain_core.documents import Document

from app.ingest import get_vectorstore


def search(query: str, k: int | None = None) -> list[tuple[Document, float]]:
    """Return the k chunks most similar to the query, with cosine similarity (1 = same meaning)."""
    k = k or int(os.getenv("RETRIEVAL_K", "4"))
    results = get_vectorstore().similarity_search_with_score(query, k=k)
    # Chroma returns cosine *distance* (0 = identical); convert to similarity for readability.
    return [(doc, 1 - distance) for doc, distance in results]


def main() -> None:
    """Print the top chunks for the question given on the command line."""
    query = sys.argv[1]
    print(f"Q: {query}\n")
    for doc, score in search(query, k=3):
        text = doc.page_content.replace("\n", " ")
        print(f"  {score:.3f} | {doc.metadata['document']} p{doc.metadata['page']} | {text[:90]}...")


if __name__ == "__main__":
    main()
