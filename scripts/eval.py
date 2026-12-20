"""Retrieval evaluation — does search put the right page in the top k?

Free to run: uses the local embedding model, no LLM calls. Builds a throwaway Chroma collection per
setting (your real data/chroma is not touched). Run from the repo root:
    backend/.venv/bin/python scripts/eval.py

Metrics per setting:
    hit@1  right page ranked first        hit@3  right page anywhere in the top 3
    MRR    mean of 1/rank of the first right chunk (1.0 = always first, 0 = never in top 3)
"""

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from chromadb.config import Settings as ChromaSettings  # noqa: E402
from langchain_chroma import Chroma  # noqa: E402

from app.ingest import index_pdf  # noqa: E402
from app.llm import get_embeddings  # noqa: E402
from app.rag import search  # noqa: E402

SETTINGS = [  # (chunk_size, chunk_overlap, query_prefix)
    (1000, 150, True),
    (1000, 150, False),
    (300, 50, True),
    (300, 50, False),
]
K = 3


def evaluate(pdf: Path, questions: list[dict], chunk_size: int, overlap: int, prefix: bool) -> dict:
    """Index the PDF with one setting into a temp collection and score every question."""
    embeddings = get_embeddings()
    embeddings.query_prefix = prefix
    with tempfile.TemporaryDirectory() as tmp:
        store = Chroma(
            collection_name="eval",
            embedding_function=embeddings,
            persist_directory=tmp,
            collection_metadata={"hnsw:space": "cosine"},
            client_settings=ChromaSettings(anonymized_telemetry=False),
        )
        n_chunks = index_pdf(pdf, chunk_size, overlap, store=store)
        ranks = []  # rank of the first chunk from the expected page, or None if not in top K
        for item in questions:
            pages = [doc.metadata["page"] for doc, _ in search(item["question"], k=K, store=store)]
            ranks.append(pages.index(item["page"]) + 1 if item["page"] in pages else None)
    n = len(questions)
    return {
        "chunks": n_chunks,
        "hit@1": sum(r == 1 for r in ranks) / n,
        f"hit@{K}": sum(r is not None for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "ranks": ranks,
    }


def main() -> None:
    """Score every setting and print a comparison table plus per-question ranks."""
    eval_set = json.loads((REPO_ROOT / "scripts" / "eval_set.json").read_text())
    pdf, questions = REPO_ROOT / eval_set["document"], eval_set["questions"]
    print(f"{len(questions)} questions on {pdf.name}\n")
    print(f"{'chunk/overlap':<14}{'prefix':<8}{'chunks':>7}{'hit@1':>8}{'hit@3':>8}{'MRR':>7}")

    results = {}
    for size, overlap, prefix in SETTINGS:
        r = evaluate(pdf, questions, size, overlap, prefix)
        results[(size, overlap, prefix)] = r
        print(
            f"{f'{size}/{overlap}':<14}{'on' if prefix else 'off':<8}{r['chunks']:>7}"
            f"{r['hit@1']:>8.0%}{r[f'hit@{K}']:>8.0%}{r['mrr']:>7.2f}"
        )

    print("\nRank of the right page per question (- = not in top 3):")
    for i, item in enumerate(questions):
        ranks = " ".join(f"{results[s]['ranks'][i] or '-':>3}" for s in SETTINGS)
        print(f"  {ranks}   {item['question']}")


if __name__ == "__main__":
    main()
