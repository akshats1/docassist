"""Retrieval evaluation — does search put the right page in the top k?

Free to run: uses the local embedding model, no LLM calls. Builds a throwaway Chroma collection per
strategy (your real data/chroma is not touched). Run from the repo root:
    backend/.venv/bin/python scripts/eval.py

Two question sets:
    eval_set.json       5-page sample manual (clean pages, easy: even random retrieval does well)
    eval_handbook.json  20-page handbook with a running header/footer and overlapping topics (realistic)

Strategies combine chunk size/overlap with two ingest options:
    clean    remove running headers/footers (lines that repeat on most pages)
    headers  start every chunk with its page's section heading (contextual chunk headers)

Metrics:
    hit@1  a right page ranked first        hit@3  a right page anywhere in the top 3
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

EVAL_SETS = ["eval_set.json", "eval_handbook.json"]
STRATEGIES = [  # (name, chunk_size, chunk_overlap, clean, headers)
    ("baseline", 1000, 150, False, False),
    ("clean", 1000, 150, True, False),
    ("clean+headers", 1000, 150, True, True),
    ("baseline", 500, 100, False, False),
    ("clean+headers", 500, 100, True, True),
    ("baseline", 300, 50, False, False),
    ("clean+headers", 300, 50, True, True),
]
K = 3


def evaluate(pdf: Path, questions: list[dict], size: int, overlap: int, clean: bool, headers: bool) -> dict:
    """Index the PDF with one strategy into a temp collection and score every question."""
    with tempfile.TemporaryDirectory() as tmp:
        store = Chroma(
            collection_name="eval",
            embedding_function=get_embeddings(),
            persist_directory=tmp,
            collection_metadata={"hnsw:space": "cosine"},
            client_settings=ChromaSettings(anonymized_telemetry=False),
        )
        n_chunks = index_pdf(pdf, size, overlap, store=store, clean=clean, headers=headers)
        ranks = []  # rank of the first chunk from an expected page, or None if not in the top K
        for item in questions:
            expected = set(item.get("pages") or [item["page"]])
            pages = [doc.metadata["page"] for doc, _ in search(item["question"], k=K, store=store)]
            ranks.append(next((i + 1 for i, page in enumerate(pages) if page in expected), None))
    n = len(questions)
    return {
        "chunks": n_chunks,
        "hit@1": sum(r == 1 for r in ranks) / n,
        f"hit@{K}": sum(r is not None for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "ranks": ranks,
    }


def main() -> None:
    """Score every strategy on every question set; print comparison tables and per-question ranks."""
    for set_file in EVAL_SETS:
        eval_set = json.loads((REPO_ROOT / "scripts" / set_file).read_text())
        pdf, questions = REPO_ROOT / eval_set["document"], eval_set["questions"]
        print(f"\n== {set_file}: {len(questions)} questions on {pdf.name}")
        print(f"{'strategy':<15}{'chunk/overlap':<15}{'chunks':>7}{'hit@1':>8}{'hit@3':>8}{'MRR':>7}")
        results = []
        for name, size, overlap, clean, headers in STRATEGIES:
            r = evaluate(pdf, questions, size, overlap, clean, headers)
            results.append(r)
            print(
                f"{name:<15}{f'{size}/{overlap}':<15}{r['chunks']:>7}"
                f"{r['hit@1']:>8.0%}{r[f'hit@{K}']:>8.0%}{r['mrr']:>7.2f}"
            )
        print("Rank of a right page per question, one column per strategy above (- = not in top 3):")
        for i, item in enumerate(questions):
            ranks = " ".join(f"{r['ranks'][i] or '-':>2}" for r in results)
            print(f"  {ranks}   {item['question']}")


if __name__ == "__main__":
    main()
