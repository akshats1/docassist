"""Retrieval evaluation — does search put the right page in the top k?

Free to run: uses the local embedding model, no LLM calls. Builds a throwaway Chroma collection per
strategy (your real data/chroma is not touched). Run from the repo root:
    backend/.venv/bin/python scripts/eval.py             # production settings: metrics + per-question ranks
    backend/.venv/bin/python scripts/eval.py --compare   # all chunking strategies side by side
    backend/.venv/bin/python scripts/eval.py --rerank    # two-stage retrieval with each candidate reranker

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
from app.rag import retrieve, search  # noqa: E402

EVAL_SETS = ["eval_set.json", "eval_handbook.json"]
PRODUCTION = ("production", 1000, 150, True, False)  # chunk size/overlap from .env, clean on, headers off (ingest.py)
STRATEGIES = [  # (name, chunk_size, chunk_overlap, clean, headers), compared with --compare
    ("baseline", 1000, 150, False, False),
    ("clean", 1000, 150, True, False),
    ("clean+headers", 1000, 150, True, True),
    ("baseline", 500, 100, False, False),
    ("clean+headers", 500, 100, True, True),
    ("baseline", 300, 50, False, False),
    ("clean+headers", 300, 50, True, True),
]
K = 3


def load_set(set_file: str) -> tuple[Path, list[dict]]:
    """A question set: the PDF and its questions (pages = right pages; answerable=false = must be refused)."""
    eval_set = json.loads((REPO_ROOT / "scripts" / set_file).read_text())
    return REPO_ROOT / eval_set["document"], eval_set["questions"]


def evaluate(
    pdf: Path, questions: list[dict], size: int, overlap: int, clean: bool, headers: bool, production: bool = False
) -> dict:
    """Index the PDF with one strategy into a temp collection and score every question.

    hit@k and MRR use answerable questions only (unanswerable ones have no right page); every question also gets
    its top-1 similarity score, to compare answerable vs unanswerable.
    """
    with tempfile.TemporaryDirectory() as tmp:
        store = Chroma(
            collection_name="eval",
            embedding_function=get_embeddings(),
            persist_directory=tmp,
            collection_metadata={"hnsw:space": "cosine"},
            client_settings=ChromaSettings(anonymized_telemetry=False),
        )
        n_chunks = index_pdf(pdf, size, overlap, store=store, clean=clean, headers=headers)
        rows = []
        for item in questions:
            if production:  # what the app does: vector search + the configured reranker
                results = [(d, d.metadata["score"]) for d in retrieve(item["question"], k=K, store=store)]
            else:
                results = search(item["question"], k=K, store=store)
            pages = [doc.metadata["page"] for doc, _ in results]
            expected = set(item["pages"])
            rank = next((i + 1 for i, page in enumerate(pages) if page in expected), None)
            rows.append({**item, "rank": rank, "top_pages": pages, "top_score": results[0][1] if results else 0.0})
    answerable = [r for r in rows if r["answerable"]]
    n = len(answerable)
    return {
        "chunks": n_chunks,
        "hit@1": sum(r["rank"] == 1 for r in answerable) / n,
        f"hit@{K}": sum(r["rank"] is not None for r in answerable) / n,
        "mrr": sum(1 / r["rank"] for r in answerable if r["rank"]) / n,
        "rows": rows,
    }


def report_production() -> None:
    """Production settings: metrics per set and overall, per-question ranks and top-1 scores."""
    all_rows = []
    print(f"{'set':<22}{'answerable':>11}{'hit@1':>8}{'hit@3':>8}{'MRR':>7}")
    for set_file in EVAL_SETS:
        pdf, questions = load_set(set_file)
        r = evaluate(pdf, questions, *PRODUCTION[1:], production=True)
        all_rows += [{**row, "set": set_file} for row in r["rows"]]
        n = sum(q["answerable"] for q in questions)
        print(f"{set_file:<22}{n:>11}{r['hit@1']:>8.0%}{r[f'hit@{K}']:>8.0%}{r['mrr']:>7.2f}")
    answerable = [r for r in all_rows if r["answerable"]]
    n = len(answerable)
    hit1 = sum(r["rank"] == 1 for r in answerable) / n
    hit3 = sum(r["rank"] is not None for r in answerable) / n
    mrr = sum(1 / r["rank"] for r in answerable if r["rank"]) / n
    print(f"{'all':<22}{n:>11}{hit1:>8.0%}{hit3:>8.0%}{mrr:>7.2f}")

    print("\nPer question (rank of a right page in the top 3, - = missed; top-1 similarity):")
    for r in all_rows:
        rank = (r["rank"] or "-") if r["answerable"] else "n/a"
        print(f"  {str(rank):>4}  {r['top_score']:.2f}  {r['question']}")
    unanswerable = [r["top_score"] for r in all_rows if not r["answerable"]]
    if unanswerable:
        scores = sorted(r["top_score"] for r in answerable)
        print(
            f"\nTop-1 score: answerable {min(scores):.2f}-{max(scores):.2f} (median {scores[len(scores) // 2]:.2f}), "
            f"unanswerable {min(unanswerable):.2f}-{max(unanswerable):.2f}"
        )


def compare_strategies() -> None:
    """All strategies on every set (answerable questions), as used to pick the production settings."""
    for set_file in EVAL_SETS:
        pdf, questions = load_set(set_file)
        print(f"\n== {set_file}: {sum(q['answerable'] for q in questions)} answerable questions on {pdf.name}")
        print(f"{'strategy':<15}{'chunk/overlap':<15}{'chunks':>7}{'hit@1':>8}{'hit@3':>8}{'MRR':>7}")
        for name, size, overlap, clean, headers in STRATEGIES:
            r = evaluate(pdf, questions, size, overlap, clean, headers)
            print(
                f"{name:<15}{f'{size}/{overlap}':<15}{r['chunks']:>7}"
                f"{r['hit@1']:>8.0%}{r[f'hit@{K}']:>8.0%}{r['mrr']:>7.2f}"
            )


RERANKERS = [
    "Xenova/ms-marco-MiniLM-L-6-v2",
    "Xenova/ms-marco-MiniLM-L-12-v2",
    "jinaai/jina-reranker-v1-tiny-en",
    "jinaai/jina-reranker-v1-turbo-en",
]
CANDIDATES = 10  # stage 1: vector search returns this many; stage 2: the reranker re-orders them


def compare_rerankers() -> None:
    """Two-stage retrieval: top-CANDIDATES by vector search, re-ordered by each cross-encoder (answerable questions)."""
    import time

    from fastembed.rerank.cross_encoder import TextCrossEncoder

    from app.config import get_settings

    cache = str(get_settings().fastembed_cache_dir)
    sets = [(set_file, *load_set(set_file)) for set_file in EVAL_SETS]
    print(f"{'reranker':<36}{'hit@1':>7}{'hit@3':>7}{'MRR':>6}{'ms/query':>10}   per-question ranks")
    for model_name in [None, *RERANKERS]:
        model = TextCrossEncoder(model_name, cache_dir=cache) if model_name else None
        ranks, times = [], []
        for _set_file, pdf, questions in sets:
            with tempfile.TemporaryDirectory() as tmp:
                store = Chroma(
                    collection_name="eval",
                    embedding_function=get_embeddings(),
                    persist_directory=tmp,
                    collection_metadata={"hnsw:space": "cosine"},
                    client_settings=ChromaSettings(anonymized_telemetry=False),
                )
                index_pdf(pdf, *PRODUCTION[1:3], store=store, clean=True)
                for item in (q for q in questions if q["answerable"]):
                    docs = [doc for doc, _ in search(item["question"], k=CANDIDATES, store=store)]
                    if model:
                        start = time.perf_counter()
                        scores = list(model.rerank(item["question"], [d.page_content for d in docs]))
                        times.append((time.perf_counter() - start) * 1000)
                        docs = [d for _, d in sorted(zip(scores, docs, strict=True), key=lambda x: -x[0])]
                    pages = [d.metadata["page"] for d in docs[:K]]
                    ranks.append(next((i + 1 for i, page in enumerate(pages) if page in item["pages"]), None))
        n = len(ranks)
        hit1, hit3 = sum(r == 1 for r in ranks) / n, sum(r is not None for r in ranks) / n
        mrr = sum(1 / r for r in ranks if r) / n
        ms = f"{sorted(times)[len(times) // 2]:.0f}" if times else "-"
        print(
            f"{model_name or 'none (vector search only)':<36}{hit1:>7.0%}{hit3:>7.0%}{mrr:>6.2f}{ms:>10}   "
            + "".join(str(r) if r else "-" for r in ranks)
        )


if __name__ == "__main__":
    if "--rerank" in sys.argv:
        compare_rerankers()
    elif "--compare" in sys.argv:
        compare_strategies()
    else:
        report_production()
