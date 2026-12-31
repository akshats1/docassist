"""Answer evaluation: run the real /chat chain on every eval question (CALLS THE LLM: run by hand, not in CI).

Indexes each eval PDF into its own throwaway Chroma collection with the production settings (your data/chroma is not
touched; one store per set because the two test manuals overlap on purpose), then for each question records the
answer, `found`, cited pages, latency and tokens. Run from the repo root:
    backend/.venv/bin/python scripts/eval_answers.py                 # all questions (~1 LLM call each)
    backend/.venv/bin/python scripts/eval_answers.py --limit 3       # quick check

Reports:
    refusal accuracy   unanswerable questions refused + answerable questions not refused
    latency p50/p95    median and 95th-percentile time per question (p95 = the slow tail users notice)
    tokens + cost      average input/output tokens; cost at the given price per 1M tokens (the free tier costs $0;
                       the default prices are an ASSUMPTION for a paid Flash-Lite tier: override with --prices)

Each question gets one outcome (root cause first):
    hallucination   unanswerable, but answered
    retrieval_miss  answerable, but no right page among the RETRIEVAL_K chunks the model saw
    bad_refusal     answerable, right page retrieved, but refused
    off_target      answered, but cites none of the right pages
    ranking_error   right answer and citation, but the right page was not ranked first (a near miss)
    ok
"""

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from chromadb.config import Settings as ChromaSettings  # noqa: E402
from langchain_chroma import Chroma  # noqa: E402
from langchain_core.callbacks import get_usage_metadata_callback  # noqa: E402
from langchain_core.exceptions import ModelError  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.ingest import index_pdf  # noqa: E402
from app.llm import get_embeddings  # noqa: E402
from app.rag import build_rag_chain, retrieve  # noqa: E402

EVAL_SETS = ["eval_set.json", "eval_handbook.json"]
DEFAULT_PRICES = (0.10, 0.40)  # USD per 1M input / output tokens: an assumption, not a quote


def classify(item: dict, rank: int | None, found: bool, cited: set[int]) -> str:
    """One outcome per question, root cause first (see the module docstring)."""
    if not item["answerable"]:
        return "hallucination" if found else "ok"
    if rank is None:
        return "retrieval_miss"
    if not found:
        return "bad_refusal"
    if not cited & set(item["pages"]):
        return "off_target"
    return "ranking_error" if rank > 1 else "ok"


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile (p in 0-100)."""
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, round(p / 100 * len(ordered) + 0.5) - 1))]


def run_set(pdf: Path, questions: list[dict], start: int, total: int, pause: float) -> list[dict]:
    """Index one PDF into a temp store and run its questions through the real chain."""
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        store = Chroma(
            collection_name="eval",
            embedding_function=get_embeddings(),
            persist_directory=tmp,
            collection_metadata={"hnsw:space": "cosine"},
            client_settings=ChromaSettings(anonymized_telemetry=False),
        )
        index_pdf(pdf, store=store)
        chain = build_rag_chain(retriever=lambda q: retrieve(q, store=store))  # production retrieval (+ reranker)
        for i, item in enumerate(questions, start + 1):
            pages = [d.metadata["page"] for d in retrieve(item["question"], store=store)]  # what the model will see
            rank = next((n + 1 for n, page in enumerate(pages) if page in item["pages"]), None)
            for attempt in range(2):
                try:
                    with get_usage_metadata_callback() as usage:
                        began = time.perf_counter()
                        result = chain.invoke(item["question"])
                        seconds = time.perf_counter() - began
                    break
                except ModelError as err:
                    if attempt:
                        raise
                    print(f"  model error ({type(err).__name__}), retrying in 30 s")
                    time.sleep(30)
            cited = {s.page for s in result.sources}
            outcome = classify(item, rank, result.found, cited)
            rows.append(
                {
                    "question": item["question"],
                    "document": pdf.name,
                    "answerable": item["answerable"],
                    "pages": item["pages"],
                    "rank": rank,
                    "found": result.found,
                    "cited": sorted(cited),
                    "seconds": round(seconds, 2),
                    "tokens_in": sum(u.get("input_tokens", 0) for u in usage.usage_metadata.values()),
                    "tokens_out": sum(u.get("output_tokens", 0) for u in usage.usage_metadata.values()),
                    "outcome": outcome,
                    "answer": result.answer,
                }
            )
            print(f"{i:>3}/{total} {outcome:<15} {seconds:5.2f}s  {item['question']}")
            time.sleep(pause)
    return rows


def main() -> None:
    """Run every question through the real chain and print/save the report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions (0 = all)")
    parser.add_argument("--sleep", type=float, default=4.0, help="seconds between calls (free-tier rate limits)")
    parser.add_argument("--prices", type=float, nargs=2, default=DEFAULT_PRICES, metavar=("IN", "OUT"))
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "eval" / "answers.json")
    args = parser.parse_args()
    args.out = args.out.resolve()  # a relative --out is relative to where you run the script
    settings = get_settings()

    questions = []
    for set_file in EVAL_SETS:
        eval_set = json.loads((REPO_ROOT / "scripts" / set_file).read_text())
        questions += [{**q, "document": Path(eval_set["document"]).name} for q in eval_set["questions"]]
    questions = questions[: args.limit] if args.limit else questions

    rows = []
    for set_file in EVAL_SETS:
        pdf = REPO_ROOT / json.loads((REPO_ROOT / "scripts" / set_file).read_text())["document"]
        set_questions = [q for q in questions if q["document"] == pdf.name]
        if set_questions:
            rows += run_set(pdf, set_questions, start=len(rows), total=len(questions), pause=args.sleep)

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    latencies = [r["seconds"] for r in rows]
    avg_in = statistics.mean(r["tokens_in"] for r in rows)
    avg_out = statistics.mean(r["tokens_out"] for r in rows)
    cost = (avg_in * args.prices[0] + avg_out * args.prices[1]) / 1_000_000
    outcomes = {
        name: sum(r["outcome"] == name for r in rows)
        for name in ["ok", "retrieval_miss", "ranking_error", "hallucination", "off_target", "bad_refusal"]
    }
    summary = {
        "date": date.today().isoformat(),
        "commit": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO_ROOT
        ).stdout.strip(),
        "model": settings.llm_model,
        "settings": {
            "reranker": settings.reranker_model or None,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "retrieval_k": settings.retrieval_k,
            "max_tokens": settings.llm_max_tokens,
        },
        "questions": len(rows),
        "answerable_answered": f"{sum(r['found'] for r in answerable)}/{len(answerable)}",
        "unanswerable_refused": f"{sum(not r['found'] for r in unanswerable)}/{len(unanswerable)}",
        "refusal_accuracy": round(
            (sum(r["found"] for r in answerable) + sum(not r["found"] for r in unanswerable)) / len(rows), 3
        ),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "avg_tokens_in": round(avg_in),
        "avg_tokens_out": round(avg_out),
        "price_per_1m_usd": {"input": args.prices[0], "output": args.prices[1]},
        "est_cost_per_question_usd": round(cost, 6),
        "outcomes": outcomes,
    }
    print("\n" + json.dumps(summary, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False) + "\n")
    print(f"saved {args.out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
