"""Run test questions against the vector store and check the page that comes back.

First index the sample manual (from backend/):
    .venv/bin/python -m app.ingest tests/fixtures/sample_qc_manual.pdf 300 50 --store
Then run (from backend/):
    .venv/bin/python ../scripts/03_search.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.rag import search  # noqa: E402

# (question, page that should contain the answer). The pages of the sample manual:
#   1 Scope / owner   2 Incoming inspection   3 Nonconforming material   4 CAPA   5 Supplier scorecard
# Phrased the way a user would ask, avoiding the manual's own wording where possible.
# Seed of the evaluation set (see scripts/eval_set.json).
QUESTIONS: list[tuple[str, int]] = [
    ("What happens to rejected lots?", 3),
    ("How long can bad parts sit on hold before something must be decided?", 3),
    ("How often do our gauges need to be checked?", 2),  # manual: "calibrated every 6 months"
    ("When can we stop tracking a supplier problem and call it fixed?", 4),  # "CAPA is closed only after..."
    ("What happens to a vendor that keeps performing badly?", 5),  # "probation", "no new part numbers"
    ("Who is responsible for this manual?", 1),  # tricky: "owner" vs many pages mentioning the SQE
]


def main() -> None:
    """Print the top 3 chunks per question; report hit@1 (expected page first) and hit@3 (in top 3)."""
    hits, hits_at_3 = 0, 0
    for question, expected_page in QUESTIONS:
        results = search(question, k=3)
        top_page = results[0][0].metadata["page"]
        hits += top_page == expected_page
        hits_at_3 += expected_page in [doc.metadata["page"] for doc, _ in results]
        print(f"\n{'✓' if top_page == expected_page else '✗'} Q: {question}  (expected page {expected_page})")
        for doc, score in results:
            text = doc.page_content.replace("\n", " ")
            print(f"    {score:.3f} | p{doc.metadata['page']} | {text[:80]}...")
    print(f"\nhit@1: {hits}/{len(QUESTIONS)}   hit@3: {hits_at_3}/{len(QUESTIONS)}")


if __name__ == "__main__":
    main()
