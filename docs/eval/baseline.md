# Evaluation baseline (before reranking)

- **Date:** 2026-12-28 · **Commit:** `f3defff` · **Model:** `gemini-3.1-flash-lite` · embeddings `BAAI/bge-small-en-v1.5`
- **Settings:** chunks 1000/150, header/footer cleaning on, section headers off, `RETRIEVAL_K=4`, `max_tokens` 512
- **Questions:** 49 (39 answerable, 10 unanswerable, 6 needing 2+ pages) across
  [`eval_set.json`](../../scripts/eval_set.json) (5-page sample manual) and
  [`eval_handbook.json`](../../scripts/eval_handbook.json) (20-page handbook with running headers/footers)
- **Reproduce:** `backend/.venv/bin/python scripts/eval.py` (free, no LLM) and
  `backend/.venv/bin/python scripts/eval_answers.py` (one LLM call per question; raw results in
  [`answers.json`](answers.json))

## Retrieval (answerable questions, top 3)

| Set | Answerable | hit@1 | hit@3 | MRR |
|---|---|---|---|---|
| Sample manual | 15 | 80 % | 100 % | 0.90 |
| Handbook | 24 | 88 % | 96 % | 0.92 |
| **All** | **39** | **85 %** | **97 %** | **0.91** |

Top-1 similarity: answerable 0.53–0.84, unanswerable 0.57–0.73. The ranges overlap, so a similarity threshold cannot
replace the model's refusal.

## Answers (real `/chat` chain)

| Metric | Value |
|---|---|
| Answerable questions answered | 37 / 39 |
| Unanswerable questions refused | **10 / 10** |
| Refusal accuracy | **95.9 %** |
| Latency p50 / p95 | 2.1 s / **33.3 s** |
| Avg tokens per question | 754 in / 48 out |
| Est. cost per question | $0.000095 (at an *assumed* paid price of $0.10 / $0.40 per 1M tokens; the free tier costs $0) |

## Failures by type

| Type | Count | Questions |
|---|---|---|
| Ranking error (right page retrieved at rank 2; answer still correct and cited) | 5 | parts on hold · overdue measuring tool · root-cause methods · closing a corrective action · inspecting fewer parts |
| Retrieval miss (right page not in the top 4) | 1 | supplier containment after a rejected lot: the customer-containment rule ranks higher; the right page is at **rank 8 of the top 10**; the model correctly refused rather than answer from the wrong rule |
| Bad refusal | 1 | "Which decisions need the QA manager's approval?" — needs facts from 3 pages; page 2 was ranked first, but the model refused instead of answering partially |
| Hallucination | 0 | |
| Off-target answer | 0 | |

## What to fix first

**Ranking.** Ranking errors and the retrieval miss are 6 of the 7 failures, and in every case the right page is
already among the top 10 candidates. A reranker that re-scores the top 10 and passes the best 4 to the model
targets exactly that. The bad refusal (combining facts from several pages) is a prompt/aggregation problem for
afterwards.

**Separate issue — latency tail:** 7 of 49 calls took 26–35 s while the median was 2.1 s. The cluster just above
the 30 s client timeout suggests timeouts followed by a retry or free-tier throttling; this is a hypothesis to check
with per-request timing logs, not a measured cause.
