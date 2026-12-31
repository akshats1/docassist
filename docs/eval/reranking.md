# Reranking (two-stage retrieval) vs the baseline

- **Date:** 2026-12-31 · same 49 questions as the [baseline](baseline.md) · raw results in
  [`rerank_answers.json`](rerank_answers.json)
- **Change:** vector search returns 10 candidates; the cross-encoder `Xenova/ms-marco-MiniLM-L-6-v2`
  (ONNX on CPU, 80 MB) re-scores them and the best 4 go to the model. Same model, prompt and chunking.

## Choosing the reranker (`scripts/eval.py --rerank`, 39 answerable questions, top 3, no LLM calls)

| Reranker | hit@1 | hit@3 | MRR | CPU per question (laptop) |
|---|---|---|---|---|
| none (baseline) | 85 % | 97 % | 0.91 | – |
| **MiniLM-L-6 (80 MB)** | **95 %** | **100 %** | **0.97** | ~300 ms |
| MiniLM-L-12 (120 MB) | 95 % | 100 % | 0.97 | ~480 ms |
| Jina tiny (130 MB) | 85 % | 97 % | 0.91 | ~270 ms |
| Jina turbo (150 MB) | 87 % | 97 % | 0.91 | ~310 ms |

MiniLM-L-6: the best quality, tied with the larger L-12, at the lowest cost. The Jina models brought no gain on this data.

## Answers (real `/chat` chain)

| Metric | Baseline | Reranking |
|---|---|---|
| Answerable questions answered | 37 / 39 | **39 / 39** |
| Unanswerable questions refused | 10 / 10 | 10 / 10 |
| Refusal accuracy | 95.9 % | **100 %** |
| Avg tokens in / out | 754 / 48 | 758 / 51 |
| Latency p50 / p95 | 2.1 s / 33.3 s | 1.1 s / 3.9 s |
| Failures: ranking error / retrieval miss / bad refusal / hallucination / off-target | 5 / 1 / 1 / 0 / 0 | 2 / 0 / 0 / 0 / 0 |

- The baseline's retrieval miss (supplier vs customer containment) is fixed: the right page moved from rank 8 to rank 1.
- The two remaining ranking errors are correct, cited answers whose page was ranked 2nd or 3rd.
- **Latency is not comparable between the two runs:** the reranker adds ~0.3 s of CPU, but this run had no slow model
  responses (0 calls over 10 s vs 7 in the baseline run). The baseline's tail came from the model API, not from
  retrieval.
- Each configuration was run once; answers vary slightly between runs. The retrieval metrics involve no LLM and are
  repeatable.

## Cost

| | Baseline | Reranking |
|---|---|---|
| Backend image | 796 MB | 888 MB (+92 MB: the model is baked in) |
| Model load at start-up | embeddings only | +reranker; both load offline in 2.6 s, ~390 MB RAM |
| Per question | – | ~300 ms CPU (10 question–chunk pairs); no extra LLM tokens |
| Turn off | | `RERANKER_MODEL=` (empty) |
