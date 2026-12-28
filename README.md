# DocAssist

[![CI](https://github.com/akshats1/docassist/actions/workflows/ci.yml/badge.svg)](https://github.com/akshats1/docassist/actions/workflows/ci.yml)
[![Deploy](https://github.com/akshats1/docassist/actions/workflows/deploy.yml/badge.svg)](https://github.com/akshats1/docassist/actions/workflows/deploy.yml)

Upload PDFs, ask questions in plain language, and get answers grounded in the documents, **with page
citations**. If the documents don't contain the answer, DocAssist says so instead of guessing.

**Live demo:** <https://52-66-177-67.sslip.io> (login on request) — deployed automatically from `main`.

<p align="center">
  <img src="docs/images/demo.gif" width="860"
       alt="Asking a question and getting an answer with page citations, summarizing the whole document, and an off-topic question being refused">
</p>

## Why

Everyday answers — *what happens to a rejected lot? who approves an exception? how fast must a supplier
respond?* — are buried in long PDFs: manuals, SOPs, policies, reports. Keyword search fails when the document
uses different words ("rejected lots" vs. "nonconforming material"), and a general chatbot will confidently
make up an answer. DocAssist answers **only from your documents** and shows **the page each answer came
from**, so every answer can be checked in one click — and when the documents don't say, it says so.

## Features

- **Grounded answers with citations.** Every answer lists `{document, page, snippet, score}`; each source
  opens the PDF at that page and shows how well it matched the question.
- **Streaming.** Words appear while the model writes them (Server-Sent Events); the citations are attached when
  the answer is complete, still built from metadata.
- **Whole-document summaries.** "Summarize" sends the entire PDF (not just the top-k chunks) and returns key
  points that each link to their page; page numbers the model invents are dropped by the code.
- **Refuses instead of guessing.** Off-topic questions get "I couldn't find this in the uploaded documents."
  and no sources. The refusal is a structured signal from the model (`found: false`, or no chunk numbers when
  streaming), so a reworded refusal can never be shown with citations.
- **Made for first-time users.** Drag-and-drop upload, example questions, dark mode, and a phone layout with
  finger-sized targets.
- **Safe to share.** Upload checks (size limit while reading, `%PDF-` content check, sanitised names), a
  protected sample document, a demo login, HTTPS.
- **Offline tests.** 72 backend tests run in seconds with a fake LLM and fake embeddings — no API key, no cost.
- **Measured quality.** 49 evaluation questions (10 unanswerable): retrieval hit@1 85 %, hit@3 97 %, MRR 0.91;
  answers: 10/10 unanswerable questions refused, 37/39 answerable answered, 0 hallucinations
  ([baseline](docs/eval/baseline.md)). Chunking ideas are measured before they ship.
- **Every PR** runs ruff, the 40 tests and the frontend build; `main` is protected, so nothing merges red.
- **On merge**, CI pushes both images to GHCR tagged with the commit SHA; the Deploy workflow then SSHes into
  EC2 and runs `deploy.sh <sha>`: pull, restart what changed, wait until healthy, remove old images.
- **Nothing is built on the server:** it pulls the exact images CI tested. **Rollback** = run the Deploy
  workflow by hand with an earlier commit SHA.
- **Secrets:** the Gemini key sits in a `chmod 600` env file on the server, never in git or an image. The SSH
  deploy key and the server's pinned host key are GitHub Actions secrets; the deploy key is `restrict`ed
  (no port forwarding, no interactive terminal).

## Security and reliability

| Layer | What is in place |
|---|---|
| Network | Security group opens only 22/80/443; the API is reachable only through Caddy → nginx; SSH is key-only |
| Transport + browser | HTTPS (Let's Encrypt, HSTS); Content-Security-Policy (scripts, styles and API calls only from this site, no framing), `nosniff`, `X-Frame-Options` |
| Access | Demo login (bcrypt hash in Caddy); protected sample document (403 on delete, 409 on overwrite) |
| Abuse | Per-client rate limits: 10 questions/summaries and 5 uploads per minute (429 + `Retry-After`); uploads capped at 10 MB and 300 pages; `%PDF-` content check; sanitised file names |
| LLM | Answers only from retrieved chunks; the documents are treated as data, not instructions; citations come from metadata, never from the model |
| Secrets | API key only in a `chmod 600` env file on the server and as `SecretStr` in code (never printed); GitHub secret scanning with push protection |
| Logs | One JSON line per request with a request ID (returned as `X-Request-ID`); no bodies or headers, so no questions, PDFs or passwords in logs; the client IP is trusted only from the Docker network, so it can't be spoofed with `X-Forwarded-For` |
| Supply chain | Dependabot alerts, security updates and monthly grouped update PRs; `pip-audit` + `npm audit` in CI, with reviewed advisories listed and explained in the workflow |
| Reliability | Health checks with `restart: unless-stopped`; deploys wait until healthy; timeouts on LLM calls and the proxy; rotated container logs; `/health` reports the deployed commit |

## Cost

| Item | Approx. cost (AWS Mumbai, on-demand) |
|---|---|
| EC2 t3.small | ≈ $0.022 / hour while running |
| Public IPv4 (Elastic IP) | $0.005 / hour — also while the instance is stopped |
| 25 GB gp3 disk | ≈ $2.3 / month |
| Gemini (free tier), GitHub Actions + GHCR (public repo), Let's Encrypt | $0 |
| **Total** | **≈ $0.75 / day while running · ≈ $6 / month while stopped** |

Cost guards in the app: a small model with `max_tokens` 512, only the top-4 chunks per question, 10 MB uploads,
summaries capped at 60k characters, and a health check that never calls the LLM. On AWS: a $5/month budget
alert, and the instance is stopped when not demoing.

## Limitations and next steps

- Scanned PDFs (images of pages) are rejected — they would need OCR. The embedding model is English-only.
- Each question sees only the 4 best-matching chunks, so retrieval can miss: on the handbook, "how fast must a
  supplier contain a problem?" loses to the similar *customer* containment rule. Next: a reranker, hybrid
  (keyword + vector) search, and running the eval in CI.
- The chat has no memory between questions ("and what about…?"); summaries cover up to ~60k characters.
- The demo shares one document space between visitors; there are no user accounts yet.
- Also planned: streaming answers, LLM-as-judge evaluation of groundedness, guardrails, and agent tools.

## API

All endpoints are under `/api/v1`; errors always have the shape `{"detail": "..."}`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness, document count, model name, deployed version (no LLM call) |
| `POST` | `/documents` | Upload a PDF (multipart `file`) → `{id, chunks, pages_with_text, protected}` |
| `GET` | `/documents` | List indexed documents |
| `GET` | `/documents/{id}/file` | The stored PDF (inline), for citation links |
| `POST` | `/documents/{id}/summary` | Whole-document overview + key points, each with its page |
| `DELETE` | `/documents/{id}` | Remove a document's chunks and file (protected samples: 403) |
| `POST` | `/chat` | `{question}` → `{answer, found, sources: [{document, page, snippet, score}]}`; `found` is false (and `sources` empty) when the documents don't contain the answer |
| `POST` | `/chat/stream` | Same, as Server-Sent Events: `token` events, then `done` with the sources |

## Project layout

```
backend/app/        config, llm (models), ingest (PDF -> Chroma), rag (chain), summary, routers/, schemas
backend/tests/      unit/ (functions, fake LLM) and integration/ (HTTP via TestClient)
frontend/src/       api.js (all API calls) and components/ (upload, document list, chat)
scripts/            LLM experiments (prompts, structured output, search) and the retrieval eval
deploy/             production compose file, Caddyfile, server setup and deploy scripts
.github/workflows/  ci.yml (lint, tests, images) and deploy.yml (deploy to EC2)
docs/images/        README screenshots and demo GIF
```

## License

MIT
