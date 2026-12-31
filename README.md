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
- **Offline tests.** 76 backend tests run in seconds with a fake LLM and fake embeddings — no API key, no cost.
- **Measured quality.** 49 evaluation questions (10 unanswerable). With two-stage retrieval (vector search +
  a small CPU cross-encoder reranker): hit@1 95 %, hit@3 100 %, MRR 0.97 (from 85 % / 97 % / 0.91); 39/39 answerable
  questions answered, 10/10 unanswerable refused, 0 hallucinations ([baseline](docs/eval/baseline.md),
  [reranking](docs/eval/reranking.md)). Ideas are measured before they ship (see [Design decisions](#design-decisions)).

| Dark mode | Phone |
|---|---|
| <img src="docs/images/summary-dark.png" width="520" alt="A whole-document summary with page chips, in dark mode"> | <img src="docs/images/mobile.png" width="250" alt="An answer with page citations on a phone"> |

## Architecture

```mermaid
flowchart LR
    user(["Browser"]) -- "HTTPS" --> caddy
    subgraph ec2["AWS EC2 t3.small · Docker Compose"]
        caddy["Caddy<br/>TLS + demo login"] --> nginx["nginx<br/>React build"]
        nginx -- "/api/*" --> api["FastAPI<br/>LangChain RAG"]
        api --> emb["fastembed<br/>embeddings + reranker"]
        api --> chroma[("Chroma + PDFs<br/>Docker volume")]
    end
    api -- "question +<br/>top-4 chunks" --> gemini["Google<br/>Gemini API"]
```

The browser only ever talks to Caddy (ports 80/443). Embeddings run locally on the server's CPU, so only the
final question and its 4 retrieved chunks — or, for a summary, one document — are sent to the LLM.

## How it works

**Indexing a PDF**

```mermaid
flowchart LR
    A["PDF"] --> B["Text per page<br/>pypdf"] --> C["Chunks<br/>1000 chars, 150 overlap"] --> D["Embeddings<br/>fastembed, 384 dims"] --> E[("Chroma")]
```

**Answering a question**

```mermaid
flowchart LR
    Q["Question"] --> R["Top-4 chunks<br/>by meaning"] --> P["Numbered context<br/>+ rules"] --> L["Gemini"] --> S["Answer +<br/>chunk numbers"] --> T["Code adds<br/>page citations"]
```

1. **Ingest:** each PDF page becomes text with metadata `{document, page}`, is split into overlapping
   chunks, embedded locally, and stored in Chroma (cosine distance).
2. **Retrieve:** the question is embedded and the 4 most similar chunks are fetched — by meaning, so
   "rejected lots" finds the section titled "Nonconforming material".
3. **Generate:** the chunks are numbered `[1]..[4]` in the prompt. Gemini must answer only from them and
   return the numbers of the chunks it used, or a fixed refusal sentence.
4. **Cite:** the code (not the model) turns chunk numbers into `{document, page, snippet}` from the stored
   metadata, so a page number can't be invented. Invalid numbers are ignored; refusals get no sources.
5. **Summarize** (separate path): "explain this PDF" has nothing specific to search for, so the whole text is
   sent with `[Page N]` markers; key points citing pages that don't exist are dropped.

## Design decisions

| Decision | Why | Alternative |
|---|---|---|
| Citations built from metadata, not generated | Models can invent page numbers; metadata can't | Ask the model to write citations |
| Two paths: RAG for questions, whole text for summaries | Top-k chunks can't summarize a document; small PDFs fit in context | RAG only; map-reduce summaries for very large PDFs |
| Local embeddings (fastembed, ONNX, CPU) | Free, no rate limits on ingest, 65 MB model | Provider embedding API |
| Chroma, persisted to disk | Zero setup, fine for thousands of chunks | FAISS, pgvector |
| `LLM_PROVIDER` = google / anthropic / openai | Switching providers is configuration (`LLM_PROVIDER`, `LLM_MODEL`, that provider's key); the Anthropic/OpenAI packages are an optional install (+53 MB), so the default image stays Gemini-only | A hard-coded client; installing every SDK in every image |
| Fakes injected in tests (`dependency_overrides`) | Tests check *our* code and run offline in CI | Calling the real API in tests |
| Sync `def` endpoints | LLM/embedding calls block; FastAPI runs them in a thread pool | `async def` + blocking call (freezes the event loop) |
| One EC2 instance + Docker Compose | Cheapest setup that is still reproducible (same images as CI) | ECS/Fargate, Kubernetes (k3s) |
| Caddy for HTTPS | Certificates issued and renewed automatically; a 20-line config | nginx + certbot + a cron job |
| Deploy by commit SHA | The server runs exactly what CI tested; rollback = redeploy an older SHA | A moving `latest` tag |
| Rerank the top 10 with a small cross-encoder (MiniLM-L-6, ONNX, CPU) | Measured: hit@1 85 % → 95 %, fixed the only retrieval miss; +~300 ms CPU and +92 MB image, no extra LLM tokens; larger or other rerankers were no better | Vector search only; an API reranker (cost, another key) |
| Strip running headers/footers; no contextual chunk headers | Measured on both eval sets: neither changed retrieval reliably; cleaning still gives cleaner quotes and fewer tokens, so only it ships | Ship techniques because they sound good |
| Streaming via SSE, citations at the end | Users see words immediately; the model writes "USED: 1, 3" last and code turns it into citations | Stream JSON (can't show half-written structured output) |

## Run with Docker

```bash
cp .env.example .env              # then set GOOGLE_API_KEY=...
docker compose up --build -d      # UI: http://localhost:8080   API docs: http://localhost:8080/docs
docker compose down               # stop (data stays in the docassist-data volume; `down -v` deletes it)
```

Two containers: **nginx** serves the React build and forwards `/api/` to the **backend** over the compose
network (one origin, so no CORS). The backend image has the embedding model baked in and runs as a non-root
user; the API key is passed at run time from `.env`, never built into an image. The frontend image is ~50 MB
(multi-stage: Node builds, nginx serves).

## Run locally (without Docker)

Requirements: Python 3.11, Node 20+, a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).

```bash
# 1. config
cp .env.example .env              # then set GOOGLE_API_KEY=...

# 2. backend
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload     # API docs: http://localhost:8000/docs

# 3. frontend (second terminal)
cd frontend
cp .env.example .env
npm install
npm run dev                       # UI: http://localhost:5173
```

The free Gemini tier may use prompts for training — only upload public, non-confidential PDFs.

To use Anthropic or OpenAI instead: set `LLM_PROVIDER`, `LLM_MODEL` and that provider's API key in `.env`.
`requirements-dev.txt` already includes their packages; for Docker, build the backend with
`--build-arg EXTRA_PROVIDERS=true`.

## Tests and quality

```bash
cd backend && source .venv/bin/activate
pytest -q                         # 76 tests, offline (fake LLM + fake embeddings)
ruff check . && ruff format --check .
cd .. && backend/.venv/bin/python scripts/eval.py   # retrieval eval (hit@k, MRR, ranks), no LLM calls
backend/.venv/bin/python scripts/eval.py --rerank      # compare reranker models
backend/.venv/bin/python scripts/eval_answers.py      # answer eval: refusals, latency, tokens (calls the LLM)
```

## Deployment

```mermaid
flowchart LR
    pr["Pull request"] --> ci["CI<br/>ruff · pytest · build"]
    ci -- "on main" --> ghcr[("GHCR<br/>images by SHA")]
    ghcr --> deploy["Deploy<br/>SSH + deploy key"]
    deploy --> server["EC2<br/>deploy.sh &lt;sha&gt;"]
    server --> smoke["Smoke test<br/>/health"]
```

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
- Each question sees the 4 best chunks after reranking, so questions that need facts from many pages can still get
  partial answers. Next: hybrid (keyword + vector) search, and running the eval in CI.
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
