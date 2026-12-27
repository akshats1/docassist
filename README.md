# DocAssist

[![CI](https://github.com/akshats1/docassist/actions/workflows/ci.yml/badge.svg)](https://github.com/akshats1/docassist/actions/workflows/ci.yml)
[![Deploy](https://github.com/akshats1/docassist/actions/workflows/deploy.yml/badge.svg)](https://github.com/akshats1/docassist/actions/workflows/deploy.yml)

Upload PDFs, ask questions in plain language, and get answers grounded in the documents, **with page
citations**. If the documents don't contain the answer, DocAssist says so instead of guessing.

**Live demo:** <https://52-66-177-67.sslip.io> (login on request) — deployed automatically from `main`.

**Stack:** LangChain (LCEL) · Google Gemini · fastembed · Chroma · FastAPI · React + Vite · pytest · Docker
· GitHub Actions · AWS EC2 · Caddy

## Features

- **Grounded answers with citations.** Every answer lists `{document, page, snippet}`; each source links
  to the PDF opened at that page.
- **Whole-document summaries.** "Summarize" sends the entire PDF (not just the top-k chunks) and returns key
  points that each link to their page; page numbers the model invents are dropped by the code.
- **Refuses instead of guessing.** Off-topic questions get "I couldn't find this in the uploaded
  documents." and no sources.
- **Upload hygiene.** Size limit enforced while reading, `%PDF-` content check, sanitised file names.
- **Offline tests.** 40 backend tests run in seconds with a fake LLM and fake embeddings — no API key, no cost.
- **Measured retrieval.** A small eval set (10 questions on a 5-page test manual) reports hit@1 90 %,
  hit@3 100 %, MRR 0.95 — an easy set for now; a longer real PDF and a reranker are planned.

## How it works

```mermaid
flowchart LR
    subgraph Upload
        A[PDF] --> B[pypdf: text per page] --> C[split into chunks<br/>1000 chars, 150 overlap] --> D[fastembed<br/>bge-small, 384 dims] --> E[(Chroma)]
    end
    subgraph Question
        Q[question] --> R[embed + top-4 search] --> E
        R --> P[numbered context + rules] --> L[Gemini] --> S[answer + used chunk numbers]
        S --> T[code maps numbers to page metadata] --> U[answer + sources]
    end
```

1. **Ingest:** each PDF page becomes text with metadata `{document, page}`, is split into overlapping
   chunks, embedded locally, and stored in Chroma (cosine distance).
2. **Retrieve:** the question is embedded and the 4 most similar chunks are fetched — by meaning, so
   "rejected lots" finds the section titled "Nonconforming material".
3. **Generate:** the chunks are numbered `[1]..[4]` in the prompt. Gemini must answer only from them and
   return the numbers of the chunks it used, or a fixed refusal sentence.
4. **Cite:** the code (not the model) turns chunk numbers into `{document, page, snippet}` from the stored
   metadata, so a page number can't be invented. Invalid numbers are ignored; refusals get no sources.

## Design decisions

| Decision | Why | Alternative |
|---|---|---|
| Citations built from metadata, not generated | Models can invent page numbers; metadata can't | Ask the model to write citations |
| Local embeddings (fastembed, ONNX, CPU) | Free, no rate limits on ingest, 65 MB model | Provider embedding API |
| Chroma, persisted to disk | Zero setup, fine for thousands of chunks | FAISS, pgvector |
| `LLM_PROVIDER` / `LLM_MODEL` in config | Switching Gemini ↔ Anthropic/OpenAI is one setting | Hard-coded client |
| Fakes injected in tests (`dependency_overrides`) | Tests check *our* code, run offline in CI | Calling the real API in tests |
| Sync `def` endpoints | LLM/embedding calls block; FastAPI runs them in a thread pool | `async def` + blocking call (freezes the loop) |

## Run with Docker

```bash
cp .env.example .env              # then set GOOGLE_API_KEY=...
docker compose up --build -d      # UI: http://localhost:8080   API docs: http://localhost:8080/docs
docker compose down               # stop (data stays in the docassist-data volume; `down -v` deletes it)
```

Two containers: **nginx** serves the React build and forwards `/api/` to the **backend** over the compose
network (one origin, so no CORS). The backend image (790 MB) has the embedding model baked in and runs as
a non-root user; the API key is passed at run time from `.env`, never built into an image. The frontend
image is 48 MB (multi-stage: Node builds, nginx serves).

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

## Tests and quality

```bash
cd backend && source .venv/bin/activate
pytest -q                         # 40 tests, offline (fake LLM + fake embeddings)
ruff check . && ruff format --check .
cd .. && backend/.venv/bin/python scripts/eval.py   # retrieval eval (hit@k, MRR), no LLM calls
```

## Deployment

```
merged PR on main
  └─ CI: lint · tests · frontend build ──> images pushed to GHCR, tagged with the commit SHA
       └─ Deploy: SSH into EC2 ──> deploy.sh <sha>: pull, restart, wait until healthy ──> smoke test
```

- **Server:** one AWS EC2 t3.small (Ubuntu 24.04) with an Elastic IP; the security group opens only 22, 80
  and 443. Docker Compose runs Caddy (HTTPS via Let's Encrypt, demo login) → nginx (React build) → FastAPI;
  Chroma and the uploaded PDFs live in a Docker volume.
- **Nothing is built on the server:** it pulls the exact images CI tested. **Rollback** = run the Deploy
  workflow by hand with an earlier commit SHA.
- **Secrets:** the Gemini key sits in a `chmod 600` env file on the server, never in git or an image. The SSH
  deploy key and the server's pinned host key are GitHub Actions secrets; the deploy key is `restrict`ed
  (no port forwarding, no interactive terminal).
- **Cost control:** an AWS budget alert at $5/month; the instance is stopped when not demoing.

## API

All endpoints are under `/api/v1`; errors always have the shape `{"detail": "..."}`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness, document count, model name (no LLM call) |
| `POST` | `/documents` | Upload a PDF (multipart `file`) → `{id, chunks, pages_with_text}` |
| `GET` | `/documents` | List indexed documents |
| `GET` | `/documents/{id}/file` | The stored PDF (inline), for citation links |
| `POST` | `/documents/{id}/summary` | Whole-document overview + key points, each with its page |
| `DELETE` | `/documents/{id}` | Remove a document's chunks and file |
| `POST` | `/chat` | `{question}` → `{answer, sources: [{document, page, snippet}]}` |

## Project layout

```
backend/app/        config, llm (models), ingest (PDF -> Chroma), rag (chain), routers/, schemas
backend/tests/      unit/ (functions, fake LLM) and integration/ (HTTP via TestClient)
frontend/src/       api.js (all API calls) and components/ (upload, document list, chat)
scripts/            LLM experiments (prompts, structured output, search) and the retrieval eval
deploy/             production compose file, Caddyfile, server setup and deploy scripts
.github/workflows/  ci.yml (lint, tests, images) and deploy.yml (deploy to EC2)
```

## License

MIT
