# DocAssist — frontend

Minimal React + Vite UI: upload PDFs, see and delete documents, ask questions, and open cited pages.

## Run (dev)

```bash
cp .env.example .env   # VITE_API_URL=http://localhost:8000/api/v1
npm install
npm run dev            # http://localhost:5173 — the backend must be running on :8000
```

The backend must allow this origin: `CORS_ORIGINS=http://localhost:5173` in the repo-root `.env`.
Requires Node 20+ (Vite 6).

## Scripts

- `npm run lint` — ESLint
- `npm run build` — production bundle in `dist/` (served by nginx in Docker later)

`VITE_*` variables are baked into the JavaScript at build time and are visible to anyone:
never put secrets in `frontend/.env`.
