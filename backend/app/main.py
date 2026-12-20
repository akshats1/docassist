"""FastAPI app: routers under /api/v1, CORS for the frontend, models warmed up at start-up.

Run from backend/:
    .venv/bin/uvicorn app.main:app --reload        # Swagger UI: http://localhost:8000/docs
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from app.config import get_settings
from app.ingest import get_vectorstore
from app.routers import chat, documents, health

API_PREFIX = "/api/v1"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the embedding model and open Chroma once, before the first request (takes a few seconds)."""
    get_settings()  # fail fast on bad config
    get_vectorstore()
    yield


app = FastAPI(
    title="DocAssist API",
    version="0.1.0",
    description="Upload PDFs and ask questions; answers are grounded in the documents with page citations.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origin_list,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)
for router in (health.router, documents.router, chat.router):
    app.include_router(router, prefix=API_PREFIX)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Opening the bare URL in a browser goes to the Swagger UI."""
    return RedirectResponse("/docs")


logger = logging.getLogger("docassist")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Keep one error shape: {"detail": "field: message; ..."} instead of FastAPI's list."""
    messages = [f"{'.'.join(str(p) for p in e['loc'] if p != 'body')}: {e['msg']}" for e in exc.errors()]
    return JSONResponse({"detail": "; ".join(messages)}, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    """Log the full error on the server; never send a stack trace to the client."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse({"detail": "Internal server error"}, status_code=status.HTTP_500_INTERNAL_SERVER_ERROR)
