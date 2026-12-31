"""FastAPI app: routers under /api/v1, CORS for the frontend, models warmed up at start-up.

Run from backend/:
    .venv/bin/uvicorn app.main:app --reload        # Swagger UI: http://localhost:8000/docs
"""

import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response

from app.config import get_settings
from app.ingest import get_vectorstore
from app.llm import get_reranker
from app.routers import chat, documents, health

API_PREFIX = "/api/v1"

# Logs go to stdout as one line per event, so `docker logs` (rotated by compose) keeps them.
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("docassist")
access_log = logging.getLogger("docassist.access")
REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")  # accept a client's ID only if it is short and harmless


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the embedding model and open Chroma once, before the first request (takes a few seconds)."""
    get_settings()  # fail fast on bad config
    get_vectorstore()
    get_reranker()  # the cross-encoder too, so the first question isn't slow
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


def _log_request(request: Request, request_id: str, status_code: int, started: float) -> None:
    """One JSON line per request. Only metadata: no bodies, no headers, so no questions, PDFs or passwords."""
    access_log.info(
        json.dumps(
            {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": status_code,
                "ms": round((time.perf_counter() - started) * 1000),  # streaming: time until the stream starts
                "client": request.client.host if request.client else None,
            }
        )
    )


@app.middleware("http")
async def log_requests(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Give every request an ID (returned as X-Request-ID, so a user can quote it) and log it as JSON."""
    incoming = request.headers.get("x-request-id", "")
    request_id = incoming if REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # still log the request, then let the error handler answer with a 500
        _log_request(request, request_id, 500, started)
        raise
    response.headers["X-Request-ID"] = request_id
    if not (request.url.path == f"{API_PREFIX}/health" and request.client and request.client.host == "127.0.0.1"):
        _log_request(request, request_id, response.status_code, started)  # skip Docker's own health checks
    return response


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Opening the bare URL in a browser goes to the Swagger UI."""
    return RedirectResponse("/docs")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Keep one error shape: {"detail": "field: message; ..."} instead of FastAPI's list."""
    messages = [f"{'.'.join(str(p) for p in e['loc'] if p != 'body')}: {e['msg']}" for e in exc.errors()]
    return JSONResponse({"detail": "; ".join(messages)}, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    """Log the full error on the server; never send a stack trace to the client."""
    request_id = getattr(request.state, "request_id", "-")
    logger.exception("Unhandled error on %s %s (request_id %s)", request.method, request.url.path, request_id)
    return JSONResponse({"detail": "Internal server error"}, status_code=status.HTTP_500_INTERNAL_SERVER_ERROR)
