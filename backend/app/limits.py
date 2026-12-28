"""Per-client rate limits (sliding window, kept in memory) for the expensive endpoints.

One process with one worker serves the API (see the Dockerfile), so a dict in memory is enough. With several
workers or servers the counts would have to live in a shared store such as Redis.

The client IP comes from request.client: behind Caddy + nginx, uvicorn fills it from X-Forwarded-For, trusting
only the Docker network, so a client can't pick its own IP by sending a fake header.
"""

import threading
import time
from collections import defaultdict, deque
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from app.config import Settings, get_settings


class SlidingWindow:
    """Allow at most `limit` hits per client in any `window` seconds."""

    def __init__(self, window: float = 60.0) -> None:
        self.window = window
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()  # plain `def` endpoints run in a thread pool

    def hit(self, key: str, limit: int) -> float | None:
        """Record a hit for `key`. Returns None if allowed, else the seconds until the next hit is allowed."""
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window:  # forget hits older than the window
                hits.popleft()
            if len(hits) >= limit:
                return self.window - (now - hits[0])
            hits.append(now)
            if len(self._hits) > 10_000:  # drop clients that went quiet, so memory stays small
                active = {k: v for k, v in self._hits.items() if v and now - v[-1] < self.window}
                self._hits = defaultdict(deque, active)
            return None

    def reset(self) -> None:
        """Forget all hits (used by tests)."""
        with self._lock:
            self._hits.clear()


ASK_LIMITS = SlidingWindow()  # questions and summaries: each costs an LLM call
UPLOAD_LIMITS = SlidingWindow()  # uploads: each one is parsed and embedded on the server's CPU


def _enforce(window: SlidingWindow, request: Request, limit: int) -> None:
    client = request.client.host if request.client else "unknown"
    wait = window.hit(client, limit)
    if wait is not None:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too many requests. Please wait a minute and try again.",
            headers={"Retry-After": str(int(wait) + 1)},
        )


def limit_asks(request: Request, settings: Annotated[Settings, Depends(get_settings)]) -> None:
    """Dependency: at most ASKS_PER_MINUTE questions/summaries per client (protects the LLM quota)."""
    _enforce(ASK_LIMITS, request, settings.asks_per_minute)


def limit_uploads(request: Request, settings: Annotated[Settings, Depends(get_settings)]) -> None:
    """Dependency: at most UPLOADS_PER_MINUTE uploads per client."""
    _enforce(UPLOAD_LIMITS, request, settings.uploads_per_minute)
