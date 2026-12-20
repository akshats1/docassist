"""Builds the models the app uses: the chat model (Gemini) and the embeddings (fastembed).

Settings come from env vars.
"""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")


def repo_path(value: str | Path) -> Path:
    """Resolve a path from settings: relative paths are relative to the repo root, not the cwd."""
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


@lru_cache
def get_chat_model() -> BaseChatModel:
    """Build the chat model for LLM_PROVIDER, with explicit retries and timeout."""
    provider = os.getenv("LLM_PROVIDER", "google")
    if provider != "google":
        raise ValueError(f"LLM_PROVIDER={provider!r} is not supported yet (only 'google')")
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=os.getenv("LLM_MODEL") or "gemini-3.1-flash-lite",
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "512")),
        max_retries=2,
        timeout=30,
    )


# bge models retrieve better when a *query* (not a passage) gets this instruction prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class FastEmbedEmbeddings(Embeddings):
    """LangChain Embeddings adapter over fastembed (local ONNX model, CPU, free)."""

    def __init__(self, model_name: str, cache_dir: Path, query_prefix: bool = True) -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix  # switchable so scripts/eval.py can measure its effect
        self._model = TextEmbedding(model_name, cache_dir=str(cache_dir))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks (passages) for storage."""
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question; bge models get the query prefix (if enabled)."""
        if self.query_prefix and "bge" in self.model_name.lower():
            text = BGE_QUERY_PREFIX + text
        return next(iter(self._model.embed([text]))).tolist()


@lru_cache
def get_embeddings() -> Embeddings:
    """Return the embedding model, loaded once per process (loading takes a few seconds)."""
    model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    cache_dir = repo_path(os.getenv("FASTEMBED_CACHE_DIR", "data/fastembed_cache"))
    return FastEmbedEmbeddings(model_name, cache_dir)
