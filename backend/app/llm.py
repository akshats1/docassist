"""Builds the models the app uses: chat model and embeddings.

Settings come from env vars.
"""

import os
from functools import lru_cache
from pathlib import Path

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings

REPO_ROOT = Path(__file__).resolve().parents[2]

# bge models retrieve better when a *query* (not a passage) gets this instruction prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class FastEmbedEmbeddings(Embeddings):
    """LangChain Embeddings adapter over fastembed (local ONNX model, CPU, free)."""

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self.model_name = model_name
        self._model = TextEmbedding(model_name, cache_dir=str(cache_dir))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks (passages) for storage."""
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question; bge models get the query prefix."""
        if "bge" in self.model_name.lower():
            text = BGE_QUERY_PREFIX + text
        return next(iter(self._model.embed([text]))).tolist()


@lru_cache
def get_embeddings() -> Embeddings:
    """Return the embedding model, loaded once per process (loading takes a few seconds)."""
    model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    cache_dir = Path(os.getenv("FASTEMBED_CACHE_DIR", REPO_ROOT / "data" / "fastembed_cache"))
    return FastEmbedEmbeddings(model_name, cache_dir)
