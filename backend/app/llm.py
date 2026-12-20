"""Builds the models the app uses: the chat model (Gemini) and the embeddings (fastembed)."""

from functools import lru_cache
from pathlib import Path

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.config import get_settings


@lru_cache
def get_chat_model() -> BaseChatModel:
    """Build the chat model for LLM_PROVIDER, with explicit retries and timeout."""
    settings = get_settings()
    if settings.llm_provider != "google":
        raise ValueError(f"LLM_PROVIDER={settings.llm_provider!r} is not supported yet (only 'google')")
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        google_api_key=settings.google_api_key,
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
    settings = get_settings()
    return FastEmbedEmbeddings(settings.embedding_model, settings.fastembed_cache_dir)
