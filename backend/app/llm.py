"""Builds the models the app uses: the chat model (Gemini, Anthropic or OpenAI) and the embeddings (fastembed)."""

import importlib
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Protocol

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from app.config import Settings, get_settings

MAX_RETRIES = 2
TIMEOUT_SECONDS = 30


def _api_key(settings: Settings, provider: str) -> SecretStr:
    """The provider's key from settings; a clear start-up error if it is missing or still a placeholder."""
    key: SecretStr | None = getattr(settings, f"{provider}_api_key")
    if key is None or not key.get_secret_value() or key.get_secret_value().startswith("your-"):
        raise ValueError(f"LLM_PROVIDER={provider} needs {provider.upper()}_API_KEY in .env")
    return key


def _optional_import(provider: str, package: str) -> ModuleType:
    """Import a provider package that is not in the default image, with a helpful error if it is missing."""
    try:
        return importlib.import_module(package)
    except ImportError as err:
        raise RuntimeError(
            f"LLM_PROVIDER={provider} needs the optional package {package}: pip install -r requirements-providers.txt "
            "(Docker: build with --build-arg EXTRA_PROVIDERS=true)"
        ) from err


@lru_cache
def get_chat_model() -> BaseChatModel:
    """Build the chat model for LLM_PROVIDER, with the same temperature, max tokens, retries and timeout.

    Imports are lazy: a Gemini deployment never loads the Anthropic or OpenAI code (they are optional installs).
    """
    settings = get_settings()
    provider = settings.llm_provider
    if provider != "google" and settings.llm_model.startswith("gemini"):
        raise ValueError(
            f"LLM_PROVIDER={provider} needs LLM_MODEL set to one of its models (now {settings.llm_model!r})"
        )
    common = {
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
        "max_retries": MAX_RETRIES,
        "timeout": TIMEOUT_SECONDS,
    }
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=settings.llm_model, google_api_key=_api_key(settings, "google"), **common)
    if provider == "anthropic":
        anthropic = _optional_import(provider, "langchain_anthropic")
        return anthropic.ChatAnthropic(model=settings.llm_model, api_key=_api_key(settings, "anthropic"), **common)
    if provider == "openai":
        openai = _optional_import(provider, "langchain_openai")
        return openai.ChatOpenAI(model=settings.llm_model, api_key=_api_key(settings, "openai"), **common)
    raise ValueError(f"Unknown LLM_PROVIDER {provider!r}: use google, anthropic or openai")  # Settings already checks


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


class Reranker(Protocol):
    """A cross-encoder: scores how relevant each document is to the query (higher = more relevant)."""

    def rerank(self, query: str, documents: list[str]) -> Iterable[float]: ...


@lru_cache
def get_reranker() -> Reranker | None:
    """The cross-encoder for RERANKER_MODEL (ONNX on CPU, loaded once), or None when reranking is off."""
    settings = get_settings()
    if not settings.reranker_model:
        return None
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(settings.reranker_model, cache_dir=str(settings.fastembed_cache_dir))
