"""FastAPI dependencies. Tests replace these with fakes via app.dependency_overrides."""

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.runnables import Runnable

from app.config import Settings, get_settings
from app.ingest import get_vectorstore
from app.llm import Reranker, get_chat_model, get_reranker
from app.rag import build_rag_chain, retrieve
from app.summary import LlmSummary


def get_store() -> Chroma:
    """The shared vector store."""
    return get_vectorstore()


def get_rag_chain() -> Runnable:
    """The RAG chain: question -> RagAnswer (real Gemini + Chroma)."""
    return build_rag_chain()


def get_summary_llm() -> Runnable:
    """Gemini with structured output for whole-document summaries."""
    return get_chat_model().with_structured_output(LlmSummary)


def get_stream_llm() -> Runnable:
    """The plain chat model (no structured output), for streaming answers token by token."""
    return get_chat_model()


def get_reranker_dep() -> Reranker | None:
    """The cross-encoder (or None). Tests override this, so they never load the real model."""
    return get_reranker()


def get_retriever(
    store: Annotated[Chroma, Depends(get_store)], reranker: Annotated[Reranker | None, Depends(get_reranker_dep)]
) -> Callable[[str], list[Document]]:
    """question -> the chunks the model sees: vector search + reranking, with similarity scores."""
    return lambda question: retrieve(question, store=store, reranker=reranker)


# Reusable annotated types, e.g. `def endpoint(store: StoreDep)`
StoreDep = Annotated[Chroma, Depends(get_store)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
ChainDep = Annotated[Runnable, Depends(get_rag_chain)]
SummaryLlmDep = Annotated[Runnable, Depends(get_summary_llm)]
StreamLlmDep = Annotated[Runnable, Depends(get_stream_llm)]
RetrieverDep = Annotated[Callable[[str], list[Document]], Depends(get_retriever)]
