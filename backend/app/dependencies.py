"""FastAPI dependencies. Tests replace these with fakes via app.dependency_overrides."""

from typing import Annotated

from fastapi import Depends
from langchain_chroma import Chroma
from langchain_core.runnables import Runnable

from app.config import Settings, get_settings
from app.ingest import get_vectorstore
from app.rag import build_rag_chain


def get_store() -> Chroma:
    """The shared vector store."""
    return get_vectorstore()


def get_rag_chain() -> Runnable:
    """The RAG chain: question -> RagAnswer (real Gemini + Chroma)."""
    return build_rag_chain()


# Reusable annotated types, e.g. `def endpoint(store: StoreDep)`
StoreDep = Annotated[Chroma, Depends(get_store)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
ChainDep = Annotated[Runnable, Depends(get_rag_chain)]
