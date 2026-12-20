"""Shared test fixtures. Nothing here calls a real LLM or loads the real embedding model."""

from pathlib import Path

import pytest
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_pdf() -> Path:
    """Made-up 5-page QC manual: one section per page."""
    return FIXTURES / "sample_qc_manual.pdf"


@pytest.fixture
def docs() -> list[Document]:
    """Three retrieved chunks, as the retriever would return them."""
    return [
        Document(page_content="Rejected lots go to quarantine.", metadata={"document": "manual.pdf", "page": 3}),
        Document(page_content="Inspect every lot within 24 hours.", metadata={"document": "manual.pdf", "page": 2}),
        Document(page_content="Close a CAPA after 3 good lots.", metadata={"document": "manual.pdf", "page": 4}),
    ]


@pytest.fixture
def fake_store(tmp_path: Path) -> Chroma:
    """A throwaway Chroma collection in a temp folder, with fake (but repeatable) embeddings."""
    return Chroma(
        collection_name="test",
        embedding_function=DeterministicFakeEmbedding(size=32),
        persist_directory=str(tmp_path / "chroma"),
        collection_metadata={"hnsw:space": "cosine"},
        client_settings=ChromaSettings(anonymized_telemetry=False),
    )
