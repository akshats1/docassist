"""API test fixtures: the real FastAPI app, with the store, settings and RAG chain swapped for fakes.

No API key, no network, and nothing touches the real data/ folder.
"""

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_chroma import Chroma
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.config import Settings, get_settings
from app.dependencies import get_rag_chain, get_reranker_dep, get_store, get_stream_llm, get_summary_llm
from app.limits import ASK_LIMITS, UPLOAD_LIMITS
from app.main import app
from app.rag import LlmAnswer, build_rag_chain
from app.schemas import KeyPoint
from app.summary import LlmSummary


def _no_real_llm(_input: object) -> None:
    raise AssertionError("This test called an LLM without installing a fake (use_fake_llm / use_fake_summary)")


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Real settings, but uploads go to a temp folder and the size limit is the minimum (1 MB)."""
    return get_settings().model_copy(update={"upload_dir": tmp_path / "uploads", "max_upload_mb": 1})


@pytest.fixture
def client(fake_store: Chroma, test_settings: Settings) -> Iterator[TestClient]:
    """HTTP client for the app. No `with` block, so lifespan (real model + real Chroma) does not run."""
    ASK_LIMITS.reset()  # rate limits are per process: every test starts with a clean count
    UPLOAD_LIMITS.reset()
    app.dependency_overrides[get_store] = lambda: fake_store
    app.dependency_overrides[get_settings] = lambda: test_settings
    # Safety net: FastAPI builds dependencies even for requests that then fail validation, so without
    # this a test could construct the real Gemini chain. Tests that chat install a fake via use_fake_llm.
    app.dependency_overrides[get_rag_chain] = lambda: RunnableLambda(_no_real_llm)
    app.dependency_overrides[get_summary_llm] = lambda: RunnableLambda(_no_real_llm)
    app.dependency_overrides[get_stream_llm] = lambda: RunnableLambda(_no_real_llm)
    app.dependency_overrides[get_reranker_dep] = lambda: None  # tests never download the reranker model
    yield TestClient(app)
    app.dependency_overrides.clear()  # don't leak fakes into other tests


@pytest.fixture
def use_fake_llm(fake_store: Chroma) -> Callable[..., None]:
    """Make /chat use the real chain wiring, with a fake LLM and retrieval from the fake store.

    Usage in a test: use_fake_llm("They go to quarantine.", [1])
    """

    def install(answer: str, used_chunks: list[int], found: bool = True) -> None:
        llm = RunnableLambda(lambda _prompt: LlmAnswer(answer=answer, found=found, used_chunks=used_chunks))
        chain = build_rag_chain(llm=llm, retriever=lambda q: fake_store.similarity_search(q, k=4))
        app.dependency_overrides[get_rag_chain] = lambda: chain

    return install


@pytest.fixture
def use_fake_summary() -> Callable[[str, list[tuple[str, int]]], list]:
    """Make /documents/{id}/summary use a fake LLM. Returns the list that collects the prompt messages it saw.

    Usage in a test: seen = use_fake_summary("A QC manual.", [("Rejected lots go to quarantine.", 3)])
    """

    def install(overview: str, points: list[tuple[str, int]]) -> list:
        seen: list = []

        def respond(prompt_value) -> LlmSummary:
            seen.extend(prompt_value.to_messages())
            return LlmSummary(overview=overview, key_points=[KeyPoint(point=p, page=n) for p, n in points])

        app.dependency_overrides[get_summary_llm] = lambda: RunnableLambda(respond)
        return seen

    return install


@pytest.fixture
def use_fake_stream() -> Callable[[str], None]:
    """Make /chat/stream use a fake model that streams `text` word by word, like a real one.

    Usage in a test: use_fake_stream("They go to quarantine.\nUSED: 1")
    """

    def install(text: str) -> None:
        app.dependency_overrides[get_stream_llm] = lambda: GenericFakeChatModel(
            messages=iter([AIMessage(content=text)])
        )

    return install
