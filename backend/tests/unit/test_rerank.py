"""Two-stage retrieval: vector-search candidates re-ordered by a (fake) cross-encoder."""

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.rag import rerank, retrieve


class FakeReranker:
    """Scores a document by how many of `favourite`'s words it contains (a stand-in for a cross-encoder)."""

    def __init__(self, favourite: str) -> None:
        self.words = set(favourite.lower().split())

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        return [len(self.words & set(doc.lower().split())) for doc in documents]


def doc(text: str, page: int) -> Document:
    return Document(page_content=text, metadata={"document": "m.pdf", "page": page})


def test_rerank_reorders_by_relevance_keeps_k_and_the_cosine_scores() -> None:
    candidates = [(doc("customer containment in 1 day", 15), 0.74), (doc("supplier containment in 2 days", 10), 0.71)]

    best = rerank("supplier containment?", candidates, FakeReranker("supplier containment"), k=1)

    assert [(d.metadata["page"], score) for d, score in best] == [(10, 0.71)]  # p10 wins; its cosine score is kept


def test_retrieve_uses_the_reranker_and_returns_k_chunks(fake_store: Chroma) -> None:
    texts = ["alpha one", "beta two", "gamma three", "delta four", "epsilon supplier containment"]
    fake_store.add_documents([doc(t, i + 1) for i, t in enumerate(texts)])

    chunks = retrieve("anything", k=2, store=fake_store, reranker=FakeReranker("supplier containment"))

    assert len(chunks) == 2
    assert chunks[0].metadata["page"] == 5  # the reranker's favourite comes first, whatever the vector order was
    assert "score" in chunks[0].metadata


def test_retrieve_without_a_reranker_is_plain_vector_search(fake_store: Chroma) -> None:
    fake_store.add_documents([doc("alpha one", 1), doc("beta two", 2)])

    chunks = retrieve("alpha one", k=1, store=fake_store, reranker=None)

    assert [c.metadata["page"] for c in chunks] == [1]  # identical text -> similarity 1.0 -> first
