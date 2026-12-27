"""HTTP-level tests: status codes, JSON shapes and error cases for /health, /documents and /chat."""

from collections.abc import Callable
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.runnables import RunnableLambda

from app.config import Settings
from app.dependencies import get_rag_chain
from app.main import app
from app.rag import NOT_FOUND

API = "/api/v1"


def upload(client: TestClient, path: Path, name: str | None = None):
    """POST a file to /documents the way a browser form would."""
    with path.open("rb") as f:
        return client.post(f"{API}/documents", files={"file": (name or path.name, f, "application/pdf")})


# --- health -------------------------------------------------------------------


def test_health_reports_ok_and_document_count(client: TestClient, sample_pdf: Path) -> None:
    assert client.get(f"{API}/health").json()["documents"] == 0

    upload(client, sample_pdf)
    body = client.get(f"{API}/health").json()

    assert body["status"] == "ok"
    assert body["documents"] == 1


# --- documents ----------------------------------------------------------------


def test_upload_indexes_pdf_and_saves_file(client: TestClient, sample_pdf: Path, test_settings: Settings) -> None:
    r = upload(client, sample_pdf)

    assert r.status_code == 201
    assert r.json() == {"id": "sample_qc_manual.pdf", "chunks": 5, "pages_with_text": 5}
    assert (test_settings.upload_dir / "sample_qc_manual.pdf").exists()


def test_list_shows_uploaded_documents(client: TestClient, sample_pdf: Path) -> None:
    upload(client, sample_pdf)

    r = client.get(f"{API}/documents")

    assert r.status_code == 200
    assert r.json() == {"documents": [{"id": "sample_qc_manual.pdf", "chunks": 5}]}


def test_reupload_replaces_instead_of_duplicating(client: TestClient, sample_pdf: Path) -> None:
    upload(client, sample_pdf)
    upload(client, sample_pdf)

    assert client.get(f"{API}/documents").json()["documents"][0]["chunks"] == 5  # not 10


def test_path_in_filename_is_stripped(client: TestClient, sample_pdf: Path, test_settings: Settings) -> None:
    r = upload(client, sample_pdf, name="../../evil.pdf")

    assert r.status_code == 201
    assert r.json()["id"] == "evil.pdf"
    assert (test_settings.upload_dir / "evil.pdf").exists()  # inside uploads/, not two folders up


def test_non_pdf_extension_is_rejected(client: TestClient, tmp_path: Path) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("hello")

    r = upload(client, notes)

    assert r.status_code == 422
    assert r.json() == {"detail": "Only .pdf files are accepted"}


def test_fake_pdf_content_is_rejected(client: TestClient, tmp_path: Path) -> None:
    fake = tmp_path / "fake.pdf"
    fake.write_bytes(b"MZ this is really an .exe")  # right extension, wrong content

    r = upload(client, fake)

    assert r.status_code == 422
    assert r.json() == {"detail": "File is not a valid PDF"}


def test_too_large_upload_is_rejected(client: TestClient, tmp_path: Path, test_settings: Settings) -> None:
    big = tmp_path / "big.pdf"
    big.write_bytes(b"%PDF-" + b"0" * (2 * 2**20))  # 2 MB, limit is 1 MB in tests

    r = upload(client, big)

    assert r.status_code == 413
    assert not (test_settings.upload_dir / "big.pdf").exists()  # nothing saved


def test_delete_removes_chunks_and_file(client: TestClient, sample_pdf: Path, test_settings: Settings) -> None:
    upload(client, sample_pdf)

    r = client.delete(f"{API}/documents/sample_qc_manual.pdf")

    assert r.status_code == 204
    assert client.get(f"{API}/documents").json() == {"documents": []}
    assert not (test_settings.upload_dir / "sample_qc_manual.pdf").exists()


def test_document_file_is_served_inline_for_citation_links(client: TestClient, sample_pdf: Path) -> None:
    upload(client, sample_pdf)

    r = client.get(f"{API}/documents/sample_qc_manual.pdf/file")

    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"].startswith("inline")
    assert r.content == sample_pdf.read_bytes()


def test_document_file_unknown_returns_404(client: TestClient) -> None:
    assert client.get(f"{API}/documents/nope.pdf/file").status_code == 404


def test_delete_unknown_document_returns_404(client: TestClient) -> None:
    r = client.delete(f"{API}/documents/nope.pdf")

    assert r.status_code == 404
    assert r.json() == {"detail": "Document 'nope.pdf' not found"}


# --- chat ---------------------------------------------------------------------


def test_chat_returns_answer_with_page_sources(
    client: TestClient, sample_pdf: Path, use_fake_llm: Callable[[str, list[int]], None]
) -> None:
    upload(client, sample_pdf)
    use_fake_llm("They go to quarantine.", [1])

    r = client.post(f"{API}/chat", json={"question": "What happens to rejected lots?"})

    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "They go to quarantine."
    [source] = body["sources"]
    assert source["document"] == "sample_qc_manual.pdf"
    assert 1 <= source["page"] <= 5  # fake embeddings: we test the wiring, not which page ranks first
    assert source["snippet"]


def test_chat_question_too_short_returns_422_in_our_error_shape(client: TestClient) -> None:
    r = client.post(f"{API}/chat", json={"question": "hi"})

    assert r.status_code == 422
    assert isinstance(r.json()["detail"], str)  # one string, not FastAPI's default list of dicts
    assert r.json()["detail"].startswith("question:")


def test_chat_returns_503_when_llm_is_rate_limited(client: TestClient) -> None:
    def busy(_question: str):
        raise ModelRateLimitError("quota exceeded")

    app.dependency_overrides[get_rag_chain] = lambda: RunnableLambda(busy)

    r = client.post(f"{API}/chat", json={"question": "What happens to rejected lots?"})

    assert r.status_code == 503
    assert r.json() == {"detail": "The AI service is busy, please try again"}


def test_chat_refusal_has_no_sources(
    client: TestClient, sample_pdf: Path, use_fake_llm: Callable[[str, list[int]], None]
) -> None:
    upload(client, sample_pdf)
    use_fake_llm(NOT_FOUND, [1])  # model refuses but (wrongly) still lists chunk 1

    r = client.post(f"{API}/chat", json={"question": "What is the capital of France?"})

    assert r.status_code == 200
    assert r.json()["answer"] == NOT_FOUND
    assert r.json()["sources"] == []  # no citation may be shown for a refusal
