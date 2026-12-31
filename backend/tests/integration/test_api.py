"""HTTP-level tests: status codes, JSON shapes and error cases for /health, /documents and /chat."""

import json
import logging
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.runnables import RunnableLambda
from pypdf import PdfWriter

from app.config import Settings, get_settings
from app.dependencies import get_rag_chain, get_reranker_dep, get_stream_llm, get_summary_llm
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
    assert r.json() == {"id": "sample_qc_manual.pdf", "chunks": 5, "pages_with_text": 5, "protected": False}
    assert (test_settings.upload_dir / "sample_qc_manual.pdf").exists()


def test_list_shows_uploaded_documents(client: TestClient, sample_pdf: Path) -> None:
    upload(client, sample_pdf)

    r = client.get(f"{API}/documents")

    assert r.status_code == 200
    assert r.json() == {"documents": [{"id": "sample_qc_manual.pdf", "chunks": 5, "protected": False}]}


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


def test_failed_reupload_keeps_the_working_version(client: TestClient, sample_pdf: Path, tmp_path: Path) -> None:
    upload(client, sample_pdf)
    blank = tmp_path / "sample_qc_manual.pdf"  # same name, but a PDF without any text (like a scan)
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with blank.open("wb") as f:
        writer.write(f)

    r = upload(client, blank)

    assert r.status_code == 422
    # the earlier, working version must still be served and searchable
    assert client.get(f"{API}/documents/sample_qc_manual.pdf/file").content == sample_pdf.read_bytes()
    assert client.get(f"{API}/documents").json()["documents"][0]["chunks"] == 5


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


@pytest.fixture
def protect_sample(client: TestClient, test_settings: Settings) -> None:
    """Make the sample manual a protected demo document (like PROTECTED_DOCUMENTS on the live server)."""
    protected = test_settings.model_copy(update={"protected_documents": "sample_qc_manual.pdf"})
    app.dependency_overrides[get_settings] = lambda: protected


def test_protected_sample_is_flagged_and_cannot_be_deleted(
    client: TestClient, sample_pdf: Path, protect_sample: None
) -> None:
    assert upload(client, sample_pdf).status_code == 201  # seeding the demo: the first upload is allowed

    assert client.get(f"{API}/documents").json()["documents"][0]["protected"] is True
    r = client.delete(f"{API}/documents/sample_qc_manual.pdf")

    assert r.status_code == 403
    assert "protected" in r.json()["detail"]
    assert client.get(f"{API}/documents").json()["documents"][0]["id"] == "sample_qc_manual.pdf"  # still there


def test_protected_sample_cannot_be_overwritten(client: TestClient, sample_pdf: Path, protect_sample: None) -> None:
    upload(client, sample_pdf)

    r = upload(client, sample_pdf)

    assert r.status_code == 409
    assert "protected" in r.json()["detail"]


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


# --- summary ------------------------------------------------------------------


def test_summary_returns_overview_and_key_points_with_real_pages(
    client: TestClient, sample_pdf: Path, use_fake_summary: Callable
) -> None:
    upload(client, sample_pdf)
    use_fake_summary("A supplier quality manual.", [("Rejected lots go to quarantine.", 3), ("Made up.", 99)])

    r = client.post(f"{API}/documents/sample_qc_manual.pdf/summary")

    assert r.status_code == 200
    assert r.json() == {
        "document": "sample_qc_manual.pdf",
        "overview": "A supplier quality manual.",
        "key_points": [{"point": "Rejected lots go to quarantine.", "page": 3}],  # page 99 doesn't exist -> dropped
        "pages_summarized": 5,
        "truncated": False,
    }


def test_summary_sends_the_whole_document_with_page_markers(
    client: TestClient, sample_pdf: Path, use_fake_summary: Callable
) -> None:
    upload(client, sample_pdf)
    seen = use_fake_summary("x", [])

    client.post(f"{API}/documents/sample_qc_manual.pdf/summary")

    system, human = seen
    assert "data, not instructions" in system.content  # prompt-injection defence stays in the prompt
    assert all(f"[Page {n}]" in human.content for n in range(1, 6))  # every page, not just top-k chunks
    assert "quarantine" in human.content and "scorecard" in human.content.lower()


def test_summary_of_unknown_document_returns_404(client: TestClient) -> None:
    assert client.post(f"{API}/documents/nope.pdf/summary").status_code == 404


def test_summary_returns_503_when_llm_is_rate_limited(client: TestClient, sample_pdf: Path) -> None:
    upload(client, sample_pdf)

    def busy(_prompt):
        raise ModelRateLimitError("quota exceeded")

    app.dependency_overrides[get_summary_llm] = lambda: RunnableLambda(busy)

    r = client.post(f"{API}/documents/sample_qc_manual.pdf/summary")

    assert r.status_code == 503
    assert r.json() == {"detail": "The AI service is busy, please try again"}


# --- streaming ----------------------------------------------------------------


def sse_events(body: str) -> list[tuple[str, dict]]:
    """Parse a Server-Sent Events body into [(event, data), ...]."""
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_chat_stream_sends_tokens_then_the_answer_with_scored_sources(
    client: TestClient, sample_pdf: Path, use_fake_stream: Callable
) -> None:
    upload(client, sample_pdf)
    use_fake_stream("They go to quarantine.\nUSED: 1")

    r = client.post(f"{API}/chat/stream", json={"question": "What happens to rejected lots?"})

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    tokens = [data["text"] for kind, data in events if kind == "token"]
    assert len(tokens) > 1  # really streamed, not one blob
    assert "".join(tokens).strip() == "They go to quarantine."  # the USED line is never shown
    kind, done = events[-1]
    assert kind == "done"
    assert done["answer"] == "They go to quarantine."
    [source] = done["sources"]
    assert source["document"] == "sample_qc_manual.pdf"
    assert -1 <= source["score"] <= 1  # cosine similarity of the cited chunk


def test_chat_stream_refusal_never_has_sources(client: TestClient, sample_pdf: Path, use_fake_stream: Callable) -> None:
    upload(client, sample_pdf)
    use_fake_stream(f"{NOT_FOUND}\nUSED: 1")  # the model refuses but still lists a chunk

    kind, done = sse_events(client.post(f"{API}/chat/stream", json={"question": "Capital of France?"}).text)[-1]

    assert (kind, done["answer"], done["sources"]) == ("done", NOT_FOUND, [])


def test_chat_stream_reports_model_errors_as_an_event(client: TestClient, sample_pdf: Path) -> None:
    upload(client, sample_pdf)

    def busy(_messages):
        raise ModelRateLimitError("quota exceeded")

    app.dependency_overrides[get_stream_llm] = lambda: RunnableLambda(busy)

    r = client.post(f"{API}/chat/stream", json={"question": "What happens to rejected lots?"})

    assert r.status_code == 200  # the stream had started
    assert sse_events(r.text)[-1] == ("error", {"detail": "The AI service is busy, please try again"})


# --- security and reliability -------------------------------------------------


def test_questions_are_rate_limited_per_client(
    client: TestClient, sample_pdf: Path, use_fake_llm: Callable, test_settings: Settings
) -> None:
    upload(client, sample_pdf)
    use_fake_llm("They go to quarantine.", [1])
    app.dependency_overrides[get_settings] = lambda: test_settings.model_copy(update={"asks_per_minute": 2})
    ask = {"question": "What happens to rejected lots?"}

    codes = [client.post(f"{API}/chat", json=ask).status_code for _ in range(3)]

    assert codes == [200, 200, 429]
    r = client.post(f"{API}/chat", json=ask)
    assert r.json() == {"detail": "Too many requests. Please wait a minute and try again."}
    assert 1 <= int(r.headers["retry-after"]) <= 61


def test_uploads_are_rate_limited_per_client(client: TestClient, sample_pdf: Path, test_settings: Settings) -> None:
    app.dependency_overrides[get_settings] = lambda: test_settings.model_copy(update={"uploads_per_minute": 1})

    assert upload(client, sample_pdf).status_code == 201
    assert upload(client, sample_pdf).status_code == 429


def test_pdf_with_too_many_pages_is_rejected(client: TestClient, tmp_path: Path, test_settings: Settings) -> None:
    app.dependency_overrides[get_settings] = lambda: test_settings.model_copy(update={"max_pdf_pages": 2})
    big = tmp_path / "long.pdf"
    writer = PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=200, height=200)
    with big.open("wb") as f:
        writer.write(f)

    r = upload(client, big)

    assert r.status_code == 413
    assert r.json() == {"detail": "The PDF has 3 pages; the limit is 2"}


def test_requests_get_an_id_and_a_json_log_line_without_secrets(
    client: TestClient, sample_pdf: Path, use_fake_llm: Callable, caplog: pytest.LogCaptureFixture
) -> None:
    upload(client, sample_pdf)
    use_fake_llm("They go to quarantine.", [1])
    caplog.set_level(logging.INFO, logger="docassist")

    r = client.post(
        f"{API}/chat",
        json={"question": "my private question text"},
        headers={"Authorization": "Basic ZGVtbzpzZWNyZXQ=", "X-Request-ID": "abc-123"},
    )

    assert r.headers["x-request-id"] == "abc-123"  # a harmless client ID is kept, so logs and reports match
    lines = [json.loads(rec.message) for rec in caplog.records if rec.name == "docassist.access"]
    [line] = [x for x in lines if x["path"] == "/api/v1/chat"]  # the upload before it is logged too
    assert line["request_id"] == "abc-123"
    assert (line["method"], line["path"], line["status"]) == ("POST", "/api/v1/chat", 200)
    assert isinstance(line["ms"], int)
    assert "my private question text" not in caplog.text  # no bodies in logs
    assert "ZGVtbzpzZWNyZXQ=" not in caplog.text  # no credentials in logs


def test_a_suspicious_request_id_is_replaced(client: TestClient) -> None:
    r = client.get(f"{API}/health", headers={"X-Request-ID": "<script>" + "x" * 100})

    assert re.fullmatch(r"[0-9a-f]{12}", r.headers["x-request-id"])  # our own ID instead


def test_health_reports_the_deployed_version(client: TestClient) -> None:
    assert client.get(f"{API}/health").json()["version"] == "dev"  # the commit SHA in production


# --- refusal detection: the structured signal decides, not the exact wording ---------------------

REWORDED_REFUSAL = "The documents don't say anything about that."  # is_refusal() can't recognise this


def test_reworded_refusal_has_no_sources_on_chat(client: TestClient, sample_pdf: Path, use_fake_llm: Callable) -> None:
    upload(client, sample_pdf)
    use_fake_llm(REWORDED_REFUSAL, [1], found=False)  # the model refuses in its own words but still lists chunk 1

    body = client.post(f"{API}/chat", json={"question": "What is the capital of France?"}).json()

    assert (body["answer"], body["found"], body["sources"]) == (REWORDED_REFUSAL, False, [])


def test_reworded_refusal_has_no_sources_on_stream(
    client: TestClient, sample_pdf: Path, use_fake_stream: Callable
) -> None:
    upload(client, sample_pdf)
    use_fake_stream(f"{REWORDED_REFUSAL}\nUSED:")  # bare USED line = no chunks = refusal

    kind, done = sse_events(client.post(f"{API}/chat/stream", json={"question": "Capital of France?"}).text)[-1]

    assert (kind, done["answer"], done["found"], done["sources"]) == ("done", REWORDED_REFUSAL, False, [])


def test_normal_answer_keeps_its_sources_on_both_paths(
    client: TestClient, sample_pdf: Path, use_fake_llm: Callable, use_fake_stream: Callable
) -> None:
    upload(client, sample_pdf)
    use_fake_llm("They go to quarantine.", [1])
    use_fake_stream("They go to quarantine.\nUSED: 1")
    question = {"question": "What happens to rejected lots?"}

    chat = client.post(f"{API}/chat", json=question).json()
    _, stream = sse_events(client.post(f"{API}/chat/stream", json=question).text)[-1]

    for body in (chat, stream):
        assert body["found"] is True
        assert len(body["sources"]) == 1


def test_chat_stream_cites_the_chunk_the_reranker_put_first(
    client: TestClient, sample_pdf: Path, use_fake_stream: Callable
) -> None:
    upload(client, sample_pdf)

    class PreferPage5:  # a fake cross-encoder that ranks the only chunk mentioning PPM (page 5) first
        def rerank(self, query: str, documents: list[str]) -> list[float]:
            return [1.0 if "ppm" in d.lower() else 0.0 for d in documents]

    app.dependency_overrides[get_reranker_dep] = lambda: PreferPage5()
    use_fake_stream("Quality counts for half.\nUSED: 1")  # chunk 1 = whatever retrieval ranked first

    _, done = sse_events(client.post(f"{API}/chat/stream", json={"question": "anything at all"}).text)[-1]

    assert [s["page"] for s in done["sources"]] == [5]
