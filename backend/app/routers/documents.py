"""POST/GET/DELETE /documents — upload (validate -> save -> index), list and delete PDFs."""

import re
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from langchain_core.exceptions import ModelError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.dependencies import SettingsDep, StoreDep, SummaryLlmDep
from app.ingest import clean_pages, delete_document, index_pdf, list_documents, load_pdf
from app.limits import limit_asks, limit_uploads
from app.schemas import DocumentInfo, DocumentList, SummaryResponse, UploadResponse
from app.summary import summarize

router = APIRouter(prefix="/documents", tags=["documents"])

READ_BLOCK = 1024 * 1024  # read uploads 1 MB at a time


def safe_filename(name: str | None) -> str:
    """Strip any path (blocks '../../x.pdf') and unusual characters; require a .pdf name."""
    base = Path(name or "").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not cleaned.lower().endswith(".pdf") or cleaned.lower() == ".pdf":
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Only .pdf files are accepted")
    return cleaned


def read_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Read the upload in blocks and stop as soon as it exceeds the limit (never load a huge file)."""
    data = bytearray()
    while block := file.file.read(READ_BLOCK):
        data.extend(block)
        if len(data) > max_bytes:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"File is larger than {max_bytes // 2**20} MB")
    return bytes(data)


@router.post(
    "", response_model=UploadResponse, status_code=status.HTTP_201_CREATED, dependencies=[Depends(limit_uploads)]
)
def upload_document(
    file: UploadFile,
    store: StoreDep,
    settings: SettingsDep,
) -> UploadResponse:
    """Upload a PDF. Re-uploading the same file name replaces the old version (except protected samples)."""
    name = safe_filename(file.filename)
    protected = name in settings.protected_document_set
    if protected and name in list_documents(store):  # the first upload (seeding the demo) is allowed
        raise HTTPException(status.HTTP_409_CONFLICT, f"{name!r} is a protected sample; rename your file")
    data = read_limited(file, settings.max_upload_mb * 2**20)
    if not data.startswith(b"%PDF-"):  # check the content, not just the extension
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "File is not a valid PDF")

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    # Index a temporary copy first and only then move it into place: a broken re-upload must never destroy the
    # working version, and any failure (even an unexpected one) leaves no orphan file behind.
    with tempfile.TemporaryDirectory(dir=settings.upload_dir) as tmp:
        tmp_path = Path(tmp) / name  # same file name -> same document id in the chunk metadata
        tmp_path.write_bytes(data)
        try:
            if (n_pages := len(PdfReader(tmp_path).pages)) > settings.max_pdf_pages:
                raise HTTPException(
                    status.HTTP_413_CONTENT_TOO_LARGE,
                    f"The PDF has {n_pages} pages; the limit is {settings.max_pdf_pages}",
                )
            pages = len(load_pdf(tmp_path))
            chunks = index_pdf(tmp_path, store=store)  # replaces old chunks only when there are new ones
        except PdfReadError as err:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "File is not a readable PDF") from err
        if chunks == 0:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "No text found in the PDF (scanned image PDFs need OCR)"
            )
        tmp_path.replace(settings.upload_dir / name)  # atomic rename on the same disk
    return UploadResponse(id=name, chunks=chunks, pages_with_text=pages, protected=protected)


@router.get("", response_model=DocumentList)
def get_documents(store: StoreDep, settings: SettingsDep) -> DocumentList:
    """List indexed documents with their chunk counts; protected samples are flagged."""
    protected = settings.protected_document_set
    return DocumentList(
        documents=[DocumentInfo(id=n, chunks=c, protected=n in protected) for n, c in list_documents(store).items()]
    )


@router.get("/{doc_id}/file", response_class=FileResponse)
def get_document_file(doc_id: str, settings: SettingsDep) -> FileResponse:
    """Serve the stored PDF inline, so a citation link like .../file#page=3 opens at that page."""
    path = settings.upload_dir / Path(doc_id).name  # .name: no '../' tricks
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Document {doc_id!r} not found")
    return FileResponse(path, media_type="application/pdf", filename=path.name, content_disposition_type="inline")


@router.post("/{doc_id}/summary", response_model=SummaryResponse, dependencies=[Depends(limit_asks)])
def summarize_document(doc_id: str, settings: SettingsDep, llm: SummaryLlmDep) -> SummaryResponse:
    """Summarize a whole document: overview + key points with pages. Costs one LLM call (POST, not GET)."""
    path = settings.upload_dir / Path(doc_id).name
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Document {doc_id!r} not found")
    try:
        return summarize(path.name, clean_pages(load_pdf(path)), llm, settings.summary_max_chars)
    except ModelError as err:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The AI service is busy, please try again") from err


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_document(
    doc_id: str,
    store: StoreDep,
    settings: SettingsDep,
) -> None:
    """Delete a document's chunks and its stored file (protected samples can't be deleted)."""
    if doc_id in settings.protected_document_set:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"{doc_id!r} is a protected sample and can't be deleted")
    if delete_document(doc_id, store) == 0:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Document {doc_id!r} not found")
    (settings.upload_dir / Path(doc_id).name).unlink(missing_ok=True)
