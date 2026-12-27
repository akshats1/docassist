"""POST/GET/DELETE /documents — upload (validate -> save -> index), list and delete PDFs."""

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from pypdf.errors import PdfReadError

from app.dependencies import SettingsDep, StoreDep
from app.ingest import delete_document, index_pdf, list_documents, load_pdf
from app.schemas import DocumentInfo, DocumentList, UploadResponse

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


@router.post("", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
def upload_document(
    file: UploadFile,
    store: StoreDep,
    settings: SettingsDep,
) -> UploadResponse:
    """Upload a PDF. Re-uploading the same file name replaces the old version."""
    name = safe_filename(file.filename)
    data = read_limited(file, settings.max_upload_mb * 2**20)
    if not data.startswith(b"%PDF-"):  # check the content, not just the extension
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "File is not a valid PDF")

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    path = settings.upload_dir / name
    path.write_bytes(data)
    try:
        pages = len(load_pdf(path))
        chunks = index_pdf(path, store=store)
    except PdfReadError as err:
        path.unlink(missing_ok=True)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "File is not a readable PDF") from err
    if chunks == 0:
        path.unlink(missing_ok=True)
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "No text found in the PDF (scanned image PDFs need OCR)"
        )
    return UploadResponse(id=name, chunks=chunks, pages_with_text=pages)


@router.get("", response_model=DocumentList)
def get_documents(store: StoreDep) -> DocumentList:
    """List indexed documents with their chunk counts."""
    return DocumentList(documents=[DocumentInfo(id=n, chunks=c) for n, c in list_documents(store).items()])


@router.get("/{doc_id}/file", response_class=FileResponse)
def get_document_file(doc_id: str, settings: SettingsDep) -> FileResponse:
    """Serve the stored PDF inline, so a citation link like .../file#page=3 opens at that page."""
    path = settings.upload_dir / Path(doc_id).name  # .name: no '../' tricks
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Document {doc_id!r} not found")
    return FileResponse(path, media_type="application/pdf", filename=path.name, content_disposition_type="inline")


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_document(
    doc_id: str,
    store: StoreDep,
    settings: SettingsDep,
) -> None:
    """Delete a document's chunks and its stored file."""
    if delete_document(doc_id, store) == 0:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Document {doc_id!r} not found")
    (settings.upload_dir / Path(doc_id).name).unlink(missing_ok=True)
