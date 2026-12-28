"""Request/response models for the HTTP API. Errors always use FastAPI's {"detail": "..."} shape."""

from pydantic import BaseModel, Field

from app.rag import RagAnswer, Source

__all__ = [
    "ChatRequest",
    "ChatResponse",
    "DocumentInfo",
    "DocumentList",
    "HealthResponse",
    "KeyPoint",
    "Source",
    "SummaryResponse",
    "UploadResponse",
]


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])
    documents: int = Field(description="Number of indexed documents")
    llm_model: str
    version: str = Field(description="Deployed commit SHA ('dev' locally)")


class DocumentInfo(BaseModel):
    id: str = Field(description="Document id = file name", examples=["sample_qc_manual.pdf"])
    chunks: int
    protected: bool = Field(False, description="Demo sample that can't be deleted or overwritten")


class DocumentList(BaseModel):
    documents: list[DocumentInfo]


class UploadResponse(DocumentInfo):
    pages_with_text: int


class KeyPoint(BaseModel):
    point: str = Field(description="One key point, one sentence")
    page: int = Field(description="Page the point comes from")


class SummaryResponse(BaseModel):
    """Whole-document summary: overview + key points, each citing a real page."""

    document: str
    overview: str
    key_points: list[KeyPoint]
    pages_summarized: int
    truncated: bool = Field(False, description="True if the document was too long and only its start was used")


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=1000,  # every character is input tokens = cost
        examples=["What happens to rejected lots?"],
    )


class ChatResponse(RagAnswer):
    """answer + sources [{document, page, snippet}]; sources is empty when the answer is not found."""
