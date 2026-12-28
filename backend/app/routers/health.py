"""GET /health — cheap liveness check (never calls the LLM, so it costs nothing)."""

from fastapi import APIRouter

from app.dependencies import SettingsDep, StoreDep
from app.ingest import list_documents
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(store: StoreDep, settings: SettingsDep) -> HealthResponse:
    """Report that the API is up, how many documents are indexed, and which model answers."""
    return HealthResponse(
        status="ok",
        documents=len(list_documents(store)),
        llm_model=settings.llm_model,
        version=settings.app_version,
    )
