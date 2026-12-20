"""POST /chat — question -> grounded answer + sources."""

from fastapi import APIRouter, HTTPException, status
from langchain_core.exceptions import ModelError

from app.dependencies import ChainDep
from app.schemas import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, chain: ChainDep) -> ChatResponse:
    """Answer a question from the indexed documents.

    Plain `def`, not `async def`: the chain makes blocking calls (embedding, Chroma, Gemini), so FastAPI
    runs it in its thread pool instead of freezing the event loop for other requests.
    """
    try:
        result = chain.invoke(request.question)
    except ModelError as err:  # rate limit, timeout, provider outage: retrying later can work
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The AI service is busy, please try again") from err
    return ChatResponse(**result.model_dump())
