"""POST /chat — question -> grounded answer + sources; POST /chat/stream — the same, streamed (SSE)."""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from langchain_core.exceptions import ModelError

from app.dependencies import ChainDep, RetrieverDep, StreamLlmDep
from app.limits import limit_asks
from app.schemas import ChatRequest, ChatResponse
from app.streaming import stream_answer

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(limit_asks)])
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


@router.post("/chat/stream", response_class=StreamingResponse, dependencies=[Depends(limit_asks)])
def chat_stream(request: ChatRequest, retrieve: RetrieverDep, llm: StreamLlmDep) -> StreamingResponse:
    """Answer a question as Server-Sent Events: `token` events while the model writes, then `done` with sources.

    Retrieval runs before the stream starts, so a search failure is still a normal HTTP error. Once streaming has
    begun the status is 200, so model failures arrive as an `error` event instead.
    """
    docs = retrieve(request.question)
    return StreamingResponse(
        stream_answer(request.question, docs, llm),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # nginx: don't buffer, send each event now
    )
