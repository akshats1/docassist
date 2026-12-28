"""Streaming answers over Server-Sent Events (SSE): words appear while the model writes them.

Structured output (JSON) can't be shown while it is half-written, so the streaming prompt asks for plain text that
ends with a line like "USED: 1, 3". The text is streamed as it arrives; anything that could be the start of that
marker line is held back, and when the model is done the chunk numbers are parsed and the citations are built
from metadata, exactly as in rag.py. The model never writes a citation itself.

Events sent to the browser:
    event: token   data: {"text": "..."}                 a piece of the answer
    event: done    data: {"answer": "...", "sources": []}  the final answer + citations (same shape as /chat)
    event: error   data: {"detail": "..."}               the model failed mid-answer
"""

import json
import logging
import re
from collections.abc import Iterator

from langchain_core.documents import Document
from langchain_core.exceptions import ModelError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from app.rag import STREAM_SYSTEM_PROMPT, RagAnswer, build_sources, format_context, is_refusal

logger = logging.getLogger("docassist")

STREAM_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", STREAM_SYSTEM_PROMPT),
        ("human", "<context>\n{context}\n</context>\n\nQuestion: {question}"),
    ]
)
MARKER = re.compile(r"(?m)^[ \t]*USED:")  # start of the final "USED: 1, 3" line
USED_LINE = re.compile(r"(?m)^[ \t]*USED:(.*)$")


class MarkerFilter:
    """Pass streamed text through, but never show the final 'USED: ...' line.

    The marker can arrive split across pieces ("...\\nUS" + "ED: 1"), so the last few characters are held back
    until it is clear they are not the start of the marker.
    """

    HOLD = 12  # a little longer than "\nUSED:" with some spaces

    def __init__(self) -> None:
        self.full = ""  # everything the model wrote, marker included
        self._pending = ""
        self._done = False

    def feed(self, piece: str) -> str:
        """Add a streamed piece; return the text that is now safe to show."""
        self.full += piece
        if self._done:
            return ""
        self._pending += piece
        match = MARKER.search(self._pending)
        if match:
            safe, self._pending, self._done = self._pending[: match.start()], "", True
            return safe
        safe, self._pending = self._pending[: -self.HOLD], self._pending[-self.HOLD :]
        return safe

    def flush(self) -> str:
        """End of stream: return whatever was held back (unless it was the marker)."""
        safe, self._pending = ("" if self._done else self._pending), ""
        return safe


def parse_final(full: str) -> tuple[str, list[int]]:
    """Split the model's full output into (answer text, chunk numbers from the USED line)."""
    match = USED_LINE.search(full)
    if not match:
        logger.warning("Streamed answer had no USED line; returning it without citations")
        return full.strip(), []
    return full[: match.start()].strip(), [int(n) for n in re.findall(r"\d+", match.group(1))]


def sse(event: str, data: dict) -> str:
    """Format one Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def stream_answer(question: str, docs: list[Document], llm: Runnable) -> Iterator[str]:
    """Yield SSE events: answer tokens as they arrive, then the final answer with citations built from metadata."""
    messages = STREAM_PROMPT.invoke({"context": format_context(docs), "question": question})
    marker_filter = MarkerFilter()
    try:
        for chunk in llm.stream(messages):
            if safe := marker_filter.feed(chunk.text):
                yield sse("token", {"text": safe})
        if tail := marker_filter.flush():
            yield sse("token", {"text": tail})
    except ModelError:
        logger.warning("Model error while streaming an answer", exc_info=True)
        yield sse("error", {"detail": "The AI service is busy, please try again"})
        return
    except Exception:  # the HTTP status is already 200, so failures must be reported as an event
        logger.exception("Unexpected error while streaming an answer")
        yield sse("error", {"detail": "Something went wrong while writing the answer"})
        return
    answer, used = parse_final(marker_filter.full)
    found = bool(used) and not is_refusal(answer)  # a bare "USED:" (no chunk numbers) is the refusal signal
    sources = build_sources(docs, used) if found else []
    yield sse("done", RagAnswer(answer=answer, sources=sources, found=found).model_dump())
