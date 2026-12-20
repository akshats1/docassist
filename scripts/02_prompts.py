"""Prompt templates, LCEL and structured output.

Run from the repo root with the backend venv:
    backend/.venv/bin/python scripts/02_prompts.py
"""

import os
from typing import Literal

from dotenv import find_dotenv, load_dotenv
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv(find_dotenv())


class DocSummary(BaseModel):
    """The fixed shape every summary must have."""

    title: str = Field(description="Short title, at most 8 words")
    doc_type: Literal["procedure", "policy", "report", "other"]
    summary: str = Field(description="At most 2 sentences")
    key_points: list[str] = Field(
        description="3-5 short, specific facts from the text, including any actions with owner and due date"
    )


SYSTEM_PROMPT = """You summarise business documents for busy engineers.
Rules:
- Use only facts stated in the text. Do not add outside knowledge.
- Keep the summary to at most 2 sentences."""

HUMAN_TEMPLATE = "Summarise this document:\n\n{text}"

# (input text, ideal DocSummary) pairs. Each becomes a human/ai message pair placed before the real
# question, so the model copies the style. The CAPA example teaches the "actions with owner" case.
# Never reuse the test texts below as examples.
FEW_SHOT_EXAMPLES: list[tuple[str, DocSummary]] = [
    (
        # INPUT: a small fake document
        """HR Policy HR-12: Annual leave. Staff get 18 days of paid leave per year.
Requests must be approved by the line manager at least 7 days in advance.
Up to 5 unused days can be carried to next year; the rest lapse on 31 March.""",
        # OUTPUT: the perfect summary, written by you
        DocSummary(
            title="Annual Leave Policy HR-12",
            doc_type="policy",
            summary=(
                "Staff get 18 paid leave days a year, approved by the line manager 7 days ahead. "
                "Up to 5 unused days carry over; the rest lapse on 31 March."
            ),
            key_points=[
                "18 paid leave days per year",
                "Line manager approval at least 7 days in advance",
                "Max 5 days carried over; rest lapse on 31 March",
            ],
        ),
    ),
    (
        """CAPA-114, 3 Dec. Supplier Bharat Castings sent lot 7781 of 1,200 brackets.
Incoming inspection found 36 brackets (3%) with porosity above the 0.5 mm limit.
Containment: lot 7781 quarantined; 100% inspection of brackets already on line 2.
Corrective action: supplier to add X-ray check before dispatch. Owner: P. Mehta, due 15 Jan.""",
        DocSummary(
            title="CAPA-114 Bharat Castings Bracket Porosity",
            doc_type="report",
            summary=(
                "Incoming inspection found 36 of 1,200 brackets in lot 7781 with porosity above the 0.5 mm limit. "
                "The lot is quarantined and the supplier will add an X-ray check before dispatch."
            ),
            key_points=[
                "36 of 1,200 brackets (3%) in lot 7781 had porosity above 0.5 mm",
                "Containment: lot 7781 quarantined; 100% inspection of brackets on line 2",
                "Corrective action: supplier X-ray check before dispatch; owner P. Mehta, due 15 Jan",
            ],
        ),
    ),
]

few_shot = FewShotChatMessagePromptTemplate(
    example_prompt=ChatPromptTemplate.from_messages([("human", HUMAN_TEMPLATE), ("ai", "{output}")]),
    examples=[{"text": text, "output": ideal.model_dump_json()} for text, ideal in FEW_SHOT_EXAMPLES],
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        few_shot,
        ("human", HUMAN_TEMPLATE),
    ]
)

SAMPLE_TEXT = """Incoming Inspection Procedure QP-07, rev C.
All raw material lots must be inspected within 24 hours of arrival.
Sample size follows ANSI Z1.4 level II. Lots with more than 2 critical defects are rejected
and the supplier is notified within 48 hours. Results are logged in the QMS by the inspector."""

# Messier inputs: an email with chit-chat, and a short incident note with numbers.
EXTRA_TEXTS = [
    """Hi team, hope everyone had a good weekend! Quick update from the Pune plant: line 3 OEE was
78% in November vs a 85% target, mostly due to two unplanned stoppages on the filler (14 h total).
Maintenance has ordered spare seals; ETA Dec 20. Also, the canteen will close early on Friday. Thanks, Ravi""",
    """NCR-2291. 12 Dec. Customer Acme returned 40 of 500 units (8%) for cracked housings.
Root cause: mould temperature set 15 C below spec after changeover. Containment: 100% inspection of
stock. Corrective action: add mould temperature to changeover checklist. Owner: S. Rao, due 10 Jan.""",
]


def build_chain() -> Runnable:
    """prompt -> model constrained to the DocSummary schema."""
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("LLM_MODEL") or "gemini-3.1-flash-lite",
        temperature=0.0,
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "512")),
        max_retries=2,
        timeout=30,
    )
    return prompt | llm.with_structured_output(DocSummary)


def main() -> None:
    """Summarise several texts in one parallel batch; print each validated DocSummary."""
    texts = [SAMPLE_TEXT, *EXTRA_TEXTS]
    results = build_chain().batch([{"text": t} for t in texts])
    for result in results:
        print(f"\n--- {type(result).__name__} ---")
        print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
