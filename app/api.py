"""FastAPI service for the Accounting RAG Assistant.

Run with:  uvicorn app.api:app --reload
Then:      POST /ask  {"question": "What is the GST rate in NZ?"}
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.rag import AccountingAssistant

app = FastAPI(
    title="Accounting RAG Assistant",
    description="Answers accounting questions from a built-in knowledge "
    "base and cites the source documents for every answer.",
    version="0.1.0",
)

_assistant: AccountingAssistant | None = None


def get_assistant() -> AccountingAssistant:
    global _assistant
    if _assistant is None:
        _assistant = AccountingAssistant()
    return _assistant


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(4, ge=1, le=10)


class Source(BaseModel):
    document: str
    chunk: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    result = get_assistant().ask(request.question, k=request.k)
    return AskResponse(**result)
