from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=2000, examples=["I was charged twice for my order"])
    model: Literal["classical", "deep"] = "classical"


class ClassifyResponse(BaseModel):
    category: str
    confidence: float
    probabilities: dict[str, float]
    model: str
    latency_ms: float


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, examples=["How long do refunds take?"])
    top_k: int = Field(3, ge=1, le=10)


class Source(BaseModel):
    doc: str
    section: str
    score: float
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    grounded: bool
    mode: str
    confidence: float
    sources: list[Source]
    suggested_category: str | None = None
    latency_ms: float
