"""Request and response models for the HTTP API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        examples=["ما هي مواعيد عمل العيادة؟"],
    )
    top_k: int = Field(4, ge=1, le=10, description="How many chunks to retrieve.")
    mode: Literal["auto", "extractive", "llm"] = Field(
        "auto",
        description="auto uses the LLM when configured, otherwise the local answerer.",
    )


class Citation(BaseModel):
    doc_id: str
    title: str
    chunk_id: int
    score: float
    snippet: str


class AskResponse(BaseModel):
    question: str
    answer: str
    answer_found: bool
    mode: Literal["extractive", "llm"]
    citations: list[Citation]
    latency_ms: float
    notice: Optional[str] = None


class DocumentInfo(BaseModel):
    doc_id: str
    title: str
    lang: Literal["ar", "en", "mixed"]
    chunks: int
    chars: int


class IngestRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=20)
    doc_id: Optional[str] = Field(None, description="Optional stable id; derived from the title otherwise.")


class IngestResponse(BaseModel):
    doc: DocumentInfo
    total_documents: int
    total_chunks: int


class StatsResponse(BaseModel):
    documents: int
    chunks: int
    retriever: str
    llm_enabled: bool
    llm_model: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int
