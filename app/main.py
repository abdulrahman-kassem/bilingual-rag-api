"""FastAPI application: bilingual question answering over indexed documents."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from .answer import generate_answer
from .config import settings
from .schemas import (
    AskRequest,
    AskResponse,
    Citation,
    DocumentInfo,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    StatsResponse,
)
from .store import DocumentStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the index once, at startup."""
    store = DocumentStore(chunk_chars=settings.chunk_chars, chunk_overlap=settings.chunk_overlap)
    store.load_directory(settings.docs_dir)
    app.state.store = store
    yield


app = FastAPI(
    title="Bilingual RAG QA API",
    version="0.1.0",
    summary="Retrieval-augmented question answering over Arabic and English documents.",
    description=(
        "Ask a question in Arabic or English and get an answer grounded in the "
        "indexed documents, with the passages that support it. Runs offline by "
        "default; set LLM_API_KEY to generate answers with any OpenAI-compatible model."
    ),
    lifespan=lifespan,
)


def get_store(request: Request) -> DocumentStore:
    store = getattr(request.app.state, "store", None)
    if store is None:  # pragma: no cover - only before startup completes
        raise HTTPException(status_code=503, detail="Index is not ready yet.")
    return store


def _document_info(store: DocumentStore, doc_id: str) -> DocumentInfo:
    document = store.get_document(doc_id)
    if document is None:  # pragma: no cover - guarded by callers
        raise HTTPException(status_code=404, detail=f"Unknown document: {doc_id}")
    return DocumentInfo(
        doc_id=document.doc_id,
        title=document.title,
        lang=document.lang,  # type: ignore[arg-type]
        chunks=len(document.chunk_ids),
        chars=len(document.text),
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request) -> HealthResponse:
    store = get_store(request)
    return HealthResponse(status="ok", documents=store.document_count, chunks=store.chunk_count)


@app.get("/stats", response_model=StatsResponse, tags=["system"])
def stats(request: Request) -> StatsResponse:
    store = get_store(request)
    return StatsResponse(
        documents=store.document_count,
        chunks=store.chunk_count,
        retriever="bm25",
        llm_enabled=settings.llm_enabled,
        llm_model=settings.llm_model if settings.llm_enabled else None,
    )


@app.get("/documents", response_model=list[DocumentInfo], tags=["documents"])
def list_documents(request: Request) -> list[DocumentInfo]:
    store = get_store(request)
    return [_document_info(store, document.doc_id) for document in store.documents()]


@app.post("/ingest", response_model=IngestResponse, status_code=201, tags=["documents"])
def ingest(payload: IngestRequest, request: Request) -> IngestResponse:
    store = get_store(request)
    document = store.add_document(payload.title, payload.text, payload.doc_id)
    return IngestResponse(
        doc=_document_info(store, document.doc_id),
        total_documents=store.document_count,
        total_chunks=store.chunk_count,
    )


@app.post("/ask", response_model=AskResponse, tags=["qa"])
def ask(payload: AskRequest, request: Request) -> AskResponse:
    store = get_store(request)
    if payload.mode == "llm" and not settings.llm_enabled:
        raise HTTPException(
            status_code=400,
            detail="mode='llm' needs LLM_API_KEY (and optionally LLM_BASE_URL, LLM_MODEL).",
        )

    started = time.perf_counter()
    hits = store.search(payload.question, k=payload.top_k)
    answer, found, used_mode, notice = generate_answer(
        payload.question, hits, payload.mode, settings
    )
    latency_ms = round((time.perf_counter() - started) * 1000, 2)

    citations = [
        Citation(
            doc_id=chunk.doc_id,
            title=chunk.title,
            chunk_id=chunk.chunk_id,
            score=score,
            snippet=chunk.text[:280].replace("\n", " ").strip(),
        )
        for chunk, score in hits
    ]
    return AskResponse(
        question=payload.question,
        answer=answer,
        answer_found=found,
        mode=used_mode,  # type: ignore[arg-type]
        citations=citations,
        latency_ms=latency_ms,
        notice=notice,
    )
