"""FastAPI HTTP service exposing DenseLex ingestion, query, and health endpoints."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from denselex import __version__
from denselex.config import Settings, get_settings
from denselex.pipeline import DenseLexPipeline
from denselex.schemas import (
    DeleteDocumentResponse,
    DocumentListResponse,
    HealthResponse,
    IngestResponse,
    IngestTextRequest,
    QueryRequest,
    QueryResponse,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a configured FastAPI application with an isolated pipeline instance."""
    resolved = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        pipeline = DenseLexPipeline(resolved)
        if resolved.auto_seed and pipeline.retriever.total_chunks() == 0:
            pipeline.ingest_directory(resolved.sample_docs_dir)
        application.state.pipeline = pipeline
        yield
        pipeline.close()

    application = FastAPI(
        title="DenseLex RAG Pipeline",
        version=__version__,
        description=(
            "Hybrid search RAG pipeline combining Qdrant dense vectors, BM25 lexical search, "
            "Reciprocal Rank Fusion (RRF), reranking, and citation-verified answers."
        ),
        lifespan=lifespan,
    )

    def _pipe() -> DenseLexPipeline:
        return application.state.pipeline  # type: ignore[no-any-return]

    @application.get("/")
    def root() -> dict[str, str]:
        return {
            "service": "denselex-rag-pipeline",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
        }

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return _pipe().health()

    @application.get("/v1/documents", response_model=DocumentListResponse)
    def list_documents() -> DocumentListResponse:
        return _pipe().list_documents()

    @application.delete("/v1/documents/{doc_id}", response_model=DeleteDocumentResponse)
    def delete_document(doc_id: str) -> DeleteDocumentResponse:
        res = _pipe().delete_document(doc_id)
        if not res.deleted:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return res

    @application.post("/v1/ingest", response_model=IngestResponse, status_code=201)
    def ingest_text(payload: IngestTextRequest) -> IngestResponse:
        return _pipe().ingest_text(
            source=payload.source,
            text=payload.text,
            doc_id=payload.doc_id,
            section=payload.section,
            page=payload.page,
        )

    @application.post("/v1/ingest/file", response_model=IngestResponse, status_code=201)
    async def ingest_file(
        file: Annotated[UploadFile, File()],
        doc_id: Annotated[str | None, Form()] = None,
    ) -> IngestResponse:
        filename = file.filename or "upload.txt"
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            return _pipe().ingest_bytes(filename=filename, data=data, doc_id=doc_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/v1/query", response_model=QueryResponse)
    def query(payload: QueryRequest) -> QueryResponse:
        return _pipe().query(
            question=payload.question,
            top_k=payload.top_k,
            doc_filter=payload.doc_filter,
            min_confidence=payload.min_confidence,
            mode=payload.mode,
            rerank=payload.rerank,
        )

    return application


app = create_app()
