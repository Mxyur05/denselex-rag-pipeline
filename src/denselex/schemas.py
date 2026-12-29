"""Strict Pydantic v2 schemas for ingestion, retrieval, citations, and API responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from denselex.config import RetrievalMode


class DocumentChunk(BaseModel):
    """Atomic indexed text unit with source, page, and section provenance."""

    chunk_id: str
    doc_id: str
    source: str
    page: int = Field(ge=1)
    section: str | None = None
    text: str
    token_count: int = Field(ge=0)


class IngestTextRequest(BaseModel):
    """Payload for ingesting raw text or Markdown directly."""

    source: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)
    doc_id: str | None = Field(default=None, max_length=128)
    section: str | None = Field(default=None, max_length=200)
    page: int = Field(default=1, ge=1)


class IngestResponse(BaseModel):
    """Summary returned after indexing a document."""

    doc_id: str
    source: str
    chunks_indexed: int = Field(ge=0)
    total_chunks: int = Field(ge=0)


class DocumentInfo(BaseModel):
    """Metadata summary for one indexed document."""

    doc_id: str
    source: str
    chunk_count: int = Field(ge=0)
    pages: list[int] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Collection inventory response."""

    total_documents: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    documents: list[DocumentInfo] = Field(default_factory=list)


class DeleteDocumentResponse(BaseModel):
    """Result returned after deleting a document."""

    doc_id: str
    deleted: bool
    remaining_chunks: int = Field(ge=0)


class QueryRequest(BaseModel):
    """Request body for grounded hybrid RAG querying."""

    question: str = Field(min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_filter: str | None = Field(default=None, max_length=128)
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    mode: RetrievalMode = "hybrid"
    rerank: bool = True


class Citation(BaseModel):
    """Source citation mapped to an inline [N] reference inside an answer."""

    citation_id: int = Field(ge=1)
    chunk_id: str
    doc_id: str
    source: str
    page: int = Field(ge=1)
    section: str | None = None
    snippet: str
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class RetrievalTrace(BaseModel):
    """Observability metadata explaining how a query was served."""

    mode: RetrievalMode
    candidates_dense: int = Field(ge=0)
    candidates_bm25: int = Field(ge=0)
    fused_count: int = Field(ge=0)
    reranked: bool
    top_score: float
    latency_ms: float = Field(ge=0.0)
    provider_embed: str
    provider_rerank: str
    provider_llm: str


class QueryResponse(BaseModel):
    """Grounded answer payload with verified citations and refusal flag."""

    question: str
    answer: str
    refused: bool
    refusal_reason: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[Citation] = Field(default_factory=list)
    trace: RetrievalTrace


class HealthResponse(BaseModel):
    """Service readiness and active backend summary."""

    status: Literal["ok"]
    version: str
    qdrant_mode: str
    collection: str
    embed_provider: str
    rerank_provider: str
    llm_provider: str
    total_documents: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
