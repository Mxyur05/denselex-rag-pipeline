"""High-level DenseLex RAG pipeline facade combining ingest, retrieval, and generation."""

from __future__ import annotations

import time
from pathlib import Path

from denselex import __version__
from denselex.config import RetrievalMode, Settings, get_settings
from denselex.generation.synthesizer import synthesize_answer
from denselex.ingest.chunker import chunk_pages, slugify_doc_id
from denselex.ingest.loader import SUPPORTED_EXTENSIONS, LoadedPage, load_bytes, load_file
from denselex.retrieval.embeddings import build_embedder
from denselex.retrieval.hybrid import HybridRetriever
from denselex.retrieval.reranker import build_reranker
from denselex.retrieval.vector_store import QdrantStore
from denselex.schemas import (
    DeleteDocumentResponse,
    DocumentListResponse,
    HealthResponse,
    IngestResponse,
    QueryResponse,
    RetrievalTrace,
)


class DenseLexPipeline:
    """End-to-end hybrid search RAG pipeline with citation verification."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        embedder = build_embedder(self.settings)
        reranker = build_reranker(self.settings)
        store = QdrantStore(self.settings, vector_dim=embedder.dimension)
        self.retriever = HybridRetriever(
            settings=self.settings,
            embedder=embedder,
            store=store,
            reranker=reranker,
        )

    def ingest_text(
        self,
        source: str,
        text: str,
        doc_id: str | None = None,
        section: str | None = None,
        page: int = 1,
    ) -> IngestResponse:
        """Chunk and index raw text directly into Qdrant and BM25."""
        resolved_id = doc_id.strip() if doc_id and doc_id.strip() else slugify_doc_id(source)
        pages = [LoadedPage(page=page, text=text, section=section)]
        chunks = chunk_pages(
            pages=pages,
            source=source,
            doc_id=resolved_id,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.retriever.add_chunks(chunks)
        return IngestResponse(
            doc_id=resolved_id,
            source=source,
            chunks_indexed=len(chunks),
            total_chunks=self.retriever.total_chunks(),
        )

    def ingest_bytes(
        self,
        filename: str,
        data: bytes,
        doc_id: str | None = None,
    ) -> IngestResponse:
        """Load, chunk, and index an uploaded TXT, Markdown, or PDF file."""
        pages = load_bytes(filename=filename, data=data)
        resolved_id = doc_id.strip() if doc_id and doc_id.strip() else slugify_doc_id(filename)
        chunks = chunk_pages(
            pages=pages,
            source=filename,
            doc_id=resolved_id,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.retriever.add_chunks(chunks)
        return IngestResponse(
            doc_id=resolved_id,
            source=filename,
            chunks_indexed=len(chunks),
            total_chunks=self.retriever.total_chunks(),
        )

    def ingest_file(self, path: Path | str, doc_id: str | None = None) -> IngestResponse:
        """Load and index a single document from disk."""
        file_path = Path(path)
        pages = load_file(file_path)
        resolved_id = (
            doc_id.strip() if doc_id and doc_id.strip() else slugify_doc_id(file_path.name)
        )
        chunks = chunk_pages(
            pages=pages,
            source=file_path.name,
            doc_id=resolved_id,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.retriever.add_chunks(chunks)
        return IngestResponse(
            doc_id=resolved_id,
            source=file_path.name,
            chunks_indexed=len(chunks),
            total_chunks=self.retriever.total_chunks(),
        )

    def ingest_directory(self, directory: Path | str) -> list[IngestResponse]:
        """Ingest all supported files inside directory in sorted order."""
        root = Path(directory)
        if not root.exists():
            return []
        results: list[IngestResponse] = []
        for path in sorted(root.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                results.append(self.ingest_file(path))
        return results

    def list_documents(self) -> DocumentListResponse:
        docs = self.retriever.list_documents()
        return DocumentListResponse(
            total_documents=len(docs),
            total_chunks=self.retriever.total_chunks(),
            documents=docs,
        )

    def delete_document(self, doc_id: str) -> DeleteDocumentResponse:
        deleted = self.retriever.delete_document(doc_id)
        return DeleteDocumentResponse(
            doc_id=doc_id,
            deleted=deleted,
            remaining_chunks=self.retriever.total_chunks(),
        )

    def query(
        self,
        question: str,
        top_k: int | None = None,
        doc_filter: str | None = None,
        min_confidence: float | None = None,
        mode: RetrievalMode = "hybrid",
        rerank: bool = True,
    ) -> QueryResponse:
        """Execute hybrid retrieval, reranking, citation verification, and guardrail refusal."""
        t0 = time.perf_counter()
        candidates, stats = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            mode=mode,
            doc_filter=doc_filter,
            rerank=rerank,
        )
        answer, refused, reason, confidence, citations = synthesize_answer(
            settings=self.settings,
            question=question,
            candidates=candidates,
            min_confidence=min_confidence,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        top_score = round(candidates[0].final_score, 4) if candidates else 0.0

        trace = RetrievalTrace(
            mode=mode,
            candidates_dense=int(stats["candidates_dense"]),
            candidates_bm25=int(stats["candidates_bm25"]),
            fused_count=int(stats["fused_count"]),
            reranked=bool(stats["reranked"]),
            top_score=top_score,
            latency_ms=elapsed_ms,
            provider_embed=self.retriever.embedder.name,
            provider_rerank=self.retriever.reranker.name,
            provider_llm=self.settings.llm_provider,
        )
        return QueryResponse(
            question=question,
            answer=answer,
            refused=refused,
            refusal_reason=reason,
            confidence=confidence,
            citations=citations,
            trace=trace,
        )

    def health(self) -> HealthResponse:
        docs = self.retriever.list_documents()
        return HealthResponse(
            status="ok",
            version=__version__,
            qdrant_mode=self.settings.qdrant_mode,
            collection=self.settings.collection,
            embed_provider=self.retriever.embedder.name,
            rerank_provider=self.retriever.reranker.name,
            llm_provider=self.settings.llm_provider,
            total_documents=len(docs),
            total_chunks=self.retriever.total_chunks(),
        )

    def close(self) -> None:
        self.retriever.store.close()
