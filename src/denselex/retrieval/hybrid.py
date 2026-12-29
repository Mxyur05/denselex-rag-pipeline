"""Hybrid retriever combining Qdrant dense search, BM25, RRF fusion, and reranking."""

from __future__ import annotations

from dataclasses import dataclass

from denselex.config import RetrievalMode, Settings
from denselex.retrieval.bm25_index import BM25Index
from denselex.retrieval.embeddings import Embedder
from denselex.retrieval.reranker import Reranker
from denselex.retrieval.vector_store import QdrantStore
from denselex.schemas import DocumentChunk, DocumentInfo


@dataclass
class FusedCandidate:
    """Retrieved chunk carrying per-channel scores across fusion and reranking."""

    chunk: DocumentChunk
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_score: float = 0.0


def reciprocal_rank_fusion(
    dense_hits: list[tuple[DocumentChunk, float]],
    bm25_hits: list[tuple[DocumentChunk, float]],
    rrf_k: int = 60,
) -> list[FusedCandidate]:
    """Fuse dense and lexical rankings using Reciprocal Rank Fusion."""
    merged: dict[str, FusedCandidate] = {}

    for rank, (chunk, score) in enumerate(dense_hits, start=1):
        entry = merged.get(chunk.chunk_id)
        if entry is None:
            entry = FusedCandidate(chunk=chunk)
            merged[chunk.chunk_id] = entry
        entry.dense_score = round(score, 6)
        entry.rrf_score += 1.0 / (rrf_k + rank)

    for rank, (chunk, score) in enumerate(bm25_hits, start=1):
        entry = merged.get(chunk.chunk_id)
        if entry is None:
            entry = FusedCandidate(chunk=chunk)
            merged[chunk.chunk_id] = entry
        entry.bm25_score = round(score, 6)
        entry.rrf_score += 1.0 / (rrf_k + rank)

    ordered = sorted(merged.values(), key=lambda item: item.rrf_score, reverse=True)
    for item in ordered:
        item.rrf_score = round(item.rrf_score, 6)
        item.final_score = item.rrf_score
    return ordered


class HybridRetriever:
    """Stateful dual-index retriever backed by Qdrant and BM25."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        store: QdrantStore,
        reranker: Reranker,
    ) -> None:
        self._settings = settings
        self.embedder = embedder
        self.store = store
        self.reranker = reranker
        self._bm25 = BM25Index()
        self._chunks: dict[str, DocumentChunk] = {}
        self._sync_from_store()

    def _sync_from_store(self) -> None:
        existing = self.store.all_chunks()
        self._chunks = {c.chunk_id: c for c in existing}
        self._bm25.rebuild(list(self._chunks.values()))

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Index chunks into Qdrant and refresh the in-memory BM25 corpus."""
        if not chunks:
            return
        doc_ids = {c.doc_id for c in chunks}
        for doc_id in doc_ids:
            self.store.delete_document(doc_id)
            self._chunks = {
                cid: c for cid, c in self._chunks.items() if c.doc_id != doc_id
            }

        vectors = self.embedder.embed_texts([c.text for c in chunks])
        self.store.upsert_chunks(chunks, vectors)
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
        self._bm25.rebuild(list(self._chunks.values()))

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document from both Qdrant and BM25; return True if anything existed."""
        existed = any(c.doc_id == doc_id for c in self._chunks.values())
        if not existed:
            return False
        self.store.delete_document(doc_id)
        self._chunks = {cid: c for cid, c in self._chunks.items() if c.doc_id != doc_id}
        self._bm25.rebuild(list(self._chunks.values()))
        return True

    def list_documents(self) -> list[DocumentInfo]:
        """Aggregate indexed chunks per document ID."""
        grouped: dict[str, list[DocumentChunk]] = {}
        for chunk in self._chunks.values():
            grouped.setdefault(chunk.doc_id, []).append(chunk)
        docs = [
            DocumentInfo(
                doc_id=doc_id,
                source=items[0].source,
                chunk_count=len(items),
                pages=sorted({c.page for c in items}),
            )
            for doc_id, items in grouped.items()
        ]
        docs.sort(key=lambda d: d.doc_id)
        return docs

    def total_chunks(self) -> int:
        return len(self._chunks)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        mode: RetrievalMode = "hybrid",
        doc_filter: str | None = None,
        rerank: bool = True,
    ) -> tuple[list[FusedCandidate], dict[str, int | bool]]:
        """Run requested retrieval mode, fuse ranks, optionally rerank, and return telemetry."""
        limit = top_k or self._settings.top_k_final
        dense_hits: list[tuple[DocumentChunk, float]] = []
        bm25_hits: list[tuple[DocumentChunk, float]] = []

        if mode in {"hybrid", "dense"}:
            q_vec = self.embedder.embed_query(query)
            dense_hits = self.store.search(
                query_vector=q_vec,
                top_k=self._settings.top_k_dense,
                doc_filter=doc_filter,
            )

        if mode in {"hybrid", "bm25"}:
            bm25_hits = self._bm25.search(
                query=query,
                top_k=self._settings.top_k_bm25,
                doc_filter=doc_filter,
            )

        fused = reciprocal_rank_fusion(
            dense_hits=dense_hits,
            bm25_hits=bm25_hits,
            rrf_k=self._settings.rrf_k,
        )

        did_rerank = False
        if rerank and fused and self.reranker.name != "none":
            reranked = self.reranker.rerank(
                query=query,
                candidates=[(item.chunk, item.rrf_score) for item in fused],
                top_k=limit,
            )
            lookup = {item.chunk.chunk_id: item for item in fused}
            final_items: list[FusedCandidate] = []
            for chunk, rr_score in reranked:
                cand = lookup[chunk.chunk_id]
                cand.rerank_score = rr_score
                cand.final_score = rr_score
                final_items.append(cand)
            did_rerank = True
        else:
            # Normalize raw RRF into [0, 1] when reranking is disabled.
            channels = 2 if mode == "hybrid" else 1
            max_possible = channels / (self._settings.rrf_k + 1)
            final_items = fused[:limit]
            for item in final_items:
                item.final_score = round(min(1.0, item.rrf_score / max_possible), 6)

        stats: dict[str, int | bool] = {
            "candidates_dense": len(dense_hits),
            "candidates_bm25": len(bm25_hits),
            "fused_count": len(fused),
            "reranked": did_rerank,
        }
        return final_items, stats
