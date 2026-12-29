"""Qdrant vector store wrapper supporting memory, local disk, and server modes."""

from __future__ import annotations

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from denselex.config import Settings
from denselex.schemas import DocumentChunk

_POINT_NS = uuid.UUID("72a4f4a0-2f89-4f5c-b9f3-6b0b50d601e1")


def chunk_point_id(chunk_id: str) -> str:
    """Derive a deterministic UUIDv5 Qdrant point ID from chunk_id."""
    return str(uuid.uuid5(_POINT_NS, chunk_id))


class QdrantStore:
    """Thin Qdrant wrapper using query_points() (qdrant-client >= 1.16)."""

    def __init__(self, settings: Settings, vector_dim: int) -> None:
        self._collection = settings.collection
        self._dim = vector_dim
        if settings.qdrant_mode == "memory":
            self._client = QdrantClient(":memory:")
        elif settings.qdrant_mode == "disk":
            self._client = QdrantClient(path=settings.qdrant_path)
        else:
            api_key = settings.qdrant_api_key or None
            self._client = QdrantClient(url=settings.qdrant_url, api_key=api_key)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
            )

    def upsert_chunks(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        """Upsert chunk embeddings and provenance metadata into Qdrant."""
        if not chunks:
            return
        points = [
            PointStruct(
                id=chunk_point_id(chunk.chunk_id),
                vector=vec,
                payload=chunk.model_dump(),
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(collection_name=self._collection, points=points)

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        doc_filter: str | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Query nearest dense vectors using Qdrant's query_points API."""
        if top_k <= 0:
            return []
        q_filter = None
        if doc_filter:
            q_filter = Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_filter))]
            )
        response = self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        hits: list[tuple[DocumentChunk, float]] = []
        for point in response.points:
            if point.payload is None:
                continue
            hits.append((DocumentChunk.model_validate(point.payload), float(point.score)))
        return hits

    def delete_document(self, doc_id: str) -> None:
        """Delete all vector points belonging to doc_id."""
        flt = Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
        self._client.delete(
            collection_name=self._collection,
            points_selector=FilterSelector(filter=flt),
        )

    def all_chunks(self) -> list[DocumentChunk]:
        """Scroll and return all DocumentChunk payloads stored in the collection."""
        chunks: list[DocumentChunk] = []
        offset = None
        while True:
            points, next_offset = self._client.scroll(
                collection_name=self._collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                if point.payload is not None:
                    chunks.append(DocumentChunk.model_validate(point.payload))
            if next_offset is None:
                break
            offset = next_offset
        return chunks

    def count(self) -> int:
        """Return total point count in the collection."""
        return int(self._client.count(collection_name=self._collection, exact=True).count)

    def close(self) -> None:
        """Release underlying Qdrant client connections/locks."""
        self._client.close()
