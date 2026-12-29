"""BM25 lexical search index with small-corpus / negative-IDF safeguards."""

from __future__ import annotations

from rank_bm25 import BM25Okapi

from denselex.retrieval.text_utils import tokenize
from denselex.schemas import DocumentChunk


class BM25Index:
    """In-memory BM25Okapi index synced with indexed DocumentChunk records."""

    def __init__(self) -> None:
        self._chunks: list[DocumentChunk] = []
        self._tokens: list[list[str]] = []
        self._token_sets: list[set[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def chunks(self) -> list[DocumentChunk]:
        return list(self._chunks)

    def rebuild(self, chunks: list[DocumentChunk]) -> None:
        """Rebuild the BM25 index from the given chunk snapshot."""
        self._chunks = list(chunks)
        self._tokens = [tokenize(c.text, drop_stopwords=True, stem=True) for c in self._chunks]
        self._token_sets = [set(toks) for toks in self._tokens]
        self._bm25 = BM25Okapi(self._tokens) if len(self._chunks) >= 2 else None

    def search(
        self,
        query: str,
        top_k: int,
        doc_filter: str | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Return (chunk, bm25_score) pairs sorted descending; excludes zero-overlap hits."""
        if not self._chunks or top_k <= 0:
            return []
        q_tokens = tokenize(query, drop_stopwords=True, stem=True)
        if not q_tokens:
            return []
        q_set = set(q_tokens)

        raw_scores = self._bm25.get_scores(q_tokens) if self._bm25 is not None else None
        scored: list[tuple[DocumentChunk, float]] = []

        for idx, chunk in enumerate(self._chunks):
            if doc_filter and chunk.doc_id != doc_filter:
                continue
            overlap = q_set & self._token_sets[idx]
            if not overlap:
                continue
            coverage = len(overlap) / max(1, len(q_set))
            if raw_scores is not None and float(raw_scores[idx]) > 0.0:
                score = float(raw_scores[idx])
            else:
                # Fallback when corpus is tiny (N=1) or term appears in every chunk (IDF <= 0).
                score = coverage
            scored.append((chunk, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
