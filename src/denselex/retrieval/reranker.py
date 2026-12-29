"""Pluggable rerankers: deterministic lexical cross-scorer, FastEmbed, or no-op."""

from __future__ import annotations

import math
from typing import Protocol

from denselex.config import Settings
from denselex.retrieval.text_utils import tokenize
from denselex.schemas import DocumentChunk


class Reranker(Protocol):
    """Protocol implemented by all candidate rerankers."""

    @property
    def name(self) -> str: ...

    def rerank(
        self,
        query: str,
        candidates: list[tuple[DocumentChunk, float]],
        top_k: int,
    ) -> list[tuple[DocumentChunk, float]]: ...


def _is_identifier(token: str) -> bool:
    """Return True for structured codes/thresholds like ERR-429-BUDGET or 99.95."""
    return any(ch.isdigit() for ch in token) and ("-" in token or "." in token or "_" in token)


class LexicalCrossEncoderReranker:
    """Zero-download reranker scoring weighted coverage, headings, bigrams, and RRF."""

    @property
    def name(self) -> str:
        return "lexical-cross"

    def rerank(
        self,
        query: str,
        candidates: list[tuple[DocumentChunk, float]],
        top_k: int,
    ) -> list[tuple[DocumentChunk, float]]:
        if not candidates or top_k <= 0:
            return []

        q_tokens = tokenize(query, drop_stopwords=True, stem=True)
        q_unique = list(dict.fromkeys(q_tokens))
        q_set = set(q_unique)
        q_bigrams = {(q_tokens[i], q_tokens[i + 1]) for i in range(len(q_tokens) - 1)}
        q_phrase = " ".join(tokenize(query, drop_stopwords=False, stem=False))

        doc_tokens = [tokenize(c.text, drop_stopwords=True, stem=True) for c, _ in candidates]
        doc_sets = [set(toks) for toks in doc_tokens]
        n_docs = len(candidates)

        weighted_idf: dict[str, float] = {}
        for qt in q_unique:
            df = sum(1 for ds in doc_sets if qt in ds)
            base_idf = math.log((n_docs + 1.5) / (df + 0.5)) + 0.25
            weighted_idf[qt] = base_idf * (2.0 if _is_identifier(qt) else 1.0)
        total_idf = sum(weighted_idf.values()) or 1.0

        max_rrf = max(score for _, score in candidates) or 1.0
        scored: list[tuple[DocumentChunk, float]] = []

        for idx, (chunk, rrf_score) in enumerate(candidates):
            toks = doc_tokens[idx]
            d_set = doc_sets[idx]
            matched_idf = sum(weighted_idf[qt] for qt in q_unique if qt in d_set)
            coverage = matched_idf / total_idf

            d_bigrams = {(toks[i], toks[i + 1]) for i in range(len(toks) - 1)}
            bi_ratio = len(q_bigrams & d_bigrams) / len(q_bigrams) if q_bigrams else 0.0

            d_phrase = " ".join(tokenize(chunk.text, drop_stopwords=False, stem=False))
            phrase_hit = 1.0 if len(q_tokens) >= 2 and q_phrase and q_phrase in d_phrase else 0.0

            sec_bonus = 0.0
            id_sec_bonus = 0.0
            if chunk.section:
                s_set = set(tokenize(chunk.section, drop_stopwords=True, stem=True))
                matched_sec = s_set & q_set
                if matched_sec:
                    sec_bonus = sum(weighted_idf[qt] for qt in matched_sec) / total_idf
                    if any(_is_identifier(qt) for qt in matched_sec):
                        id_sec_bonus = 0.18

            rrf_norm = rrf_score / max_rrf
            # Gate the RRF boost by query coverage so single-word off-topic hits still refuse.
            rrf_term = 0.14 * rrf_norm * min(1.0, coverage * 1.5)
            final = min(
                1.0,
                max(
                    0.0,
                    0.48 * coverage
                    + 0.14 * bi_ratio
                    + 0.10 * phrase_hit
                    + 0.12 * sec_bonus
                    + id_sec_bonus
                    + rrf_term,
                ),
            )
            scored.append((chunk, round(final, 6)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


class FastEmbedReranker:
    """Cross-encoder reranker powered by fastembed TextCrossEncoder."""

    def __init__(self, model_name: str) -> None:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:
            raise RuntimeError("fastembed is not installed. Run: pip install -e '.[ml]'") from exc
        self._model_name = model_name
        self._model = TextCrossEncoder(model_name=model_name)

    @property
    def name(self) -> str:
        return f"fastembed:{self._model_name}"

    def rerank(
        self,
        query: str,
        candidates: list[tuple[DocumentChunk, float]],
        top_k: int,
    ) -> list[tuple[DocumentChunk, float]]:
        if not candidates or top_k <= 0:
            return []
        docs = [chunk.text for chunk, _ in candidates]
        raw = list(self._model.rerank(query, docs))
        scored = [
            (chunk, round(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(val))))), 6))
            for (chunk, _), val in zip(candidates, raw, strict=True)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


class NoOpReranker:
    """Pass-through reranker preserving incoming fused rank order."""

    @property
    def name(self) -> str:
        return "none"

    def rerank(
        self,
        query: str,
        candidates: list[tuple[DocumentChunk, float]],
        top_k: int,
    ) -> list[tuple[DocumentChunk, float]]:
        del query
        return candidates[:top_k]


def build_reranker(settings: Settings) -> Reranker:
    """Instantiate the configured reranker backend."""
    if settings.rerank_provider == "lexical":
        return LexicalCrossEncoderReranker()
    if settings.rerank_provider == "fastembed":
        return FastEmbedReranker(model_name=settings.rerank_model)
    return NoOpReranker()
