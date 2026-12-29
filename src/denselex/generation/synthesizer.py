"""Grounded answer synthesizer with citation verification and refusal guardrails."""

from __future__ import annotations

import re

import httpx

from denselex.config import Settings
from denselex.retrieval.hybrid import FusedCandidate
from denselex.retrieval.text_utils import tokenize
from denselex.schemas import Citation

_CITE_TAG_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")

REFUSAL_MESSAGE = (
    "I do not have enough grounded context in the indexed documents to answer this reliably."
)


def make_snippet(text: str, limit: int = 240) -> str:
    """Create a compact single-line preview snippet for citation payloads."""
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 3].rstrip() + "..."


def build_citations(candidates: list[FusedCandidate]) -> list[Citation]:
    """Convert ranked retrieval candidates into numbered Citation models."""
    return [
        Citation(
            citation_id=idx,
            chunk_id=cand.chunk.chunk_id,
            doc_id=cand.chunk.doc_id,
            source=cand.chunk.source,
            page=cand.chunk.page,
            section=cand.chunk.section,
            snippet=make_snippet(cand.chunk.text),
            score=round(cand.final_score, 4),
            dense_score=cand.dense_score,
            bm25_score=cand.bm25_score,
            rrf_score=cand.rrf_score,
            rerank_score=cand.rerank_score,
        )
        for idx, cand in enumerate(candidates, start=1)
    ]


def verify_citations(answer: str, max_citation_id: int) -> str:
    """Strip out-of-range [N] markers so answers never cite nonexistent sources."""

    def _replace(match: re.Match[str]) -> str:
        num = int(match.group(1))
        if 1 <= num <= max_citation_id:
            return f"[{num}]"
        return ""

    cleaned = _CITE_TAG_RE.sub(_replace, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned.strip()


def _extractive_answer(question: str, candidates: list[FusedCandidate]) -> str:
    """Compose a deterministic, inline-cited extractive answer anchored on top chunks."""
    q_set = set(tokenize(question, drop_stopwords=True, stem=True))
    top_score = float(candidates[0].final_score)
    selected: list[tuple[int, str]] = []
    seen: set[str] = set()
    covered: set[str] = set()

    # Anchor on the highest-ranked chunk first, preserving natural reading order.
    top_sents = [s.strip() for s in _SENTENCE_RE.split(candidates[0].chunk.text) if s.strip()]
    top_scored: list[tuple[int, int, str, set[str]]] = []
    for pos, sent in enumerate(top_sents):
        if len(sent) < 20:
            continue
        s_set = set(tokenize(sent, drop_stopwords=True, stem=True))
        top_scored.append((len(q_set & s_set), pos, sent.rstrip(), s_set))

    top_picks = sorted(top_scored, key=lambda item: (-item[0], item[1]))[:3]
    top_picks.sort(key=lambda item: item[1])
    for _, _, sent, s_set in top_picks:
        norm = sent.lower()
        if norm not in seen:
            seen.add(norm)
            selected.append((1, sent))
            covered.update(q_set & s_set)

    # Pull from secondary chunks only if slots remain and they add missing query terms.
    if len(selected) < 3:
        missing = q_set - covered
        extra: list[tuple[float, int, str]] = []
        for idx, cand in enumerate(candidates[1:], start=2):
            if cand.final_score < top_score * 0.65:
                continue
            for sent in (s.strip() for s in _SENTENCE_RE.split(cand.chunk.text) if s.strip()):
                norm = sent.lower()
                if norm in seen or len(sent) < 20:
                    continue
                s_set = set(tokenize(sent, drop_stopwords=True, stem=True))
                new_hits = len(missing & s_set)
                if new_hits > 0:
                    seen.add(norm)
                    extra.append((new_hits * 2.0 + cand.final_score, idx, sent.rstrip()))
        extra.sort(key=lambda item: item[0], reverse=True)
        for _, idx, sent in extra[: 3 - len(selected)]:
            selected.append((idx, sent))

    if not selected:
        top_text = make_snippet(candidates[0].chunk.text, limit=300)
        return f"{top_text} [1]"
    return " ".join(f"{sent} [{idx}]" for idx, sent in selected)

def _format_context(candidates: list[FusedCandidate]) -> str:
    blocks = []
    for idx, cand in enumerate(candidates, start=1):
        sec = f" | section={cand.chunk.section}" if cand.chunk.section else ""
        blocks.append(
            f"[{idx}] source={cand.chunk.source} page={cand.chunk.page}{sec}\n{cand.chunk.text}"
        )
    return "\n\n".join(blocks)


def _call_ollama(settings: Settings, question: str, context: str) -> str:
    system = (
        "Answer strictly from the provided numbered context blocks. Cite facts inline using "
        "[1], [2], etc. If the context does not contain the answer, say you do not have enough "
        "grounded context."
    )
    resp = httpx.post(
        f"{settings.ollama_url.rstrip('/')}/api/chat",
        json={
            "model": settings.llm_model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    return str(resp.json()["message"]["content"])


def _call_openai(settings: Settings, question: str, context: str) -> str:
    if not settings.openai_api_key:
        raise RuntimeError("DENSELEX_OPENAI_API_KEY is not set.")
    system = (
        "Answer strictly from the provided numbered context. Cite facts inline like [1]. "
        "Refuse clearly if unsupported."
    )
    resp = httpx.post(
        "[https://api.openai.com/v1/chat/completions](https://api.openai.com/v1/chat/completions)",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={
            "model": settings.openai_model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    return str(resp.json()["choices"][0]["message"]["content"])


def _call_anthropic(settings: Settings, question: str, context: str) -> str:
    if not settings.anthropic_api_key:
        raise RuntimeError("DENSELEX_ANTHROPIC_API_KEY is not set.")
    system = (
        "Answer strictly from the provided numbered context. Cite facts inline like [1]. "
        "Refuse clearly if unsupported."
    )
    resp = httpx.post(
        "[https://api.anthropic.com/v1/messages](https://api.anthropic.com/v1/messages)",
        headers={
            "x-api-key": settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
        },
        json={
            "model": settings.anthropic_model,
            "max_tokens": 512,
            "system": system,
            "messages": [
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    return str(resp.json()["content"][0]["text"])


def synthesize_answer(
    settings: Settings,
    question: str,
    candidates: list[FusedCandidate],
    min_confidence: float | None = None,
) -> tuple[str, bool, str | None, float, list[Citation]]:
    """Generate a citation-verified answer or refuse cleanly when evidence is weak."""
    threshold = settings.min_confidence if min_confidence is None else min_confidence
    if not candidates:
        return (REFUSAL_MESSAGE, True, "no_matching_chunks", 0.0, [])

    top_score = float(candidates[0].final_score)
    if top_score < threshold:
        return (
            REFUSAL_MESSAGE,
            True,
            f"confidence_below_threshold ({top_score:.3f} < {threshold:.3f})",
            round(max(0.0, min(1.0, top_score)), 4),
            [],
        )

    citations = build_citations(candidates)
    context = _format_context(candidates)

    if settings.llm_provider == "ollama":
        raw_answer = _call_ollama(settings, question, context)
    elif settings.llm_provider == "openai":
        raw_answer = _call_openai(settings, question, context)
    elif settings.llm_provider == "anthropic":
        raw_answer = _call_anthropic(settings, question, context)
    else:
        raw_answer = _extractive_answer(question, candidates)

    verified = verify_citations(raw_answer, max_citation_id=len(citations))
    if not verified:
        return (REFUSAL_MESSAGE, True, "empty_generation", 0.0, [])

    confidence = round(max(0.0, min(1.0, top_score)), 4)
    return (verified, False, None, confidence, citations)
