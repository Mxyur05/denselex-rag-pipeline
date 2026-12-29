from __future__ import annotations

from denselex.config import Settings
from denselex.generation.synthesizer import synthesize_answer, verify_citations
from denselex.retrieval.hybrid import FusedCandidate
from denselex.schemas import DocumentChunk


def test_verify_citations_strips_out_of_range_tags() -> None:
    raw = "Keys rotate every 90 days [1] and logs stay 365 days [9]."
    cleaned = verify_citations(raw, max_citation_id=2)
    assert "[1]" in cleaned
    assert "[9]" not in cleaned


def test_synthesize_refuses_when_below_threshold() -> None:
    chunk = DocumentChunk(
        chunk_id="c1",
        doc_id="d1",
        source="doc.md",
        page=1,
        section=None,
        text="Production keys rotate every 90 days.",
        token_count=6,
    )
    cand = FusedCandidate(chunk=chunk, final_score=0.08)
    answer, refused, reason, conf, citations = synthesize_answer(
        Settings(min_confidence=0.22),
        "What is the cafeteria menu?",
        [cand],
    )
    assert refused is True
    assert reason is not None
    assert "not have enough grounded context" in answer
    assert conf == 0.08
    assert citations == []


def test_synthesize_returns_cited_answer_above_threshold() -> None:
    chunk = DocumentChunk(
        chunk_id="c1",
        doc_id="d1",
        source="security.md",
        page=1,
        section="Rotation",
        text="Production API keys rotate every 90 days through vault automation.",
        token_count=10,
    )
    cand = FusedCandidate(chunk=chunk, final_score=0.72)
    answer, refused, reason, conf, citations = synthesize_answer(
        Settings(min_confidence=0.22),
        "How often do API keys rotate?",
        [cand],
    )
    assert refused is False
    assert reason is None
    assert "[1]" in answer
    assert conf == 0.72
    assert len(citations) == 1
