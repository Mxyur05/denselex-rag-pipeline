from __future__ import annotations

from pathlib import Path

from denselex.config import Settings
from denselex.pipeline import DenseLexPipeline
from denselex.retrieval.bm25_index import BM25Index
from denselex.retrieval.hybrid import reciprocal_rank_fusion
from denselex.schemas import DocumentChunk

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


def _make_chunk(cid: str, doc_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        doc_id=doc_id,
        source=f"{doc_id}.md",
        page=1,
        section=None,
        text=text,
        token_count=len(text.split()),
    )


def test_rrf_boosts_items_in_both_channels() -> None:
    a = _make_chunk("a", "d1", "alpha beta")
    b = _make_chunk("b", "d1", "beta gamma")
    c = _make_chunk("c", "d1", "delta")
    fused = reciprocal_rank_fusion(
        dense_hits=[(a, 0.9), (b, 0.8)],
        bm25_hits=[(b, 2.5), (c, 1.2)],
        rrf_k=60,
    )
    assert fused[0].chunk.chunk_id == "b"
    assert fused[0].dense_score == 0.8
    assert fused[0].bm25_score == 2.5


def test_bm25_single_doc_fallback_still_matches() -> None:
    idx = BM25Index()
    idx.rebuild([_make_chunk("only", "d1", "Rollback runs above 1.5% error rate.")])
    hits = idx.search("error rate", top_k=3)
    assert len(hits) == 1
    assert hits[0][0].chunk_id == "only"


def test_hybrid_search_finds_exact_error_code_and_filters_doc() -> None:
    pipe = DenseLexPipeline(Settings(qdrant_mode="memory"))
    try:
        pipe.ingest_directory(SAMPLE_DIR)
        res = pipe.query("What does ERR-429-BUDGET mean?", mode="hybrid")
        assert not res.refused
        assert res.citations[0].doc_id == "incident-runbook-md"
        assert "60 minutes" in res.answer

        filtered = pipe.query(
            "What does ERR-429-BUDGET mean?",
            mode="hybrid",
            doc_filter="release-and-sla-policy-md",
        )
        assert all(c.doc_id == "release-and-sla-policy-md" for c in filtered.citations)
    finally:
        pipe.close()


def test_delete_document_clears_both_indexes() -> None:
    pipe = DenseLexPipeline(Settings(qdrant_mode="memory"))
    try:
        pipe.ingest_text(source="tmp.md", text="Quantum pineapple deployment runs on Mars.")
        assert pipe.list_documents().total_documents == 1
        deleted = pipe.delete_document("tmp-md")
        assert deleted.deleted is True
        assert pipe.list_documents().total_documents == 0
        res = pipe.query("Quantum pineapple deployment")
        assert res.refused is True
    finally:
        pipe.close()
