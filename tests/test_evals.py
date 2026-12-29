from __future__ import annotations

from pathlib import Path

from denselex.evals.runner import format_markdown_table, run_benchmark

ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_hybrid_rerank_scores_cleanly() -> None:
    metrics, ragas_rows = run_benchmark(
        sample_dir=ROOT / "data" / "sample_docs",
        qa_path=ROOT / "evals" / "golden_qa.json",
    )
    by_name = {m.profile: m for m in metrics}
    best = by_name["hybrid_rerank"]

    assert best.hit_at_1 >= 0.9
    assert best.hit_at_3 == 1.0
    assert best.oos_refusal_rate == 1.0
    assert len(ragas_rows) == 10

    md = format_markdown_table(metrics)
    assert "`hybrid_rerank`" in md
