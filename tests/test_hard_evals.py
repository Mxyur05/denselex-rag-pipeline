from __future__ import annotations

from pathlib import Path

from denselex.evals.compare_backends import (
    build_hard_corpus,
    format_markdown,
    run_hard_benchmark,
)


def test_hard_pdf_benchmark_and_ragas_schema(tmp_path: Path) -> None:
    corpus = build_hard_corpus(tmp_path / "pdfs")
    assert len(list(corpus.glob("*.pdf"))) == 3

    metrics, ragas_rows = run_hard_benchmark(with_fastembed=False, work_dir=corpus)
    by_profile = {m.profile: m for m in metrics}
    assert by_profile["hybrid_rerank"].oos_refusal_rate >= 0.66
    assert len(ragas_rows) == 9
    assert set(ragas_rows[0].keys()) == {
        "user_input",
        "retrieved_contexts",
        "response",
        "reference",
    }
    assert "`hybrid_rerank`" in format_markdown(metrics)
