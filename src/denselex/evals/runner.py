"""Offline retrieval benchmark runner comparing dense, BM25, hybrid RRF, and reranking."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from denselex.config import RetrievalMode, Settings
from denselex.pipeline import DenseLexPipeline

EvalProfile = Literal["dense_raw", "bm25_raw", "hybrid_rrf", "hybrid_rerank"]

PROFILES: tuple[tuple[EvalProfile, RetrievalMode, bool], ...] = (
    ("dense_raw", "dense", False),
    ("bm25_raw", "bm25", False),
    ("hybrid_rrf", "hybrid", False),
    ("hybrid_rerank", "hybrid", True),
)


@dataclass(frozen=True)
class ProfileMetrics:
    """Aggregate benchmark metrics for one retrieval configuration."""

    profile: EvalProfile
    mode: RetrievalMode
    rerank: bool
    hit_at_1: float
    hit_at_3: float
    mrr: float
    term_recall: float
    oos_refusal_rate: float
    avg_latency_ms: float
    in_scope_count: int
    oos_count: int


def run_benchmark(
    sample_dir: Path | str = "data/sample_docs",
    qa_path: Path | str = "evals/golden_qa.json",
    settings: Settings | None = None,
) -> tuple[list[ProfileMetrics], list[dict[str, object]]]:
    """Run all evaluation profiles over golden_qa.json and return metrics + Ragas rows."""
    cases = json.loads(Path(qa_path).read_text(encoding="utf-8"))
    cfg = settings or Settings(qdrant_mode="memory")
    pipe = DenseLexPipeline(cfg)
    results: list[ProfileMetrics] = []
    ragas_rows: list[dict[str, object]] = []

    try:
        pipe.ingest_directory(sample_dir)
        for profile, mode, rerank in PROFILES:
            in_scope = 0
            oos = 0
            hit1 = 0
            hit3 = 0
            mrr_sum = 0.0
            term_sum = 0.0
            oos_refused = 0
            latencies: list[float] = []

            for case in cases:
                resp = pipe.query(
                    question=str(case["question"]),
                    top_k=4,
                    mode=mode,
                    rerank=rerank,
                )
                latencies.append(resp.trace.latency_ms)

                if case["should_refuse"]:
                    oos += 1
                    if resp.refused:
                        oos_refused += 1
                    continue

                in_scope += 1
                expected_doc = str(case["expected_doc_id"])
                ranked_docs = [c.doc_id for c in resp.citations]
                if ranked_docs and ranked_docs[0] == expected_doc:
                    hit1 += 1
                if expected_doc in ranked_docs[:3]:
                    hit3 += 1
                if expected_doc in ranked_docs:
                    mrr_sum += 1.0 / (ranked_docs.index(expected_doc) + 1)

                expected_terms = [str(t).lower() for t in case.get("expected_terms", [])]
                if expected_terms:
                    haystack = resp.answer.lower()
                    matched = sum(1 for term in expected_terms if term in haystack)
                    term_sum += matched / len(expected_terms)

                if profile == "hybrid_rerank":
                    ragas_rows.append(
                        {
                            "id": case["id"],
                            "user_input": case["question"],
                            "retrieved_contexts": [c.snippet for c in resp.citations],
                            "response": resp.answer,
                            "expected_doc_id": expected_doc,
                            "expected_terms": expected_terms,
                        }
                    )

            avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
            results.append(
                ProfileMetrics(
                    profile=profile,
                    mode=mode,
                    rerank=rerank,
                    hit_at_1=round(hit1 / max(1, in_scope), 4),
                    hit_at_3=round(hit3 / max(1, in_scope), 4),
                    mrr=round(mrr_sum / max(1, in_scope), 4),
                    term_recall=round(term_sum / max(1, in_scope), 4),
                    oos_refusal_rate=round(oos_refused / max(1, oos), 4),
                    avg_latency_ms=round(avg_lat, 2),
                    in_scope_count=in_scope,
                    oos_count=oos,
                )
            )
    finally:
        pipe.close()

    return results, ragas_rows


def format_markdown_table(metrics: list[ProfileMetrics]) -> str:
    """Format benchmark results as a compact Markdown comparison table."""
    lines = [
        "| Profile | Hit@1 | Hit@3 | MRR | Term Recall | OOS Refusal | Avg Latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics:
        lines.append(
            f"| `{m.profile}` | {m.hit_at_1:.0%} | {m.hit_at_3:.0%} | {m.mrr:.3f} | "
            f"{m.term_recall:.0%} | {m.oos_refusal_rate:.0%} | {m.avg_latency_ms:.2f} ms |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DenseLex retrieval evaluation suite.")
    parser.add_argument("--sample-dir", default="data/sample_docs")
    parser.add_argument("--qa", default="evals/golden_qa.json")
    parser.add_argument("--out", default="evals/latest_report.json")
    parser.add_argument("--export-ragas", action="store_true")
    parser.add_argument("--ragas-out", default="evals/ragas_dataset.json")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    metrics, ragas_rows = run_benchmark(sample_dir=args.sample_dir, qa_path=args.qa)
    table = format_markdown_table(metrics)
    print(table)

    if not args.no_write:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embed_provider": "hash-384",
            "rerank_provider": "lexical-cross",
            "profiles": [asdict(m) for m in metrics],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved report -> {out_path}")

        if args.export_ragas:
            ragas_path = Path(args.ragas_out)
            ragas_path.write_text(json.dumps(ragas_rows, indent=2) + "\n", encoding="utf-8")
            print(f"Saved Ragas dataset -> {ragas_path}")


if __name__ == "__main__":
    main()
