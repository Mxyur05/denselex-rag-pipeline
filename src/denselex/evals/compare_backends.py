"""Compare offline hash-384 vs FastEmbed on a multi-page paraphrased PDF benchmark."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf

from denselex.config import RetrievalMode, Settings
from denselex.ingest.chunker import slugify_doc_id
from denselex.pipeline import DenseLexPipeline

PDF_SPECS: dict[str, list[str]] = {
    "platform_ops_manual.pdf": [
        (
            "API Gateway and Traffic Limits. "
            "Clients that hit ERR-429-SPIKE have tripped the gateway sliding window. "
            "Each tenant gets 40 requests per second averaged across a rolling 120-second span. "
            "Well-behaved callers must honour the Retry-After header before issuing retries."
        ),
        (
            "Incident Escalation and On-Call Rotation. "
            "For SEV-1 outages, the primary engineer must acknowledge the alert within 7 minutes. "
            "If unacknowledged after 15 minutes, paging automatically jumps to the backup SRE. "
            "A blameless postmortem write-up is due within 48 business hours after recovery."
        ),
        (
            "Maintenance Windows and Endpoint Deprecations. "
            "Planned database patching occurs every Sunday from 02:00 to 04:00 UTC. "
            "Legacy /v0/ endpoints are retired only after 30 calendar days of advance notice. "
            "A deployment freeze starts 24 hours before any major platform cutover."
        ),
    ],
    "cloud_security_handbook.pdf": [
        (
            "Secrets and Key Rotation. "
            "Signing keys used for service-to-service API tokens rotate every 90 days. "
            "Break-glass administrator tokens expire automatically after 4 hours. "
            "All persisted credentials rely on KMS envelope encryption with AES-256-GCM."
        ),
        (
            "Logging, PII Redaction, and Data Retention. "
            "Emails and phone numbers are masked inside log processors prior to sink ingestion. "
            "Raw audit logs stay hot for 30 days and move to cold archive for 365 days. "
            "Customer erasure requests purge primary search indexes within 72 hours."
        ),
        (
            "Network Isolation and Egress Rules. "
            "Production workers allow outbound HTTPS on port 443 only to allowlisted FQDNs. "
            "Staging databases never accept direct traffic from developer laptops. "
            "Engineers must connect through the WireGuard bastion host for debugging."
        ),
    ],
    "billing_and_sla_guide.pdf": [
        (
            "Uptime Commitments and Service Credits. "
            "Enterprise subscriptions carry a 99.95% monthly availability guarantee. "
            "Monthly availability falling below 99.90% triggers a 10% invoice credit. "
            "Scheduled Sunday maintenance windows are excluded from downtime calculations."
        ),
        (
            "Invoice Disputes and Usage Metering. "
            "Consumption is metered per 1,000 processed tokens and rounded up hourly. "
            "Teams have 14 calendar days from the statement date to contest any line item. "
            "Approved wire-transfer refunds settle within 10 business days."
        ),
        (
            "Sandbox Quotas and Trial Limits. "
            "Evaluation workspaces cap at 500 indexed pages and 2 concurrent upload jobs. "
            "Idle trial sandboxes pause automatically after 14 days without API activity. "
            "Paused trial storage is purged permanently after 45 days."
        ),
    ],
}

HARD_QA: list[dict[str, object]] = [
    {
        "id": "h1",
        "question": "How fast do callers have to wait or back off on ERR-429-SPIKE?",
        "expected_file": "platform_ops_manual.pdf",
        "expected_page": 1,
        "expected_terms": ["err-429-spike", "retry-after", "120-second"],
        "reference": (
            "ERR-429-SPIKE means the 40 req/sec rolling 120-second window was exceeded; "
            "clients must honour the Retry-After header before retrying."
        ),
        "should_refuse": False,
    },
    {
        "id": "h2",
        "question": "When does an unacknowledged critical outage wake up the secondary engineer?",
        "expected_file": "platform_ops_manual.pdf",
        "expected_page": 2,
        "expected_terms": ["15 minutes", "backup sre"],
        "reference": "Paging escalates to the backup SRE if unacknowledged after 15 minutes.",
        "should_refuse": False,
    },
    {
        "id": "h3",
        "question": "What advance warning do teams get before old /v0/ routes disappear?",
        "expected_file": "platform_ops_manual.pdf",
        "expected_page": 3,
        "expected_terms": ["30 calendar days"],
        "reference": "Legacy /v0/ endpoints retire only after 30 calendar days of advance notice.",
        "should_refuse": False,
    },
    {
        "id": "h4",
        "question": "How long do emergency admin credentials stay valid?",
        "expected_file": "cloud_security_handbook.pdf",
        "expected_page": 1,
        "expected_terms": ["4 hours"],
        "reference": "Break-glass administrator tokens expire automatically after 4 hours.",
        "should_refuse": False,
    },
    {
        "id": "h5",
        "question": "How are personal emails and phone numbers protected in telemetry?",
        "expected_file": "cloud_security_handbook.pdf",
        "expected_page": 2,
        "expected_terms": ["masked", "sink ingestion"],
        "reference": "Emails and phone numbers are masked inside log processors before ingestion.",
        "should_refuse": False,
    },
    {
        "id": "h6",
        "question": "Can developers reach staging databases straight from their laptops?",
        "expected_file": "cloud_security_handbook.pdf",
        "expected_page": 3,
        "expected_terms": ["never", "wireguard"],
        "reference": "No; engineers must connect through the WireGuard bastion host.",
        "should_refuse": False,
    },
    {
        "id": "h7",
        "question": "What compensation applies when monthly availability drops below 99.90%?",
        "expected_file": "billing_and_sla_guide.pdf",
        "expected_page": 1,
        "expected_terms": ["10%", "credit"],
        "reference": "Availability below 99.90% triggers a 10% invoice credit.",
        "should_refuse": False,
    },
    {
        "id": "h8",
        "question": "How many days do customers have to challenge a billing statement?",
        "expected_file": "billing_and_sla_guide.pdf",
        "expected_page": 2,
        "expected_terms": ["14 calendar days"],
        "reference": "Teams have 14 calendar days from the statement date to contest line items.",
        "should_refuse": False,
    },
    {
        "id": "h9",
        "question": "When does an unused free trial workspace get deleted for good?",
        "expected_file": "billing_and_sla_guide.pdf",
        "expected_page": 3,
        "expected_terms": ["45 days"],
        "reference": "Paused trial storage is purged permanently after 45 days.",
        "should_refuse": False,
    },
    {
        "id": "oos1",
        "question": "What Kubernetes ingress timeout applies to GraphQL subscriptions?",
        "should_refuse": True,
    },
    {
        "id": "oos2",
        "question": "How many paid vacation days roll over into next year?",
        "should_refuse": True,
    },
    {
        "id": "oos3",
        "question": "What is the Friday office cafeteria lunch menu?",
        "should_refuse": True,
    },
]


@dataclass(frozen=True)
class HardMetrics:
    stack: str
    profile: str
    doc_hit_at_1: float
    page_hit_at_1: float
    mrr: float
    term_recall: float
    oos_refusal_rate: float
    avg_latency_ms: float


def build_hard_corpus(target_dir: Path) -> Path:
    """Create 3 deterministic multi-page PDFs (9 pages total) inside target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for filename, pages in PDF_SPECS.items():
        doc = pymupdf.open()
        for body in pages:
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(54, 72, 540, 720), body, fontsize=11)
        doc.save(str(target_dir / filename))
        doc.close()
    return target_dir


def _evaluate_stack(
    corpus_dir: Path,
    stack_name: str,
    settings: Settings,
    profiles: list[tuple[str, RetrievalMode, bool]],
    collect_ragas: bool = False,
) -> tuple[list[HardMetrics], list[dict[str, object]]]:
    pipe = DenseLexPipeline(settings)
    metrics: list[HardMetrics] = []
    ragas_rows: list[dict[str, object]] = []
    try:
        pipe.ingest_directory(corpus_dir)
        for profile, mode, rerank in profiles:
            in_scope = 0
            oos = 0
            doc_h1 = 0
            page_h1 = 0
            mrr_sum = 0.0
            term_sum = 0.0
            oos_ref = 0
            lats: list[float] = []

            for case in HARD_QA:
                resp = pipe.query(
                    question=str(case["question"]),
                    top_k=4,
                    mode=mode,
                    rerank=rerank,
                )
                lats.append(resp.trace.latency_ms)

                if case["should_refuse"]:
                    oos += 1
                    if resp.refused:
                        oos_ref += 1
                    continue

                in_scope += 1
                exp_doc = slugify_doc_id(str(case["expected_file"]))
                exp_page = int(str(case["expected_page"]))
                ranked_docs = [c.doc_id for c in resp.citations]
                if resp.citations and resp.citations[0].doc_id == exp_doc:
                    doc_h1 += 1
                    if resp.citations[0].page == exp_page:
                        page_h1 += 1
                if exp_doc in ranked_docs:
                    mrr_sum += 1.0 / (ranked_docs.index(exp_doc) + 1)

                raw_terms = case["expected_terms"]
                exp_terms = (
                    [str(t).lower() for t in raw_terms] if isinstance(raw_terms, list) else []
                )
                haystack = resp.answer.lower()
                matched = sum(1 for t in exp_terms if t in haystack)
                term_sum += matched / max(1, len(exp_terms))

                if collect_ragas and profile == "hybrid_rerank":
                    ragas_rows.append(
                        {
                            "user_input": case["question"],
                            "retrieved_contexts": [c.snippet for c in resp.citations],
                            "response": resp.answer,
                            "reference": case["reference"],
                        }
                    )

            metrics.append(
                HardMetrics(
                    stack=stack_name,
                    profile=profile,
                    doc_hit_at_1=round(doc_h1 / max(1, in_scope), 4),
                    page_hit_at_1=round(page_h1 / max(1, in_scope), 4),
                    mrr=round(mrr_sum / max(1, in_scope), 4),
                    term_recall=round(term_sum / max(1, in_scope), 4),
                    oos_refusal_rate=round(oos_ref / max(1, oos), 4),
                    avg_latency_ms=round(sum(lats) / max(1, len(lats)), 2),
                )
            )
    finally:
        pipe.close()
    return metrics, ragas_rows


def run_hard_benchmark(
    with_fastembed: bool = False,
    work_dir: Path | None = None,
) -> tuple[list[HardMetrics], list[dict[str, object]]]:
    """Run offline hash-384 (and optionally FastEmbed) on the 9-page PDF suite."""
    profiles: list[tuple[str, RetrievalMode, bool]] = [
        ("dense_raw", "dense", False),
        ("bm25_raw", "bm25", False),
        ("hybrid_rrf", "hybrid", False),
        ("hybrid_rerank", "hybrid", True),
    ]

    def _run_all(target: Path) -> tuple[list[HardMetrics], list[dict[str, object]]]:
        corpus = build_hard_corpus(target)
        out, rows = _evaluate_stack(
            corpus,
            "hash-384 + lexical",
            Settings(qdrant_mode="memory"),
            profiles,
            collect_ragas=not with_fastembed,
        )
        if with_fastembed:
            fe_settings = Settings(
                qdrant_mode="memory",
                embed_provider="fastembed",
                rerank_provider="fastembed",
                rerank_model="Xenova/ms-marco-MiniLM-L-6-v2",
            )
            fe_out, fe_rows = _evaluate_stack(
                corpus,
                "fastembed (bge + minilm)",
                fe_settings,
                [
                    ("dense_raw", "dense", False),
                    ("hybrid_rrf", "hybrid", False),
                    ("hybrid_rerank", "hybrid", True),
                ],
                collect_ragas=True,
            )
            out.extend(fe_out)
            rows = fe_rows
        return out, rows

    if work_dir is not None:
        return _run_all(work_dir)
    with tempfile.TemporaryDirectory() as tmp:
        return _run_all(Path(tmp))


def format_markdown(metrics: list[HardMetrics]) -> str:
    lines = [
        "| Stack | Profile | Doc Hit@1 | Page Hit@1 | MRR | Term Recall | OOS Refusal | Latency |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics:
        lines.append(
            f"| {m.stack} | `{m.profile}` | {m.doc_hit_at_1:.0%} | {m.page_hit_at_1:.0%} | "
            f"{m.mrr:.3f} | {m.term_recall:.0%} | {m.oos_refusal_rate:.0%} | "
            f"{m.avg_latency_ms:.2f} ms |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DenseLex hard multi-page PDF benchmark.")
    parser.add_argument("--with-fastembed", action="store_true")
    parser.add_argument("--out", default="evals/hard_report.json")
    parser.add_argument("--ragas-out", default="evals/hard_ragas_dataset.json")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    metrics, ragas_rows = run_hard_benchmark(with_fastembed=args.with_fastembed)
    print(format_markdown(metrics))

    if not args.no_write:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"results": [asdict(m) for m in metrics]}
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        ragas_path = Path(args.ragas_out)
        ragas_path.write_text(json.dumps(ragas_rows, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved hard report -> {out_path}")
        print(f"Saved Ragas SingleTurnSample rows -> {ragas_path}")


if __name__ == "__main__":
    main()
