# DenseLex Architecture Notes

## Why Hybrid Retrieval Beats Single-Channel Search
Pure dense vector search captures paraphrased meaning but can miss exact identifiers such as ERR-429-BUDGET or SLA thresholds. Pure BM25 excels at exact identifiers and acronyms but misses semantic phrasing. Combining both via Reciprocal Rank Fusion (RRF) with k=60 balances top ranks without brittle raw-score scaling.

## Reranking and Citation Verification
After RRF merges candidate chunks, a reranker re-scores query-to-chunk relevance before generation. Inline citation tags like [1] and [2] are checked deterministically against retrieved chunk IDs so nonexistent citation references are stripped before returning a response.

## Refusal Guardrail
When the highest candidate score falls below the configured min_confidence threshold (default 0.22), the pipeline refuses to answer instead of guessing from weak context.
