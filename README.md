# DenseLex RAG Pipeline

[![CI](https://github.com/Mxyur05/denselex-rag-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Mxyur05/denselex-rag-pipeline/actions/workflows/ci.yml)

Hybrid search Retrieval-Augmented Generation (RAG) service combining **Qdrant dense vector search**, **BM25 lexical search**, **Reciprocal Rank Fusion (RRF)**, **pluggable reranking**, and **deterministic `[N]` citation verification with refusal guardrails**.

https://github.com/user-attachments/assets/45f7bb84-01e7-412a-b851-22f30396eda4

Runs **100% offline out of the box** (zero API keys, zero model downloads) using deterministic feature-hashing embeddings, lexical cross-reranking, and Qdrant in-memory mode — and swaps via environment variables to **FastEmbed / Ollama** embeddings, **FastEmbed Cross-Encoder** reranking, **Ollama / OpenAI / Anthropic** generation, and **Qdrant disk/server** persistence.

## Architecture

```mermaid
flowchart LR
    A[TXT / MD / PDF] --> B[Loader & Chunker]
    B --> C[Embedder: Hash / FastEmbed / Ollama]
    B --> D[BM25Okapi Index]
    C --> E[(Qdrant Vector Store)]
    Q[User Query] --> C
    Q --> D
    E -->|Top-K Dense| F[Reciprocal Rank Fusion k=60]
    D -->|Top-K Lexical| F
    F --> G[Reranker: Lexical / FastEmbed]
    G --> H{Score >= min_confidence?}
    H -->|No| R[Refusal Response]
    H -->|Yes| I[Synthesizer + Citation Verifier]
    I --> J[Cited Answer + Retrieval Trace]
```

## Key Features

* **Dual-channel hybrid retrieval** — Qdrant `query_points()` dense cosine search paired with `BM25Okapi` (with single-doc / negative-IDF fallback) so exact codes like `ERR-429-BUDGET` and natural phrasing both rank cleanly.
* **Heading & identifier-aware reranking** — Boosts structured error codes/thresholds and canonical Markdown section heading matches while gating RRF boosts by query coverage so stray single-word matches still trigger refusals.
* **Strict Pydantic v2 contracts** — Full per-channel trace (`dense_score`, `bm25_score`, `rrf_score`, `rerank_score`, latency, active providers) plus verified inline `[N]` citations.
* **Out-of-scope refusal guardrail** — Queries scoring below `DENSELEX_MIN_CONFIDENCE` (default `0.22`) refuse cleanly rather than guessing.
* **Pluggable backends** — Swap vector store (`memory`/`disk`/`server`), embedder (`hash`/`fastembed`/`ollama`), reranker (`lexical`/`fastembed`/`none`), and generator (`extractive`/`ollama`/`openai`/`anthropic`) via `.env`.
* **Built-in evaluation harness** — `evals/golden_qa.json` (10 in-scope + 2 refusal probes) comparing `dense_raw`, `bm25_raw`, `hybrid_rrf`, and `hybrid_rerank`, plus `--export-ragas` JSON output.

## Benchmark Results (Offline Default Stack)

Measured on `data/sample_docs/` against `evals/golden_qa.json` (`hash-384` + `lexical-cross` + Qdrant `:memory:`):

<!-- BENCHMARK_START -->
| Profile | Hit@1 | Hit@3 | MRR | Term Recall | OOS Refusal | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_raw` | 100% | 100% | 1.000 | 100% | 0% | 0.82 ms |
| `bm25_raw` | 100% | 100% | 1.000 | 100% | 50% | 0.25 ms |
| `hybrid_rrf` | 100% | 100% | 1.000 | 100% | 0% | 0.77 ms |
| `hybrid_rerank` | 100% | 100% | 1.000 | 100% | 100% | 1.44 ms |
<!-- BENCHMARK_END -->

### Harder Multi-Page PDF & Paraphrase Benchmark

Evaluated on 3 generated 3-page PDFs (9 pages) with paraphrased questions, exact codes, page-level Hit@1, and tricky tech-keyword refusals (`evals/hard_ragas_dataset.json` exports Ragas `SingleTurnSample` rows with `reference` ground truths):

<!-- HARD_BENCH_START -->
| Stack | Profile | Doc Hit@1 | Page Hit@1 | MRR | Term Recall | OOS Refusal | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hash-384 + lexical | `dense_raw` | 89% | 67% | 0.944 | 52% | 0% | 1.49 ms |
| hash-384 + lexical | `bm25_raw` | 100% | 100% | 1.000 | 74% | 33% | 0.33 ms |
| hash-384 + lexical | `hybrid_rrf` | 89% | 78% | 0.944 | 63% | 0% | 1.48 ms |
| hash-384 + lexical | `hybrid_rerank` | 44% | 44% | 0.444 | 35% | 100% | 1.78 ms |
| fastembed (bge + minilm) | `dense_raw` | 100% | 89% | 1.000 | 63% | 0% | 10.57 ms |
| fastembed (bge + minilm) | `hybrid_rrf` | 100% | 100% | 1.000 | 74% | 0% | 10.17 ms |
| fastembed (bge + minilm) | `hybrid_rerank` | 67% | 67% | 0.667 | 52% | 100% | 121.88 ms |
<!-- HARD_BENCH_END -->

> Note: `dense_raw` and `hybrid_rrf` normalize their top fused rank to `1.0` without reranking, so they do not trip the confidence refusal threshold on single-word distractors. Enabling the coverage-gated reranker (`hybrid_rerank`) unlocks clean out-of-scope refusals. Use `hybrid_rrf` for best recall and speed (`100%` Page Hit@1, `10.17 ms`), or pair `hybrid_rerank` with tuned `DENSELEX_MIN_CONFIDENCE` when strict out-of-scope refusals take priority.

## Quickstart (Local)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Start API with 5 sample docs pre-loaded
$env:DENSELEX_AUTO_SEED="true"
.\.venv\Scripts\python.exe -m uvicorn denselex.api:app --reload
```

Open interactive Swagger UI at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### Optional Backends

```powershell
# Local ONNX embeddings + cross-encoder reranking
.\.venv\Scripts\python.exe -m pip install -e ".[ml]"

# Optional Ragas evaluation stack
.\.venv\Scripts\python.exe -m pip install -e ".[eval]"
```

## Quickstart (Docker Compose)

Starts **Qdrant** with a persistent volume alongside the **DenseLex API** (auto-seeded on first startup):

```bash
docker compose up --build
```

## API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status, active backends, document/chunk counts |
| `POST` | `/v1/ingest` | Ingest raw text or Markdown with optional `doc_id` and `section` |
| `POST` | `/v1/ingest/file` | Upload `.txt`, `.md`, `.markdown`, or `.pdf` file |
| `GET` | `/v1/documents` | List indexed documents, chunk counts, and page numbers |
| `DELETE` | `/v1/documents/{doc_id}` | Remove a document from both Qdrant and BM25 |
| `POST` | `/v1/query` | Hybrid / dense / BM25 query returning cited answer, refusal flag, and trace |

Example query:

```bash
curl -X POST http://127.0.0.1:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What triggers canary rollback and at what threshold?","mode":"hybrid","rerank":true}'
```

## Environment Variables (`DENSELEX_*`)

| Variable | Default | Options / Notes |
| --- | --- | --- |
| `DENSELEX_QDRANT_MODE` | `memory` | `memory`, `disk`, `server` |
| `DENSELEX_QDRANT_URL` | `http://localhost:6333` | Used when mode is `server` |
| `DENSELEX_EMBED_PROVIDER` | `hash` | `hash`, `fastembed`, `ollama` |
| `DENSELEX_RERANK_PROVIDER` | `lexical` | `lexical`, `fastembed`, `none` |
| `DENSELEX_LLM_PROVIDER` | `extractive` | `extractive`, `ollama`, `openai`, `anthropic` |
| `DENSELEX_MIN_CONFIDENCE` | `0.22` | Refusal threshold (0.0 to 1.0) |
| `DENSELEX_AUTO_SEED` | `false` | Pre-index `data/sample_docs` on empty startup |

## Development Checks

```powershell
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m denselex.evals.runner --export-ragas
```

## Roadmap

* ~~Benchmark `fastembed` (`BAAI/bge-small-en-v1.5` + `Xenova/ms-marco-MiniLM-L-6-v2`) vs offline baseline on a multi-page PDF corpus.~~ *(Completed in `v0.2.0` — see table above.)*
* Add OCR fallback via PyMuPDF / EasyOCR for scanned PDFs.
* Wire streaming SSE responses for Ollama/OpenAI/Anthropic generation.
* Add per-tenant collection isolation and API-key middleware.

## License

MIT — see [LICENSE](LICENSE).
