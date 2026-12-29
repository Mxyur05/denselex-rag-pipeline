"""Environment-driven configuration for DenseLex RAG Pipeline."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

QdrantMode = Literal["memory", "disk", "server"]
EmbedProvider = Literal["hash", "fastembed", "ollama"]
RerankProvider = Literal["lexical", "fastembed", "none"]
LLMProvider = Literal["extractive", "ollama", "openai", "anthropic"]
RetrievalMode = Literal["hybrid", "dense", "bm25"]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables (prefix: DENSELEX_)."""

    model_config = SettingsConfigDict(
        env_prefix="DENSELEX_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    qdrant_mode: QdrantMode = "memory"
    qdrant_path: str = ".qdrant_data"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    collection: str = "denselex_docs"

    embed_provider: EmbedProvider = "hash"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384

    rerank_provider: RerankProvider = "lexical"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    llm_provider: LLMProvider = "extractive"
    llm_model: str = "qwen3:4b"
    ollama_url: str = "http://localhost:11434"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-20250514"

    top_k_dense: int = 12
    top_k_bm25: int = 12
    top_k_final: int = 4
    rrf_k: int = 60
    min_confidence: float = 0.22
    chunk_size: int = 650
    chunk_overlap: int = 100
    auto_seed: bool = False
    sample_docs_dir: str = "data/sample_docs"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
