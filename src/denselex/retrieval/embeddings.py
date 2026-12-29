"""Pluggable dense embedding providers (deterministic hash, FastEmbed, Ollama)."""

from __future__ import annotations

import hashlib
from typing import Protocol

import httpx
import numpy as np

from denselex.config import Settings
from denselex.retrieval.text_utils import tokenize


class Embedder(Protocol):
    """Protocol implemented by all dense embedding backends."""

    @property
    def name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    bucket = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return bucket, sign


class HashEmbedder:
    """Zero-download deterministic feature-hashing embedder for local dev and CI."""

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def name(self) -> str:
        return f"hash-{self._dim}"

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode(self, text: str) -> list[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        words = tokenize(text, drop_stopwords=True, stem=True)
        for tok in words:
            b, s = _hash_feature(f"w:{tok}", self._dim)
            vec[b] += s * 2.0
            if "-" in tok or "." in tok:
                for sub in tok.replace(".", "-").split("-"):
                    if sub:
                        sb, ss = _hash_feature(f"sub:{sub}", self._dim)
                        vec[sb] += ss * 1.1
        for i in range(len(words) - 1):
            b, s = _hash_feature(f"bi:{words[i]}_{words[i + 1]}", self._dim)
            vec[b] += s * 1.3
        compact = "".join(words)
        for i in range(max(0, len(compact) - 3)):
            b, s = _hash_feature(f"c4:{compact[i : i + 4]}", self._dim)
            vec[b] += s * 0.45

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class FastEmbedEmbedder:
    """Local ONNX dense embedder powered by fastembed."""

    def __init__(self, model_name: str) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "fastembed is not installed. Run: pip install -e '.[ml]'"
            ) from exc
        self._model_name = model_name
        self._model = TextEmbedding(model_name=model_name)
        probe = next(iter(self._model.embed(["dimension probe"])))
        self._dim = int(len(probe))

    @property
    def name(self) -> str:
        return f"fastembed:{self._model_name}"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [list(map(float, vec)) for vec in self._model.embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        return next(iter(self.embed_texts([query])))


class OllamaEmbedder:
    """Dense embedder calling a local Ollama server (/api/embed)."""

    def __init__(self, model_name: str, base_url: str, timeout: float = 30.0) -> None:
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        probe = self.embed_texts(["dimension probe"])[0]
        self._dim = len(probe)

    @property
    def name(self) -> str:
        return f"ollama:{self._model_name}"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = httpx.post(
            f"{self._base_url}/api/embed",
            json={"model": self._model_name, "input": texts},
            timeout=self._timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        return [list(map(float, vec)) for vec in payload["embeddings"]]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


def build_embedder(settings: Settings) -> Embedder:
    """Instantiate the configured embedding backend."""
    if settings.embed_provider == "hash":
        return HashEmbedder(dim=settings.embed_dim)
    if settings.embed_provider == "fastembed":
        return FastEmbedEmbedder(model_name=settings.embed_model)
    return OllamaEmbedder(model_name=settings.embed_model, base_url=settings.ollama_url)
