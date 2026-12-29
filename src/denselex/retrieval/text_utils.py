"""Shared deterministic tokenization and stemming helpers."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "this",
        "to",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def light_stem(token: str) -> str:
    """Apply conservative suffix stripping while preserving error/version codes."""
    if any(ch.isdigit() for ch in token) or "-" in token or len(token) <= 4:
        return token
    for suffix in ("ation", "ment", "ness", "ing", "ers", "ies", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)]
            if suffix == "ies":
                return stem + "y"
            return stem
    return token


def tokenize(text: str, drop_stopwords: bool = True, stem: bool = False) -> list[str]:
    """Tokenize lowercase words and preserve identifiers like ERR-429-BUDGET or 99.95."""
    raw = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw:
        if drop_stopwords and tok in STOPWORDS:
            continue
        out.append(light_stem(tok) if stem else tok)
    return out
