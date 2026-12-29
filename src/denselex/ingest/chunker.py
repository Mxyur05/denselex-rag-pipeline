"""Section- and page-aware overlapping text chunker."""

from __future__ import annotations

import re

from denselex.ingest.loader import LoadedPage
from denselex.schemas import DocumentChunk

_WS_RE = re.compile(r"[ \t]+")
_BLANK_RE = re.compile(r"\n{3,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def normalize_text(text: str) -> str:
    """Collapse noisy horizontal whitespace while keeping paragraph breaks."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _WS_RE.sub(" ", cleaned)
    cleaned = _BLANK_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def slugify_doc_id(source: str) -> str:
    """Create a stable, URL-safe document identifier from a source name."""
    slug = re.sub(r"[^a-z0-9]+", "-", source.lower()).strip("-")
    return slug or "document"


def _pack_units(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Pack sentences/paragraphs up to chunk_size characters with character overlap."""
    units = [u.strip() for u in _SENTENCE_SPLIT_RE.split(text) if u.strip()]
    if not units:
        return []

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for unit in units:
        if len(unit) > chunk_size:
            if cur:
                chunks.append(" ".join(cur).strip())
                cur = []
                cur_len = 0
            step = max(1, chunk_size - chunk_overlap)
            for start in range(0, len(unit), step):
                part = unit[start : start + chunk_size].strip()
                if part:
                    chunks.append(part)
                if start + chunk_size >= len(unit):
                    break
            continue

        added = len(unit) + (1 if cur else 0)
        if cur and cur_len + added > chunk_size:
            finished = " ".join(cur).strip()
            chunks.append(finished)

            overlap_units: list[str] = []
            overlap_len = 0
            for prev in reversed(cur):
                if overlap_len + len(prev) > chunk_overlap and overlap_units:
                    break
                overlap_units.insert(0, prev)
                overlap_len += len(prev) + 1
            cur = overlap_units
            cur_len = sum(len(u) for u in cur) + max(0, len(cur) - 1)

        cur.append(unit)
        cur_len += len(unit) + (1 if len(cur) > 1 else 0)

    if cur:
        chunks.append(" ".join(cur).strip())
    return chunks


def chunk_pages(
    pages: list[LoadedPage],
    source: str,
    doc_id: str | None = None,
    chunk_size: int = 650,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Split LoadedPage items into deterministic DocumentChunk objects."""
    if chunk_size < 50:
        raise ValueError("chunk_size must be at least 50 characters")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    resolved_doc_id = doc_id.strip() if doc_id and doc_id.strip() else slugify_doc_id(source)
    out: list[DocumentChunk] = []
    per_page_counter: dict[int, int] = {}

    for page in pages:
        cleaned = normalize_text(page.text)
        if not cleaned:
            continue
        pieces = _pack_units(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for piece in pieces:
            idx = per_page_counter.get(page.page, 0)
            per_page_counter[page.page] = idx + 1
            enriched = f"{page.section}: {piece}" if page.section else piece
            chunk_id = f"{resolved_doc_id}:p{page.page}:c{idx}"
            out.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=resolved_doc_id,
                    source=source,
                    page=page.page,
                    section=page.section,
                    text=enriched,
                    token_count=len(enriched.split()),
                )
            )
    return out
