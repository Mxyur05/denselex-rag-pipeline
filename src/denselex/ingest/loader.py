"""Document loaders for TXT, Markdown, and PDF files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class LoadedPage:
    """Extracted text segment corresponding to a page or section."""

    page: int
    text: str
    section: str | None = None


def split_markdown_sections(text: str) -> list[tuple[str | None, str]]:
    """Split Markdown text into (heading, body) sections while keeping plain text intact."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        cleaned = text.strip()
        return [(None, cleaned)] if cleaned else []

    sections: list[tuple[str | None, str]] = []
    lead = text[: matches[0].start()].strip()
    if lead:
        sections.append((None, lead))

    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((heading, body))
    return sections


def load_pdf_bytes(data: bytes) -> list[LoadedPage]:
    """Extract per-page text from a PDF byte stream using PyMuPDF."""
    pages: list[LoadedPage] = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page_num, page in enumerate(doc, start=1):
            content = page.get_text("text").strip()
            if content:
                pages.append(LoadedPage(page=page_num, text=content, section=None))
    return pages


def load_text_bytes(data: bytes, suffix: str) -> list[LoadedPage]:
    """Decode UTF-8 text or Markdown bytes into logical sections."""
    raw = data.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
    if not raw:
        return []
    if suffix in {".md", ".markdown"}:
        return [
            LoadedPage(page=1, text=body, section=heading)
            for heading, body in split_markdown_sections(raw)
        ]
    return [LoadedPage(page=1, text=raw, section=None)]


def load_bytes(filename: str, data: bytes) -> list[LoadedPage]:
    """Load supported document bytes based on filename extension."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{suffix or 'none'}'. Allowed: {allowed}")
    if suffix == ".pdf":
        return load_pdf_bytes(data)
    return load_text_bytes(data, suffix)


def load_file(path: Path | str) -> list[LoadedPage]:
    """Read and parse a local TXT, Markdown, or PDF file."""
    file_path = Path(path)
    return load_bytes(file_path.name, file_path.read_bytes())
