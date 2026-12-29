from __future__ import annotations

import pymupdf
import pytest

from denselex.ingest.chunker import chunk_pages, slugify_doc_id
from denselex.ingest.loader import LoadedPage, load_bytes


def test_slugify_doc_id() -> None:
    assert slugify_doc_id("Incident Runbook.md") == "incident-runbook-md"
    assert slugify_doc_id("!!!") == "document"


def test_chunk_pages_deterministic_and_overlapping() -> None:
    text = " ".join(
        [f"Sentence number {i} documents system reliability policy." for i in range(25)]
    )
    pages = [LoadedPage(page=1, text=text, section="Reliability")]
    c1 = chunk_pages(pages, source="policy.md", chunk_size=260, chunk_overlap=60)
    c2 = chunk_pages(pages, source="policy.md", chunk_size=260, chunk_overlap=60)

    assert len(c1) >= 3
    assert [c.chunk_id for c in c1] == [c.chunk_id for c in c2]
    assert all(c.section == "Reliability" for c in c1)
    assert all(c.text.startswith("Reliability:") for c in c1)


def test_chunk_validation_rejects_bad_overlap() -> None:
    pages = [LoadedPage(page=1, text="Hello world.")]
    with pytest.raises(ValueError):
        chunk_pages(pages, source="a.txt", chunk_size=100, chunk_overlap=100)


def test_markdown_loader_splits_headings() -> None:
    raw = b"# Title\n\n## Alpha\nAlpha body text.\n\n## Beta\nBeta body text.\n"
    pages = load_bytes("notes.md", raw)
    assert len(pages) == 2
    assert pages[0].section == "Alpha"
    assert pages[1].section == "Beta"


def test_pdf_loader_extracts_pages() -> None:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page one mentions ERR-429-BUDGET limit.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Page two mentions 99.95% SLA target.")
    pdf_bytes = doc.tobytes()
    doc.close()

    pages = load_bytes("sample.pdf", pdf_bytes)
    assert len(pages) == 2
    assert pages[0].page == 1
    assert "ERR-429-BUDGET" in pages[0].text
    assert pages[1].page == 2
    assert "99.95%" in pages[1].text


def test_loader_rejects_unsupported_extension() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_bytes("archive.zip", b"123")
