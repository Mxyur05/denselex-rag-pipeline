from __future__ import annotations

import pymupdf
from fastapi.testclient import TestClient

from denselex.api import create_app
from denselex.config import Settings


def test_api_end_to_end_lifecycle() -> None:
    app = create_app(Settings(qdrant_mode="memory"))
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == 0 or h.json()["status"] == "ok"
        assert h.json()["total_chunks"] == 0

        ing = client.post(
            "/v1/ingest",
            json={
                "source": "runbook.md",
                "text": "Error ERR-503-UPSTREAM triggers a 30-second cooldown before fallback.",
            },
        )
        assert ing.status_code == 201
        doc_id = ing.json()["doc_id"]

        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "Tier-1 APIs guarantee 99.95% monthly uptime SLA.")
        pdf_bytes = pdf.tobytes()
        pdf.close()

        up = client.post(
            "/v1/ingest/file",
            files={"file": ("sla.pdf", pdf_bytes, "application/pdf")},
        )
        assert up.status_code == 201

        bad = client.post(
            "/v1/ingest/file",
            files={"file": ("malware.exe", b"abc", "application/octet-stream")},
        )
        assert bad.status_code == 400

        docs = client.get("/v1/documents")
        assert docs.status_code == 200
        assert docs.json()["total_documents"] == 2

        q = client.post(
            "/v1/query",
            json={"question": "What cooldown happens on ERR-503-UPSTREAM?", "mode": "hybrid"},
        )
        assert q.status_code == 200
        body = q.json()
        assert body["refused"] is False
        assert "30-second" in body["answer"]
        assert body["citations"][0]["doc_id"] == doc_id

        ref = client.post(
            "/v1/query",
            json={"question": "What is the Friday cafeteria biryani menu?"},
        )
        assert ref.status_code == 200
        assert ref.json()["refused"] is True

        d_ok = client.delete(f"/v1/documents/{doc_id}")
        assert d_ok.status_code == 200
        assert d_ok.json()["deleted"] is True

        d_missing = client.delete(f"/v1/documents/{doc_id}")
        assert d_missing.status_code == 404
