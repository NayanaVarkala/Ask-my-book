"""Tests for the Advanced RAG pipeline: citations, reranking, evaluation.

Run with:  python -m pytest test_rag.py -q
(or plain: python test_rag.py)
"""

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

import main
from evaluate import CASES, SAMPLE


def make_client():
    tmp = tempfile.mkdtemp()
    main.DB_PATH = Path(tmp) / "test.db"
    main.init_db()
    return TestClient(main.app, raise_server_exceptions=False)


def test_ask_returns_citations():
    c = make_client()
    token = c.post(
        "/api/register", json={"username": "tester1", "password": "testpass123"}
    ).json()["token"]
    h = {"Authorization": f"Bearer {token}"}
    doc = c.post(
        "/api/upload", headers=h,
        files={"file": ("sample.txt", SAMPLE.encode(), "text/plain")},
    ).json()
    r = c.post(
        "/api/ask", headers=h,
        json={"document_id": doc["document_id"],
              "question": "How do plants make glucose?"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["citations"], "expected source citations"
    assert body["citations"][0]["citation"] == 1
    assert "rerank_score" in body["citations"][0]
    assert "[1]" in body["answer"] or "[" in body["answer"]


def test_evaluation_metrics():
    c = make_client()
    token = c.post(
        "/api/register", json={"username": "tester2", "password": "testpass123"}
    ).json()["token"]
    h = {"Authorization": f"Bearer {token}"}
    doc = c.post(
        "/api/upload", headers=h,
        files={"file": ("sample.txt", SAMPLE.encode(), "text/plain")},
    ).json()
    r = c.post(
        "/api/evaluate", headers=h,
        json={"document_id": doc["document_id"], "cases": CASES, "top_k": 3},
    )
    assert r.status_code == 200, r.text
    metrics = r.json()
    assert metrics["cases"] == len(CASES)
    assert metrics["recall_at_k"] >= 0.8, metrics
    assert metrics["mrr"] > 0


if __name__ == "__main__":
    test_ask_returns_citations()
    test_evaluation_metrics()
    print("All RAG tests passed.")
