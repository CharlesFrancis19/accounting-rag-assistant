"""Tests for the FastAPI service using the test client."""

import pytest
from fastapi.testclient import TestClient

import app.api as api_module
from app.embeddings import TfidfEmbedder
from app.rag import AccountingAssistant
from app.store import InMemoryCosineStore


@pytest.fixture(scope="module")
def client():
    # Pin deterministic offline backends for the API under test.
    api_module._assistant = AccountingAssistant(
        embedder=TfidfEmbedder(),
        store=InMemoryCosineStore(),
    )
    with TestClient(api_module.app) as test_client:
        yield test_client
    api_module._assistant = None


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_response_shape(client):
    response = client.post(
        "/ask", json={"question": "What is the GST rate in New Zealand?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"answer", "sources"}
    assert isinstance(body["answer"], str) and body["answer"]
    assert body["sources"], "expected at least one source"
    for source in body["sources"]:
        assert set(source) == {"document", "chunk", "score", "text"}
        assert source["document"].endswith(".md")


def test_ask_rejects_empty_question(client):
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422
