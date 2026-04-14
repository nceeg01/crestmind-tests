"""
Integration tests for api.py using FastAPI TestClient.

All RAG pipeline calls are mocked — no external services required.
"""

import os
import pytest
from unittest.mock import patch, MagicMock


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def client(monkeypatch):
    """Return a TestClient with required env vars set and startup validation bypassed."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("SUPABASE_URL", "https://test.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "test-supabase-key")
    monkeypatch.delenv("API_KEY", raising=False)

    # Import after env vars are set so module-level reads pick up the values
    from fastapi.testclient import TestClient
    import importlib, api as api_module
    importlib.reload(api_module)
    return TestClient(api_module.app, raise_server_exceptions=False)


@pytest.fixture
def client_with_api_key(monkeypatch):
    """Return a TestClient where API_KEY auth is enforced."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("SUPABASE_URL", "https://test.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "test-supabase-key")
    monkeypatch.setenv("API_KEY", "secret-key-123")

    from fastapi.testclient import TestClient
    import importlib, api as api_module
    importlib.reload(api_module)
    return TestClient(api_module.app, raise_server_exceptions=False)


MOCK_AGENT_RESULT = {
    "answer": "HVAC is maintained by the tenant per Section 6.2.",
    "found_in_documents": True,
    "overall_confidence": "high",
    "sources": [{"doc_name": "Ollies_Lease.docx", "page_number": 4, "section": "MAINTENANCE"}],
    "steps": ["Analyzing query", "Property identified", "Generating answer"],
}


# ── Health check ──────────────────────────────────────────────────────────────

class TestHealthCheck:
    def test_root_returns_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "CrestMind" in resp.json()["status"]


# ── /ask endpoint ─────────────────────────────────────────────────────────────

class TestAskEndpoint:
    def test_empty_query_returns_400(self, client):
        resp = client.post("/ask", json={"query": ""})
        assert resp.status_code == 400

    def test_whitespace_query_returns_400(self, client):
        resp = client.post("/ask", json={"query": "   "})
        assert resp.status_code == 400

    @patch("api.run_agent", return_value=MOCK_AGENT_RESULT)
    def test_valid_query_returns_200(self, mock_agent, client):
        resp = client.post("/ask", json={"query": "What are the HVAC responsibilities?"})
        assert resp.status_code == 200
        body = resp.json()
        assert "answer" in body
        assert "overall_confidence" in body
        assert "sources" in body

    @patch("api.run_agent", return_value=MOCK_AGENT_RESULT)
    def test_response_shape_matches_model(self, mock_agent, client):
        resp = client.post("/ask", json={"query": "What is the rent?"})
        body = resp.json()
        assert isinstance(body["answer"], str)
        assert isinstance(body["found_in_documents"], bool)
        assert isinstance(body["sources"], list)
        assert isinstance(body["steps"], list)

    @patch("api.run_agent", side_effect=Exception("LLM unavailable"))
    def test_agent_error_returns_500(self, mock_agent, client):
        resp = client.post("/ask", json={"query": "What is the rent?"})
        assert resp.status_code == 500


# ── /ask API key auth ──────────────────────────────────────────────────────────

class TestApiKeyAuth:
    @patch("api.run_agent", return_value=MOCK_AGENT_RESULT)
    def test_missing_api_key_returns_401(self, mock_agent, client_with_api_key):
        resp = client_with_api_key.post("/ask", json={"query": "What is the rent?"})
        assert resp.status_code == 401

    @patch("api.run_agent", return_value=MOCK_AGENT_RESULT)
    def test_wrong_api_key_returns_401(self, mock_agent, client_with_api_key):
        resp = client_with_api_key.post(
            "/ask",
            json={"query": "What is the rent?"},
            headers={"X-Api-Key": "wrong-key"},
        )
        assert resp.status_code == 401

    @patch("api.run_agent", return_value=MOCK_AGENT_RESULT)
    def test_correct_api_key_returns_200(self, mock_agent, client_with_api_key):
        resp = client_with_api_key.post(
            "/ask",
            json={"query": "What is the rent?"},
            headers={"X-Api-Key": "secret-key-123"},
        )
        assert resp.status_code == 200


# ── /documents endpoint ────────────────────────────────────────────────────────

class TestDocumentsEndpoint:
    @patch("api.get_supabase")
    def test_list_documents_returns_200(self, mock_supabase, client):
        mock_sb = MagicMock()
        mock_sb.table.return_value.select.return_value.order.return_value.execute.return_value.data = [
            {"doc_name": "Ollies_Lease.docx", "doc_type": "lease", "created_at": "2026-04-01T00:00:00"},
        ]
        mock_supabase.return_value = mock_sb

        resp = client.get("/documents")
        assert resp.status_code == 200
        body = resp.json()
        assert "documents" in body
        assert isinstance(body["documents"], list)

    @patch("api.get_supabase")
    def test_list_documents_aggregates_chunks(self, mock_supabase, client):
        mock_sb = MagicMock()
        mock_sb.table.return_value.select.return_value.order.return_value.execute.return_value.data = [
            {"doc_name": "Ollies_Lease.docx", "doc_type": "lease", "created_at": "2026-04-01T00:00:00"},
            {"doc_name": "Ollies_Lease.docx", "doc_type": "lease", "created_at": "2026-04-01T00:00:00"},
            {"doc_name": "Akers_Invoice.pdf", "doc_type": "invoice", "created_at": "2026-04-02T00:00:00"},
        ]
        mock_supabase.return_value = mock_sb

        resp = client.get("/documents")
        docs = resp.json()["documents"]
        by_name = {d["doc_name"]: d for d in docs}
        assert by_name["Ollies_Lease.docx"]["chunks"] == 2
        assert by_name["Akers_Invoice.pdf"]["chunks"] == 1


# ── /ingest endpoint ───────────────────────────────────────────────────────────

class TestIngestEndpoint:
    def test_invalid_file_type_returns_400(self, client):
        resp = client.post(
            "/ingest",
            files={"file": ("malware.exe", b"fake content", "application/octet-stream")},
            data={"property_name": "", "doc_type": "Auto-detect"},
        )
        assert resp.status_code == 400
