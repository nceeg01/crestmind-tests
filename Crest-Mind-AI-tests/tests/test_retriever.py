"""
Unit tests for rag/retriever.py

All Supabase and OpenAI calls are mocked — no external services required.
"""

import pytest
from unittest.mock import MagicMock, patch


class TestConfidenceLevel:
    def test_high_confidence(self):
        from rag.retriever import _confidence_level
        assert _confidence_level(0.030) == "high"
        assert _confidence_level(0.025) == "high"

    def test_medium_confidence(self):
        from rag.retriever import _confidence_level
        assert _confidence_level(0.020) == "medium"
        assert _confidence_level(0.015) == "medium"

    def test_low_confidence(self):
        from rag.retriever import _confidence_level
        assert _confidence_level(0.014) == "low"
        assert _confidence_level(0.001) == "low"
        assert _confidence_level(0.0) == "low"


class TestEmbedQueryCache:
    def test_same_query_cached(self):
        """Calling _embed_query twice with the same string should only hit OpenAI once."""
        from rag.retriever import _embed_query_cached
        _embed_query_cached.cache_clear()

        fake_embedding = tuple([0.1] * 1536)
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=list(fake_embedding))]

        with patch("rag.retriever._get_openai") as mock_get_client:
            mock_client = MagicMock()
            mock_client.embeddings.create.return_value = mock_response
            mock_get_client.return_value = mock_client

            _embed_query_cached.cache_clear()
            result1 = _embed_query_cached("what are the HVAC responsibilities?")
            result2 = _embed_query_cached("what are the HVAC responsibilities?")

        assert result1 == result2
        assert mock_client.embeddings.create.call_count == 1


class TestRetrieve:
    def _make_rpc_row(self, similarity: float, property_name: str = "Ollie's") -> dict:
        return {
            "id": "abc-123",
            "content": "HVAC shall be maintained by tenant.",
            "doc_name": "Ollies_Lease.docx",
            "doc_type": "lease",
            "section": "MAINTENANCE",
            "page_number": 4,
            "property_name": property_name,
            "metadata": {},
            "similarity": similarity,
        }

    @patch("rag.retriever.get_supabase")
    @patch("rag.retriever._embed_query")
    def test_returns_chunks_above_threshold(self, mock_embed, mock_supabase):
        mock_embed.return_value = [0.1] * 1536

        mock_rpc = MagicMock()
        mock_rpc.execute.return_value.data = [self._make_rpc_row(0.030)]
        mock_supabase.return_value.rpc.return_value = mock_rpc

        from rag.retriever import retrieve
        result = retrieve("HVAC responsibilities", top_k=5)

        assert result["out_of_scope"] is False
        assert len(result["chunks"]) == 1
        assert result["chunks"][0]["confidence"] == "high"

    @patch("rag.retriever.get_supabase")
    @patch("rag.retriever._embed_query")
    def test_out_of_scope_when_all_below_threshold(self, mock_embed, mock_supabase):
        mock_embed.return_value = [0.1] * 1536

        mock_rpc = MagicMock()
        mock_rpc.execute.return_value.data = [self._make_rpc_row(0.005)]
        mock_supabase.return_value.rpc.return_value = mock_rpc

        from rag.retriever import retrieve
        result = retrieve("something unrelated", top_k=5)

        assert result["out_of_scope"] is True
        assert result["chunks"] == []

    @patch("rag.retriever.get_supabase")
    @patch("rag.retriever._embed_query")
    def test_property_name_filter_passed_to_rpc(self, mock_embed, mock_supabase):
        mock_embed.return_value = [0.1] * 1536

        mock_rpc = MagicMock()
        mock_rpc.execute.return_value.data = [self._make_rpc_row(0.030)]
        mock_supabase.return_value.rpc.return_value = mock_rpc

        from rag.retriever import retrieve
        retrieve("HVAC", top_k=5, property_name="Ollie's Bargain Outlet")

        call_args = mock_supabase.return_value.rpc.call_args
        rpc_params = call_args[0][1]
        assert rpc_params["filter_property_name"] == "Ollie's Bargain Outlet"

    @patch("rag.retriever.get_supabase")
    @patch("rag.retriever._embed_query")
    def test_rpc_error_returns_out_of_scope(self, mock_embed, mock_supabase):
        mock_embed.return_value = [0.1] * 1536
        mock_supabase.return_value.rpc.side_effect = Exception("Connection refused")

        from rag.retriever import retrieve
        result = retrieve("anything", top_k=5)

        assert result["out_of_scope"] is True
        assert "Database search failed" in result["message"]

    @patch("rag.retriever.get_supabase")
    @patch("rag.retriever._embed_query")
    def test_no_filter_property_name_when_none(self, mock_embed, mock_supabase):
        """When property_name is None, filter_property_name must be None (not missing)."""
        mock_embed.return_value = [0.1] * 1536

        mock_rpc = MagicMock()
        mock_rpc.execute.return_value.data = []
        mock_supabase.return_value.rpc.return_value = mock_rpc

        from rag.retriever import retrieve
        retrieve("general question", top_k=5, property_name=None)

        call_args = mock_supabase.return_value.rpc.call_args
        rpc_params = call_args[0][1]
        assert "filter_property_name" in rpc_params
        assert rpc_params["filter_property_name"] is None
