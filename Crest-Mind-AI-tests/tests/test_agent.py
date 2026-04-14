"""
Unit tests for rag/agent.py

Tests the agent's routing logic and node behavior without calling
any external services (LLM or Supabase).
"""

import pytest
from unittest.mock import patch, MagicMock


class TestInferCategory:
    def test_lease_keywords_map_to_tenants(self):
        from rag.agent import _infer_category
        assert _infer_category("What is the rent amount?") == "Tenants"
        assert _infer_category("When does the lease expire?") == "Tenants"
        assert _infer_category("What are the CAM charges?") == "Tenants"

    def test_insurance_keywords(self):
        from rag.agent import _infer_category
        assert _infer_category("What is the insurance coverage?") == "Insurance"
        # "coi" matches Insurance; avoid "tenant" which would tie-break to Tenants
        assert _infer_category("Is there a valid COI on file?") == "Insurance"

    def test_roofing_keywords(self):
        from rag.agent import _infer_category
        assert _infer_category("Is there a roof leak?") == "Roofing"

    def test_tax_keywords(self):
        from rag.agent import _infer_category
        assert _infer_category("What are the property taxes?") == "Taxes"

    def test_unmatched_returns_none(self):
        from rag.agent import _infer_category
        result = _infer_category("random unrelated query zxqw")
        assert result is None


class TestAnalyzeQuery:
    def _make_state(self, query: str, filter_doc_type=None) -> dict:
        return {
            "query": query,
            "filter_doc_type": filter_doc_type,
            "filter_doc_name": None,
            "top_k": 5,
            "property_id": None,
            "property_name": None,
            "property_status": None,
            "property_warning": None,
            "is_cross_property": False,
            "doc_category": None,
            "chunks": [],
            "retrieval_attempts": 0,
            "needs_clarification": False,
            "clarification_msg": None,
            "candidates": [],
            "answer": None,
            "sources": [],
            "overall_confidence": "low",
            "found_in_documents": False,
            "steps": [],
        }

    def test_detects_cross_property_signal(self):
        from rag.agent import analyze_query
        state = self._make_state("compare rent across all properties")
        result = analyze_query(state)
        assert result["is_cross_property"] is True

    def test_single_property_query_not_cross(self):
        from rag.agent import analyze_query
        state = self._make_state("What is the HVAC policy for Akers Center?")
        result = analyze_query(state)
        assert result["is_cross_property"] is False

    def test_infers_category_from_keywords(self):
        from rag.agent import analyze_query
        state = self._make_state("Is there a roof leak at Akers?")
        result = analyze_query(state)
        assert result["doc_category"] == "Roofing"

    def test_explicit_filter_doc_type_overrides_inference(self):
        from rag.agent import analyze_query
        state = self._make_state("some query", filter_doc_type="invoice")
        result = analyze_query(state)
        assert result["doc_category"] == "invoice"


class TestRetrievalRouter:
    """Tests for the retrieval routing function in agent.py."""

    def test_routes_to_generate_on_high_confidence(self):
        from rag.agent import evaluate_retrieval as check_retrieval
        state = {
            "chunks": [{"confidence": "high", "similarity": 0.03}],
            "retrieval_attempts": 1,
        }
        assert check_retrieval(state) == "generate"

    def test_routes_to_generate_on_medium_confidence(self):
        from rag.agent import evaluate_retrieval as check_retrieval
        state = {
            "chunks": [{"confidence": "medium", "similarity": 0.02}],
            "retrieval_attempts": 1,
        }
        assert check_retrieval(state) == "generate"

    def test_routes_to_retry_on_empty_first_attempt(self):
        from rag.agent import evaluate_retrieval as check_retrieval
        state = {
            "chunks": [],
            "retrieval_attempts": 1,
        }
        assert check_retrieval(state) == "retry"

    def test_routes_to_not_found_after_max_retries(self):
        from rag.agent import evaluate_retrieval as check_retrieval
        state = {
            "chunks": [],
            "retrieval_attempts": 2,
        }
        assert check_retrieval(state) == "not_found"

    def test_routes_to_generate_on_low_confidence_after_retry(self):
        from rag.agent import evaluate_retrieval as check_retrieval
        state = {
            "chunks": [{"confidence": "low", "similarity": 0.005}],
            "retrieval_attempts": 2,
        }
        assert check_retrieval(state) == "generate"
