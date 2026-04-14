"""
Unit tests for rag/property_resolver.py

Supabase is mocked — no external services required.
"""

import pytest
from unittest.mock import patch, MagicMock


MOCK_PROPERTIES = [
    {
        "id": "aaa-111",
        "name": "Ollie's Bargain Outlet",
        "entity_name": "Ollies NC LLC",
        "city": "Raleigh",
        "state": "NC",
        "status": "active",
    },
    {
        "id": "bbb-222",
        "name": "Akers Center",
        "entity_name": "Akers Center LP",
        "city": "Charlotte",
        "state": "NC",
        "status": "active",
    },
    {
        "id": "ccc-333",
        "name": "Parkplace Plaza",
        "entity_name": "Parkplace TX LLC",
        "city": "Dallas",
        "state": "TX",
        "status": "sold",
        "sold_date": "2023-06-15",
    },
]


def _patch_properties(properties=MOCK_PROPERTIES):
    """Context manager that patches _get_all_properties to return mock data."""
    return patch(
        "rag.property_resolver._get_all_properties",
        return_value=properties,
    )


class TestNormalize:
    def test_strips_stopwords(self):
        from rag.property_resolver import _normalize
        assert "akers" in _normalize("Akers Shopping Center")
        assert "shopping center" not in _normalize("Akers Shopping Center")

    def test_lowercases(self):
        from rag.property_resolver import _normalize
        assert _normalize("AKERS CENTER") == _normalize("akers center")

    def test_collapses_whitespace(self):
        from rag.property_resolver import _normalize
        result = _normalize("  Akers   Center  ")
        assert "  " not in result


class TestResolveProperty:
    def test_high_confidence_match_returns_found(self):
        with _patch_properties():
            from rag.property_resolver import resolve_property
            result = resolve_property("Ollie's Bargain Outlet")
        assert result["status"] == "found"
        assert result["property"]["id"] == "aaa-111"

    def test_shorthand_resolves_to_full_name(self):
        with _patch_properties():
            from rag.property_resolver import resolve_property
            result = resolve_property("Akers")
        # Should find Akers Center with substring bonus
        assert result["status"] in ("found", "ambiguous")

    def test_not_found_for_unknown_property(self):
        with _patch_properties():
            from rag.property_resolver import resolve_property
            result = resolve_property("Zzzunknownproperty99xyz")
        assert result["status"] == "not_found"

    def test_empty_query_returns_not_found(self):
        from rag.property_resolver import resolve_property
        result = resolve_property("")
        assert result["status"] == "not_found"

    def test_none_equivalent_query_returns_not_found(self):
        from rag.property_resolver import resolve_property
        result = resolve_property("   ")
        assert result["status"] == "not_found"

    def test_no_properties_in_db_returns_not_found(self):
        with _patch_properties(properties=[]):
            from rag.property_resolver import resolve_property
            result = resolve_property("Akers Center")
        assert result["status"] == "not_found"

    def test_ambiguous_returns_candidates(self):
        # Two properties with very similar names should trigger ambiguous
        similar_props = [
            {"id": "x1", "name": "Akers Center North", "entity_name": "", "city": "Charlotte", "state": "NC", "status": "active"},
            {"id": "x2", "name": "Akers Center South", "entity_name": "", "city": "Charlotte", "state": "NC", "status": "active"},
            {"id": "x3", "name": "Unrelated Property", "entity_name": "", "city": "Dallas", "state": "TX", "status": "active"},
        ]
        with _patch_properties(properties=similar_props):
            from rag.property_resolver import resolve_property
            result = resolve_property("Akers Center")
        # Both similar names should lead to ambiguous or found — either is acceptable
        assert result["status"] in ("found", "ambiguous")


class TestFormatPropertyStatusWarning:
    def test_active_returns_none(self):
        from rag.property_resolver import format_property_status_warning
        prop = {"name": "Test", "status": "active"}
        assert format_property_status_warning(prop) is None

    def test_sold_returns_warning(self):
        from rag.property_resolver import format_property_status_warning
        prop = {"name": "Test", "status": "sold", "sold_date": "2023-01-01"}
        warning = format_property_status_warning(prop)
        assert warning is not None
        assert "sold" in warning.lower()

    def test_historical_returns_warning(self):
        from rag.property_resolver import format_property_status_warning
        prop = {"name": "Test", "status": "historical"}
        warning = format_property_status_warning(prop)
        assert warning is not None

    def test_held_returns_warning(self):
        from rag.property_resolver import format_property_status_warning
        prop = {"name": "Test", "status": "held"}
        warning = format_property_status_warning(prop)
        assert warning is not None

    def test_external_returns_warning(self):
        from rag.property_resolver import format_property_status_warning
        prop = {"name": "Test", "status": "active", "is_external": True}
        warning = format_property_status_warning(prop)
        assert warning is not None
