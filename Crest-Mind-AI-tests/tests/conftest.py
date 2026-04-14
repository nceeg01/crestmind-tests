"""
Shared pytest fixtures for CrestMind AI tests.
"""

import pytest


@pytest.fixture
def sample_chunks():
    """A minimal list of chunks as produced by ingest/chunker.py."""
    return [
        {
            "content": "HVAC systems shall be maintained by the Tenant at all times. "
                       "Tenant is responsible for all repairs and replacements. "
                       "Landlord shall not be responsible for HVAC maintenance.",
            "doc_name": "Ollies_Lease_2010.docx",
            "doc_type": "lease",
            "section": "MAINTENANCE AND REPAIRS",
            "page_number": 4,
            "property_name": "Ollie's Bargain Outlet",
            "metadata": {"chunk_index": 0},
        },
        {
            "content": "Monthly Base Rent shall be $12,500.00 per month for the first "
                       "year of the Lease Term. Rent escalates 3% annually.",
            "doc_name": "Ollies_Lease_2010.docx",
            "doc_type": "lease",
            "section": "RENT",
            "page_number": 2,
            "property_name": "Ollie's Bargain Outlet",
            "metadata": {"chunk_index": 1},
        },
        {
            "content": "Insurance coverage must be maintained at $2,000,000 general liability. "
                       "Tenant shall provide certificate of insurance naming Landlord as additional insured.",
            "doc_name": "Ollies_Lease_2010.docx",
            "doc_type": "lease",
            "section": "INSURANCE",
            "page_number": 6,
            "property_name": "Ollie's Bargain Outlet",
            "metadata": {"chunk_index": 2},
        },
    ]


@pytest.fixture
def sample_properties():
    """A minimal list of property rows as returned from the database."""
    return [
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
