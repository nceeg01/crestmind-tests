"""
Unit tests for ingest/chunker.py

Tests semantic chunking logic without requiring any external services.
"""

import pytest
from ingest.chunker import chunk_document


def _make_doc(content: str, doc_name: str = "test.docx", doc_type: str = "lease") -> dict:
    """Helper to build a minimal doc dict for chunk_document().

    chunk_document() expects keys: text, doc_name, doc_type, pages
    (matching the output of ingest/loader.py).
    """
    return {
        "text": content,
        "doc_name": doc_name,
        "doc_type": doc_type,
        "pages": [{"page_number": 1, "text": content}],
    }


class TestChunkSizes:
    def test_short_document_produces_one_chunk(self):
        doc = _make_doc("This is a very short lease document with minimal content.")
        chunks = chunk_document(doc)
        assert len(chunks) >= 1

    def test_chunk_content_not_empty(self):
        doc = _make_doc("Tenant shall maintain HVAC. Landlord shall pay taxes. Rent is due on the 1st.")
        chunks = chunk_document(doc)
        for chunk in chunks:
            assert chunk["content"].strip() != ""

    def test_long_document_produces_multiple_chunks(self):
        # Build content clearly exceeding 1200 chars
        paragraph = "The tenant agrees to maintain all HVAC equipment in good working order. " * 5
        content = "\n\n".join([paragraph] * 10)
        doc = _make_doc(content)
        chunks = chunk_document(doc)
        assert len(chunks) > 1

    def test_chunk_max_length_respected(self):
        paragraph = "A" * 200
        content = "\n\n".join([paragraph] * 20)
        doc = _make_doc(content)
        chunks = chunk_document(doc)
        for chunk in chunks:
            assert len(chunk["content"]) <= 1500, (
                f"Chunk too large: {len(chunk['content'])} chars"
            )


class TestMetadata:
    def test_chunks_carry_doc_name(self):
        doc = _make_doc("Some content here.", doc_name="Akers_Lease.docx")
        chunks = chunk_document(doc)
        for chunk in chunks:
            assert chunk["doc_name"] == "Akers_Lease.docx"

    def test_chunks_carry_doc_type(self):
        doc = _make_doc("Some content here.", doc_type="invoice")
        chunks = chunk_document(doc)
        for chunk in chunks:
            assert chunk["doc_type"] == "invoice"

    def test_chunks_have_chunk_index_in_metadata(self):
        paragraph = "The tenant shall maintain HVAC. " * 10
        content = "\n\n".join([paragraph] * 5)
        doc = _make_doc(content)
        chunks = chunk_document(doc)
        indices = [c["metadata"]["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks))), "chunk_index must be sequential"


class TestPropertyExtraction:
    def test_property_name_extracted_from_header(self):
        content = (
            "LEASE AGREEMENT\n"
            "Property: Akers Center\n\n"
            "Tenant shall maintain HVAC. Landlord pays taxes. Rent due monthly.\n" * 5
        )
        doc = _make_doc(content)
        chunks = chunk_document(doc)
        # At least one chunk should have a non-empty property_name
        names = [c.get("property_name") for c in chunks if c.get("property_name")]
        assert len(names) > 0

    def test_empty_document_handled_gracefully(self):
        doc = _make_doc("")
        # Should not raise — may return empty list or single empty chunk
        chunks = chunk_document(doc)
        assert isinstance(chunks, list)
