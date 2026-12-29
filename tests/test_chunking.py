"""Tests for document chunking."""

from app.chunking import chunk_document, chunk_text
from app.knowledge import load_chunks

SAMPLE = """# Sample Document

First paragraph talks about apples and how they grow on trees in an
orchard during the spring season each year.

Second paragraph is about oranges and citrus fruit in general, which
are quite different from apples in taste, colour and growing climate.

Third paragraph discusses accounting ledgers and double entry, which is
not related to fruit at all but tests that content is preserved.
"""


def test_chunking_produces_multiple_chunks():
    chunks = chunk_text(SAMPLE, max_chars=200, overlap_chars=40)
    assert len(chunks) >= 2


def test_chunking_respects_soft_size_cap():
    # Units are never split mid-sentence, so allow a small tolerance for
    # the heading/overlap stitching, but chunks must stay bounded.
    chunks = chunk_text(SAMPLE, max_chars=300, overlap_chars=50)
    assert all(len(c) <= 300 + 200 for c in chunks)


def test_chunking_overlap_shares_text():
    chunks = chunk_text(SAMPLE, max_chars=200, overlap_chars=60)
    if len(chunks) >= 2:
        tail = chunks[0][-40:]
        # The next chunk should begin with part of the previous tail.
        assert any(word in chunks[1] for word in tail.split()[:3])


def test_chunk_document_metadata():
    chunks = chunk_document("sample.md", SAMPLE, max_chars=200)
    assert chunks
    assert all(c.document == "sample.md" for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].citation.startswith("sample.md")


def test_knowledge_base_loads_all_documents():
    chunks = load_chunks()
    documents = {c.document for c in chunks}
    assert len(documents) >= 10
    assert len(chunks) > len(documents)
