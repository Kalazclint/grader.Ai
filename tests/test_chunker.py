"""Tests for the chunker module."""

import pytest
from ingestion.pdf_parser import ParsedDocument, ParsedPage
from ingestion.chunker import chunk_document, _count_tokens


def make_doc(pages: list[dict]) -> ParsedDocument:
    parsed_pages = [
        ParsedPage(
            page_num=i + 1,
            text=p.get("text", ""),
            tables=p.get("tables", []),
            section_title=p.get("section_title", ""),
            chapter=p.get("chapter", 1),
        )
        for i, p in enumerate(pages)
    ]
    return ParsedDocument(source="test.pdf", pages=parsed_pages)


def test_basic_chunking():
    doc = make_doc([
        {"text": "Short text.", "chapter": 1, "section_title": "Intro"},
        {"text": "Another short passage.", "chapter": 1, "section_title": "Intro"},
    ])
    chunks = chunk_document(doc, chunk_size=800, chunk_overlap=100)
    assert len(chunks) >= 1
    for c in chunks:
        assert c.chunk_id
        assert c.text.strip()


def test_chunk_size_limit():
    long_text = " ".join(["word"] * 2000)  # well over default 800 tokens
    doc = make_doc([{"text": long_text, "chapter": 2, "section_title": "Long Section"}])
    chunks = chunk_document(doc, chunk_size=800, chunk_overlap=100)
    for c in chunks:
        if c.chunk_type != "table":
            assert c.token_count <= 900, f"Chunk too large: {c.token_count} tokens"


def test_table_is_atomic():
    table = "| A | B |\n|---|---|\n| 1 | 2 |"
    doc = make_doc([{"text": "Some text", "tables": [table], "chapter": 3}])
    chunks = chunk_document(doc, chunk_size=50, chunk_overlap=10)
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) == 1
    assert table in table_chunks[0].text


def test_deduplication():
    text = "Identical text for dedup test."
    doc = make_doc([
        {"text": text, "chapter": 1, "section_title": "A"},
        {"text": text, "chapter": 1, "section_title": "A"},  # same section
    ])
    chunks = chunk_document(doc)
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk IDs found"


def test_chapter_metadata():
    doc = make_doc([
        {"text": "Chapter 5 content here.", "chapter": 5, "section_title": "Regression"},
    ])
    chunks = chunk_document(doc)
    for c in chunks:
        if c.chunk_type == "body":
            assert c.chapter == 5


def test_case_study_type():
    text = "CASE STUDY 3.1\nA study about cholesterol levels..."
    doc = make_doc([{"text": text, "chapter": 3}])
    chunks = chunk_document(doc)
    body_chunks = [c for c in chunks if c.chunk_type != "table"]
    assert any(c.chunk_type == "case_study" for c in body_chunks)
