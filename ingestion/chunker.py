"""
Intelligent chunker for The Statistical Sleuth.

Strategy (in order of priority):
1. Split on detected section/chapter boundaries
2. Keep Case Studies and tables as atomic chunks
3. If a section exceeds CHUNK_SIZE tokens, apply sliding window within it
4. Never break mid-sentence
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from typing import Optional

import tiktoken

from ingestion.pdf_parser import ParsedDocument, ParsedPage

# Token counter for text-embedding-3-small (cl100k_base)
_ENCODER = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))


# ── Chunk data model ──────────────────────────────────────────────────────────

@dataclass
class TextChunk:
    chunk_id: str
    text: str
    token_count: int
    source: str
    page_start: int
    page_end: int
    chapter: int
    section_title: str
    chunk_type: str          # "body" | "case_study" | "exercise" | "table" | "solution"
    metadata: dict = field(default_factory=dict)

    def to_chroma_dict(self) -> dict:
        """Flatten to ChromaDB-compatible metadata dict (no nested objects)."""
        return {
            "source": self.source,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "chapter": self.chapter,
            "section_title": self.section_title,
            "chunk_type": self.chunk_type,
            "token_count": self.token_count,
        }


# ── Type detection ────────────────────────────────────────────────────────────

_CASE_STUDY_RE = re.compile(r"CASE\s+STUDY\s+\d+\.\d+", re.IGNORECASE)
_SOLUTION_RE = re.compile(r"SOLUTION\s+TO\s+CASE\s+STUDY", re.IGNORECASE)
_EXERCISE_RE = re.compile(r"^(?:EXERCISE|PROBLEM)\s+\d+", re.IGNORECASE | re.MULTILINE)


def _detect_chunk_type(text: str) -> str:
    if _CASE_STUDY_RE.search(text):
        return "case_study"
    if _SOLUTION_RE.search(text):
        return "solution"
    if _EXERCISE_RE.search(text):
        return "exercise"
    return "body"


# ── Sentence-boundary splitter ────────────────────────────────────────────────

_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    parts = _SENTENCE_END_RE.split(text)
    # If no sentence boundaries detected (e.g. plain word list), fall back to
    # splitting on whitespace in fixed-size token groups
    if len(parts) == 1 and _count_tokens(text) > 50:
        words = text.split()
        group_size = 80  # ~80 words ≈ 100 tokens
        parts = [
            " ".join(words[i : i + group_size])
            for i in range(0, len(words), group_size)
        ]
    return parts


# ── Sliding-window chunker ────────────────────────────────────────────────────

def _sliding_window(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split text into overlapping token windows, respecting sentence boundaries."""
    sentences = _split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sent in sentences:
        sent_tokens = _count_tokens(sent)
        if current_tokens + sent_tokens > chunk_size and current:
            chunks.append(" ".join(current))
            # overlap: keep tail sentences that fit within chunk_overlap tokens
            overlap: list[str] = []
            overlap_tokens = 0
            for s in reversed(current):
                t = _count_tokens(s)
                if overlap_tokens + t <= chunk_overlap:
                    overlap.insert(0, s)
                    overlap_tokens += t
                else:
                    break
            current = overlap
            current_tokens = overlap_tokens
        current.append(sent)
        current_tokens += sent_tokens

    if current:
        chunks.append(" ".join(current))

    return [c for c in chunks if c.strip()]


# ── Main chunker ──────────────────────────────────────────────────────────────

def _make_chunk_id(text: str, source: str, page_start: int) -> str:
    digest = hashlib.sha256(f"{text[:100]}{source}{page_start}".encode()).hexdigest()[:16]
    return digest


def chunk_document(
    doc: ParsedDocument,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    max_atomic_tokens: int = 1200,  # keep case studies whole up to this size
) -> list[TextChunk]:
    """
    Convert a ParsedDocument into a list of TextChunks.

    Tables are always atomic. Case studies are atomic up to max_atomic_tokens.
    Everything else is split with a hybrid semantic + sliding-window approach.
    """
    chunks: list[TextChunk] = []

    # Group pages by (chapter, section_title) to form logical sections
    sections: list[tuple[int, str, list[ParsedPage]]] = []
    current_key: Optional[tuple[int, str]] = None
    current_pages: list[ParsedPage] = []

    for page in doc.pages:
        key = (page.chapter, page.section_title)
        if key != current_key:
            if current_pages:
                sections.append((*current_key, current_pages))  # type: ignore[arg-type]
            current_key = key
            current_pages = [page]
        else:
            current_pages.append(page)

    if current_pages and current_key:
        sections.append((*current_key, current_pages))

    for chapter, section_title, pages in sections:
        page_start = pages[0].page_num
        page_end = pages[-1].page_num

        # 1. Emit tables as atomic chunks
        for page in pages:
            for table_md in page.tables:
                cid = _make_chunk_id(table_md, doc.source, page.page_num)
                chunks.append(
                    TextChunk(
                        chunk_id=cid,
                        text=table_md,
                        token_count=_count_tokens(table_md),
                        source=doc.source,
                        page_start=page.page_num,
                        page_end=page.page_num,
                        chapter=chapter,
                        section_title=section_title,
                        chunk_type="table",
                    )
                )

        # 2. Combine body text for this section
        body_text = "\n\n".join(p.text for p in pages if p.text.strip())
        if not body_text.strip():
            continue

        chunk_type = _detect_chunk_type(body_text)
        token_count = _count_tokens(body_text)

        # 3. Atomic chunk if small enough (or is a special type)
        if token_count <= chunk_size or (
            chunk_type in ("case_study", "solution") and token_count <= max_atomic_tokens
        ):
            cid = _make_chunk_id(body_text, doc.source, page_start)
            chunks.append(
                TextChunk(
                    chunk_id=cid,
                    text=body_text,
                    token_count=token_count,
                    source=doc.source,
                    page_start=page_start,
                    page_end=page_end,
                    chapter=chapter,
                    section_title=section_title,
                    chunk_type=chunk_type,
                )
            )
        else:
            # 4. Sliding-window split for large sections
            sub_texts = _sliding_window(body_text, chunk_size, chunk_overlap)
            for sub in sub_texts:
                if not sub.strip():
                    continue
                cid = _make_chunk_id(sub, doc.source, page_start)
                chunks.append(
                    TextChunk(
                        chunk_id=cid,
                        text=sub,
                        token_count=_count_tokens(sub),
                        source=doc.source,
                        page_start=page_start,
                        page_end=page_end,
                        chapter=chapter,
                        section_title=section_title,
                        chunk_type=chunk_type,
                    )
                )

    # Deduplicate by chunk_id
    seen: set[str] = set()
    unique: list[TextChunk] = []
    for c in chunks:
        if c.chunk_id not in seen:
            seen.add(c.chunk_id)
            unique.append(c)

    return unique
