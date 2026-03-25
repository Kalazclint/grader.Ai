"""
PDF Parser — supports Docling (accurate, slow) and PyMuPDF (fast) backends.
Produces structured ParsedDocument objects with chapter/section metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


# ── Data models ──────────────────────────────────────────────────────────────

@dataclass
class ParsedPage:
    page_num: int
    text: str
    tables: list[str] = field(default_factory=list)   # tables as markdown
    section_title: str = ""
    chapter: int = 0


@dataclass
class ParsedDocument:
    source: str
    pages: list[ParsedPage]
    metadata: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)

    @property
    def total_pages(self) -> int:
        return len(self.pages)


# ── Heading / chapter detection helpers ──────────────────────────────────────

_CHAPTER_RE = re.compile(
    r"(?:^|\n)\s*(?:CHAPTER\s+(\d+)|Chapter\s+(\d+))", re.IGNORECASE
)
_SECTION_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"CASE STUDY \d+\.\d+"
    r"|SECTION \d+\.\d+"
    r"|EXERCISE \d+\.\d+"
    r"|[A-Z][A-Z\s]{4,40}"  # all-caps headings ≥5 chars
    r")",
    re.IGNORECASE,
)


def _detect_chapter(text: str) -> int:
    m = _CHAPTER_RE.search(text)
    if m:
        return int(m.group(1) or m.group(2))
    return 0


def _detect_section(text: str) -> str:
    m = _SECTION_RE.search(text)
    return m.group(0).strip() if m else ""


# ── PyMuPDF backend ──────────────────────────────────────────────────────────

def _parse_with_fitz(
    pdf_path: Path,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> ParsedDocument:
    import fitz  # PyMuPDF

    doc = fitz.open(str(pdf_path))
    pages: list[ParsedPage] = []
    current_chapter = 0
    current_section = ""

    for i, page in enumerate(doc):
        if progress_cb:
            progress_cb(i + 1, len(doc))

        # Extract text
        text = page.get_text("text")

        # Extract tables as markdown
        tables_md: list[str] = []
        try:
            for table in page.find_tables():
                rows = table.extract()
                if rows:
                    header = "| " + " | ".join(str(c) for c in rows[0]) + " |"
                    sep = "| " + " | ".join("---" for _ in rows[0]) + " |"
                    body = "\n".join(
                        "| " + " | ".join(str(c) for c in row) + " |"
                        for row in rows[1:]
                    )
                    tables_md.append("\n".join([header, sep, body]))
        except Exception:
            pass

        # Update chapter / section tracking
        ch = _detect_chapter(text)
        if ch:
            current_chapter = ch
        sec = _detect_section(text)
        if sec:
            current_section = sec

        pages.append(
            ParsedPage(
                page_num=i + 1,
                text=text.strip(),
                tables=tables_md,
                section_title=current_section,
                chapter=current_chapter,
            )
        )

    doc.close()
    return ParsedDocument(
        source=pdf_path.name,
        pages=pages,
        metadata={
            "title": pdf_path.stem,
            "total_pages": len(pages),
            "parser": "PyMuPDF",
        },
    )


# ── Docling backend ───────────────────────────────────────────────────────────

def _parse_with_docling(
    pdf_path: Path,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> ParsedDocument:
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.pipeline_options import PdfPipelineOptions

    pipeline_opts = PdfPipelineOptions()
    pipeline_opts.do_ocr = False          # textbook is digital-native
    pipeline_opts.do_table_structure = True

    converter = DocumentConverter(
        format_options={"pdf": PdfFormatOption(pipeline_options=pipeline_opts)}
    )

    result = converter.convert(str(pdf_path))
    dl_doc = result.document

    # Docling gives us a flat list of elements; group by page
    page_texts: dict[int, list[str]] = {}
    page_tables: dict[int, list[str]] = {}

    for item in dl_doc.texts:
        pn = getattr(item.prov[0], "page_no", 1) if item.prov else 1
        page_texts.setdefault(pn, []).append(item.text)

    for table in dl_doc.tables:
        pn = getattr(table.prov[0], "page_no", 1) if table.prov else 1
        # Export as markdown
        md = table.export_to_markdown()
        page_tables.setdefault(pn, []).append(md)

    all_page_nums = sorted(set(list(page_texts.keys()) + list(page_tables.keys())))
    if not all_page_nums:
        all_page_nums = [1]

    pages: list[ParsedPage] = []
    current_chapter = 0
    current_section = ""

    for idx, pn in enumerate(all_page_nums):
        if progress_cb:
            progress_cb(idx + 1, len(all_page_nums))

        text = "\n".join(page_texts.get(pn, []))
        tables_md = page_tables.get(pn, [])

        ch = _detect_chapter(text)
        if ch:
            current_chapter = ch
        sec = _detect_section(text)
        if sec:
            current_section = sec

        pages.append(
            ParsedPage(
                page_num=pn,
                text=text.strip(),
                tables=tables_md,
                section_title=current_section,
                chapter=current_chapter,
            )
        )

    return ParsedDocument(
        source=pdf_path.name,
        pages=pages,
        metadata={
            "title": pdf_path.stem,
            "total_pages": len(pages),
            "parser": "Docling",
        },
    )


# ── Public API ────────────────────────────────────────────────────────────────

def parse_pdf(
    pdf_path: str | Path,
    parser: str = "auto",
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> ParsedDocument:
    """
    Parse a PDF file into a ParsedDocument.

    Args:
        pdf_path: Path to the PDF file.
        parser: "docling", "pymupdf", or "auto" (tries Docling, falls back to PyMuPDF).
        progress_cb: Optional callback(current_page, total_pages).

    Returns:
        ParsedDocument with per-page structured content.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if parser == "pymupdf":
        return _parse_with_fitz(pdf_path, progress_cb)

    if parser == "docling":
        return _parse_with_docling(pdf_path, progress_cb)

    # auto — try Docling, fall back to PyMuPDF
    try:
        import docling  # noqa: F401
        return _parse_with_docling(pdf_path, progress_cb)
    except ImportError:
        print("[pdf_parser] Docling not installed — using PyMuPDF fallback.")
        return _parse_with_fitz(pdf_path, progress_cb)
    except Exception as e:
        print(f"[pdf_parser] Docling failed ({e}) — falling back to PyMuPDF.")
        return _parse_with_fitz(pdf_path, progress_cb)
