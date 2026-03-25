"""
Student script parser — extracts text and attempts to segment answers
by rubric criterion.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from openai import OpenAI

from config.settings import settings
from grading.prompts import ANSWER_SEGMENTATION_PROMPT, ANSWER_BY_QUESTION_PROMPT
from grading.rubric_parser import Rubric


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class StudentScript:
    student_id: str
    file_name: str
    raw_text: str
    answers: dict[str, str] = field(default_factory=dict)  # criterion_name → text
    page_count: int = 1


# ── Text extraction ────────────────────────────────────────────────────────────

def _pdf_to_text(path: Path) -> tuple[str, int]:
    import fitz
    doc = fitz.open(str(path))
    pages = [page.get_text("text") for page in doc]
    doc.close()
    return "\n\n".join(pages), len(pages)


def _docx_to_text(path: Path) -> str:
    from docx import Document
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def _extract_text(path: Path) -> tuple[str, int]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text, pages = _pdf_to_text(path)
        return text, pages
    if suffix in (".docx", ".doc"):
        return _docx_to_text(path), 1
    if suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8"), 1
    raise ValueError(f"Unsupported student script format: {suffix}")


# ── Student ID detection ──────────────────────────────────────────────────────

_ID_PATTERNS = [
    re.compile(r"(?:student\s*id|student\s*number|id\s*no\.?)\s*[:\-]?\s*([A-Z0-9\-]+)", re.IGNORECASE),
    re.compile(r"\b([0-9]{6,10})\b"),   # bare numeric ID
]


def _detect_student_id(filename: str, text: str) -> str:
    # Try filename first (most reliable)
    stem = Path(filename).stem
    # Common patterns: "12345_John_Doe", "student_12345", etc.
    m = re.search(r"(\d{4,})", stem)
    if m:
        return m.group(1)

    # Try first 500 chars of text
    snippet = text[:500]
    for pattern in _ID_PATTERNS:
        m = pattern.search(snippet)
        if m:
            return m.group(1)

    return stem  # Fall back to filename stem


# ── Answer segmentation ───────────────────────────────────────────────────────

def _segment_answers(
    raw_text: str,
    rubric: Rubric,
    client: OpenAI,
    model: str,
) -> dict[str, str]:
    criteria_list = "\n".join(
        f"- {c.name}: {c.description[:150]}" for c in rubric.criteria
    )
    prompt = ANSWER_SEGMENTATION_PROMPT.format(
        criteria_list=criteria_list,
        submission_text=raw_text[:8000],  # limit to avoid token overflow
    )
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=3000,
        )
        data = json.loads(response.choices[0].message.content)
        segments = data.get("segments", {})
        # Return full text as fallback for empty segments
        return {
            c.name: segments.get(c.name, raw_text)
            for c in rubric.criteria
        }
    except Exception:
        # Fallback: use full text for every criterion
        return {c.name: raw_text for c in rubric.criteria}


# ── Answer segmentation by question number ────────────────────────────────────

def segment_answers_by_questions(
    raw_text: str,
    questions,          # list[ExamQuestion]
    client: OpenAI,
    model: str,
) -> dict[str, str]:
    """
    Map student's raw text to answers by question number.
    Returns dict: { "Question 1": "...", "Question 2": "...", ... }
    """
    questions_list = "\n".join(
        f"Q{q.question_num}: {q.question_text[:200]}" for q in questions
    )
    prompt = ANSWER_BY_QUESTION_PROMPT.format(
        questions_list=questions_list,
        submission_text=raw_text[:8000],
    )
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=3000,
        )
        data = json.loads(response.choices[0].message.content)
        answers = data.get("answers", {})
        # Map to criterion_name keys ("Question 1", "Question 2", ...)
        return {
            f"Question {q.question_num}": answers.get(q.question_num, raw_text)
            for q in questions
        }
    except Exception:
        return {f"Question {q.question_num}": raw_text for q in questions}


# ── Public API ────────────────────────────────────────────────────────────────

def parse_script(
    file_path: str | Path,
    rubric: Optional[Rubric] = None,
    segment: bool = True,
    client: Optional[OpenAI] = None,
) -> StudentScript:
    """
    Parse a student submission file.

    Args:
        file_path: Path to the student's PDF, DOCX, or TXT file.
        rubric: If provided and segment=True, attempt to segment answers
                per rubric criterion using GPT.
        segment: Whether to run answer segmentation (requires rubric).
        client: Optional pre-initialised OpenAI client.

    Returns:
        StudentScript with raw text and optionally segmented answers.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Script not found: {path}")

    raw_text, page_count = _extract_text(path)
    student_id = _detect_student_id(path.name, raw_text)

    answers: dict[str, str] = {}
    if rubric and segment:
        client = client or OpenAI(api_key=settings.openai_api_key)
        answers = _segment_answers(raw_text, rubric, client, settings.chat_model)

    return StudentScript(
        student_id=student_id,
        file_name=path.name,
        raw_text=raw_text,
        answers=answers,
        page_count=page_count,
    )
