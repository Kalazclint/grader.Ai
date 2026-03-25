"""
Rubric parser — two-stage: regex/structural extraction + LLM normalization.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from openai import OpenAI

from config.settings import settings
from grading.prompts import RUBRIC_EXTRACTION_PROMPT


# ── Data models ──────────────────────────────────────────────────────────────

@dataclass
class RubricCriterion:
    criterion_id: str
    name: str
    description: str
    max_points: float
    partial_credit: bool = True

    def to_dict(self) -> dict:
        return {
            "criterion_id": self.criterion_id,
            "name": self.name,
            "description": self.description,
            "max_points": self.max_points,
            "partial_credit": self.partial_credit,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RubricCriterion":
        return cls(
            criterion_id=d.get("criterion_id", str(uuid.uuid4())),
            name=d["name"],
            description=d["description"],
            max_points=float(d["max_points"]),
            partial_credit=bool(d.get("partial_credit", True)),
        )


@dataclass
class Rubric:
    rubric_id: str
    assignment_name: str
    total_points: float
    criteria: list[RubricCriterion]
    source_file: str = ""

    def to_dict(self) -> dict:
        return {
            "rubric_id": self.rubric_id,
            "assignment_name": self.assignment_name,
            "total_points": self.total_points,
            "criteria": [c.to_dict() for c in self.criteria],
            "source_file": self.source_file,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Rubric":
        criteria = [RubricCriterion.from_dict(c) for c in d.get("criteria", [])]
        return cls(
            rubric_id=d.get("rubric_id", str(uuid.uuid4())),
            assignment_name=d.get("assignment_name", "Assignment"),
            total_points=float(d.get("total_points", sum(c.max_points for c in criteria))),
            criteria=criteria,
            source_file=d.get("source_file", ""),
        )


# ── Text extraction from files ────────────────────────────────────────────────

def _extract_text_from_pdf(path: Path) -> str:
    import fitz
    doc = fitz.open(str(path))
    texts = [page.get_text("text") for page in doc]
    doc.close()
    return "\n\n".join(texts)


def _extract_text_from_docx(path: Path) -> str:
    from docx import Document
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def extract_raw_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_text_from_pdf(path)
    if suffix in (".docx", ".doc"):
        return _extract_text_from_docx(path)
    if suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8")
    raise ValueError(f"Unsupported file type: {suffix}")


# ── LLM-based rubric extraction ───────────────────────────────────────────────

def _llm_extract_rubric(raw_text: str, client: OpenAI, model: str) -> dict:
    prompt = RUBRIC_EXTRACTION_PROMPT.format(rubric_text=raw_text[:6000])
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.0,
        max_tokens=2000,
    )
    return json.loads(response.choices[0].message.content)


# ── Public API ────────────────────────────────────────────────────────────────

def parse_rubric(
    file_path: str | Path,
    rubric_id: Optional[str] = None,
    client: Optional[OpenAI] = None,
) -> Rubric:
    """
    Parse a rubric file (PDF, DOCX, TXT) into a Rubric object.

    Uses GPT to extract and normalize criteria from any format.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Rubric file not found: {path}")

    raw_text = extract_raw_text(path)
    if not raw_text.strip():
        raise ValueError(f"Could not extract text from rubric: {path}")

    client = client or OpenAI(api_key=settings.openai_api_key)
    data = _llm_extract_rubric(raw_text, client, settings.chat_model)

    rid = rubric_id or str(uuid.uuid4())
    criteria = []
    for c in data.get("criteria", []):
        criteria.append(
            RubricCriterion(
                criterion_id=str(uuid.uuid4()),
                name=c.get("name", "Unnamed"),
                description=c.get("description", ""),
                max_points=float(c.get("max_points", 0)),
                partial_credit=bool(c.get("partial_credit", True)),
            )
        )

    total = sum(c.max_points for c in criteria)

    return Rubric(
        rubric_id=rid,
        assignment_name=data.get("assignment_name", path.stem),
        total_points=total,
        criteria=criteria,
        source_file=path.name,
    )


def rubric_from_dict(data: dict) -> Rubric:
    """Reconstruct a Rubric from a saved dict (e.g., from JSON)."""
    return Rubric.from_dict(data)
