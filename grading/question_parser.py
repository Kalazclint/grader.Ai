"""
Question sheet parser — extracts numbered exam questions with point values
from a PDF, DOCX, or TXT file using GPT.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from openai import OpenAI

from config.settings import settings
from grading.prompts import QUESTION_EXTRACTION_PROMPT


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class ExamQuestion:
    question_num: str       # "1", "2", "1a", "1b", etc.
    question_text: str      # full text of the question
    max_points: float       # 0.0 if not specified in the sheet
    sub_questions: list[str] = field(default_factory=list)  # for multi-part Qs

    def to_dict(self) -> dict:
        return {
            "question_num": self.question_num,
            "question_text": self.question_text,
            "max_points": self.max_points,
            "sub_questions": self.sub_questions,
        }

    @property
    def criterion_name(self) -> str:
        """Maps to a RubricCriterion name for use in the existing grading pipeline."""
        return f"Question {self.question_num}"


@dataclass
class ExamPaper:
    exam_id: str
    exam_name: str
    questions: list[ExamQuestion]
    total_points: float
    source_file: str = ""

    def to_dict(self) -> dict:
        return {
            "exam_id": self.exam_id,
            "exam_name": self.exam_name,
            "questions": [q.to_dict() for q in self.questions],
            "total_points": self.total_points,
            "source_file": self.source_file,
        }

    def to_rubric(self):
        """
        Convert this ExamPaper into a Rubric so we can reuse the existing
        grading pipeline without duplication.
        """
        from grading.rubric_parser import Rubric, RubricCriterion

        criteria = [
            RubricCriterion(
                criterion_id=str(uuid.uuid4()),
                name=q.criterion_name,
                description=q.question_text,
                max_points=q.max_points if q.max_points > 0 else 10.0,
                partial_credit=True,
            )
            for q in self.questions
        ]
        return Rubric(
            rubric_id=self.exam_id,
            assignment_name=self.exam_name,
            total_points=sum(c.max_points for c in criteria),
            criteria=criteria,
            source_file=self.source_file,
        )


# ── Text extraction ───────────────────────────────────────────────────────────

def _extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import fitz
        doc = fitz.open(str(path))
        text = "\n\n".join(page.get_text("text") for page in doc)
        doc.close()
        return text
    if suffix in (".docx", ".doc"):
        from docx import Document
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    if suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8")
    raise ValueError(f"Unsupported file type: {suffix}")


# ── LLM extraction ────────────────────────────────────────────────────────────

def _llm_extract_questions(raw_text: str, client: OpenAI, model: str) -> dict:
    prompt = QUESTION_EXTRACTION_PROMPT.format(questions_text=raw_text[:7000])
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.0,
        max_tokens=3000,
    )
    return json.loads(response.choices[0].message.content)


# ── Public API ────────────────────────────────────────────────────────────────

def parse_questions(
    file_path: str | Path,
    exam_id: Optional[str] = None,
    client: Optional[OpenAI] = None,
) -> ExamPaper:
    """
    Parse a questions sheet (PDF, DOCX, TXT) into an ExamPaper object.

    Args:
        file_path: Path to the questions file.
        exam_id: Optional ID; generated if not provided.
        client: Optional pre-initialised OpenAI client.

    Returns:
        ExamPaper with a list of ExamQuestion objects.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Questions file not found: {path}")

    raw_text = _extract_text(path)
    if not raw_text.strip():
        raise ValueError(f"Could not extract text from: {path}")

    client = client or OpenAI(api_key=settings.openai_api_key)
    data = _llm_extract_questions(raw_text, client, settings.chat_model)

    questions = []
    for q in data.get("questions", []):
        questions.append(
            ExamQuestion(
                question_num=str(q.get("question_num", len(questions) + 1)),
                question_text=q.get("question_text", ""),
                max_points=float(q.get("max_points", 0.0)),
                sub_questions=q.get("sub_questions", []),
            )
        )

    total = sum(q.max_points for q in questions)

    return ExamPaper(
        exam_id=exam_id or str(uuid.uuid4()),
        exam_name=data.get("exam_name", path.stem),
        questions=questions,
        total_points=total,
        source_file=path.name,
    )
