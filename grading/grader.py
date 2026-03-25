"""
Core grading pipeline — orchestrates retrieval, prompting, and report assembly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from openai import OpenAI

from config.settings import settings
from grading.prompts import (
    GRADING_PROMPT_TEMPLATE,
    OVERALL_FEEDBACK_PROMPT,
    SYSTEM_PROMPT_GRADER,
)
from grading.rubric_parser import Rubric, RubricCriterion
from grading.script_parser import StudentScript, segment_answers_by_questions
from vectorstore.chroma_store import RetrievedChunk
from vectorstore.retriever import GraderRetriever


# ── Output data models ────────────────────────────────────────────────────────

@dataclass
class CriterionGrade:
    criterion_name: str
    score_awarded: float
    max_points: float
    justification: str
    textbook_reference: str
    misconceptions: list[str] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)
    improvement_suggestions: str = ""
    retrieved_chunk_ids: list[str] = field(default_factory=list)

    @property
    def percentage(self) -> float:
        return (self.score_awarded / self.max_points * 100) if self.max_points else 0.0

    def to_dict(self) -> dict:
        return {
            "criterion_name": self.criterion_name,
            "score_awarded": self.score_awarded,
            "max_points": self.max_points,
            "percentage": round(self.percentage, 1),
            "justification": self.justification,
            "textbook_reference": self.textbook_reference,
            "misconceptions": self.misconceptions,
            "strengths": self.strengths,
            "improvement_suggestions": self.improvement_suggestions,
        }


_LETTER_GRADES = [
    (93, "A"), (90, "A-"), (87, "B+"), (83, "B"), (80, "B-"),
    (77, "C+"), (73, "C"), (70, "C-"), (67, "D+"), (60, "D"), (0, "F"),
]


def _letter_grade(percentage: float) -> str:
    for threshold, grade in _LETTER_GRADES:
        if percentage >= threshold:
            return grade
    return "F"


@dataclass
class GradeReport:
    student_id: str
    assignment_name: str
    total_score: float
    max_total: float
    criterion_grades: list[CriterionGrade]
    overall_feedback: str = ""
    graded_at: str = ""
    model_used: str = ""

    @property
    def percentage(self) -> float:
        return (self.total_score / self.max_total * 100) if self.max_total else 0.0

    @property
    def letter_grade(self) -> str:
        return _letter_grade(self.percentage)

    def to_dict(self) -> dict:
        return {
            "student_id": self.student_id,
            "assignment_name": self.assignment_name,
            "total_score": round(self.total_score, 2),
            "max_total": self.max_total,
            "percentage": round(self.percentage, 1),
            "letter_grade": self.letter_grade,
            "criterion_grades": [g.to_dict() for g in self.criterion_grades],
            "overall_feedback": self.overall_feedback,
            "graded_at": self.graded_at,
            "model_used": self.model_used,
        }

    def save(self, output_dir: str | Path) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{self.student_id}_{self.assignment_name.replace(' ', '_')}.json"
        out_path = output_dir / fname
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls, d: dict) -> "GradeReport":
        criteria = [
            CriterionGrade(
                criterion_name=g["criterion_name"],
                score_awarded=g["score_awarded"],
                max_points=g["max_points"],
                justification=g["justification"],
                textbook_reference=g.get("textbook_reference", ""),
                misconceptions=g.get("misconceptions", []),
                strengths=g.get("strengths", []),
                improvement_suggestions=g.get("improvement_suggestions", ""),
            )
            for g in d.get("criterion_grades", [])
        ]
        return cls(
            student_id=d["student_id"],
            assignment_name=d["assignment_name"],
            total_score=d["total_score"],
            max_total=d["max_total"],
            criterion_grades=criteria,
            overall_feedback=d.get("overall_feedback", ""),
            graded_at=d.get("graded_at", ""),
            model_used=d.get("model_used", ""),
        )


# ── Passage formatter ─────────────────────────────────────────────────────────

def _format_passages(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(No relevant textbook passages retrieved.)"
    parts = []
    for i, c in enumerate(chunks, 1):
        header = f"[{i}] Chapter {c.chapter}, p.{c.page_start}"
        if c.section_title:
            header += f" — {c.section_title}"
        parts.append(f"{header}\n{c.text[:800]}")
    return "\n\n---\n\n".join(parts)


# ── Core grader ───────────────────────────────────────────────────────────────

class RAGGrader:
    """Grade student submissions against a rubric using RAG + GPT-4o."""

    def __init__(
        self,
        retriever: Optional[GraderRetriever] = None,
        client: Optional[OpenAI] = None,
        model: Optional[str] = None,
    ):
        self.retriever = retriever or GraderRetriever()
        self.client = client or OpenAI(api_key=settings.openai_api_key)
        self.model = model or settings.chat_model

    def grade_criterion(
        self,
        criterion: RubricCriterion,
        answer_text: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> CriterionGrade:
        """Grade a single rubric criterion."""
        passages = _format_passages(retrieved_chunks)

        prompt = GRADING_PROMPT_TEMPLATE.format(
            criterion_name=criterion.name,
            max_points=criterion.max_points,
            partial_credit=str(criterion.partial_credit),
            criterion_description=criterion.description,
            retrieved_passages=passages,
            student_answer=answer_text[:4000],  # cap to avoid token overflow
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_GRADER},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=1000,
        )

        data = json.loads(response.choices[0].message.content)

        # Clamp score to valid range
        score = float(data.get("score_awarded", 0))
        score = max(0.0, min(score, criterion.max_points))

        return CriterionGrade(
            criterion_name=criterion.name,
            score_awarded=score,
            max_points=criterion.max_points,
            justification=data.get("justification", ""),
            textbook_reference=data.get("textbook_reference", ""),
            misconceptions=data.get("misconceptions", []),
            strengths=data.get("strengths", []),
            improvement_suggestions=data.get("improvement_suggestions", ""),
            retrieved_chunk_ids=[c.chunk_id for c in retrieved_chunks],
        )

    def grade_submission(
        self,
        script: StudentScript,
        rubric: Rubric,
        chapter_hint: Optional[int] = None,
        progress_cb=None,
    ) -> GradeReport:
        """
        Grade a full student submission against a rubric.

        Args:
            script: Parsed student submission.
            rubric: Parsed rubric with criteria.
            chapter_hint: Optional chapter number to bias retrieval.
            progress_cb: Optional callback(criterion_idx, total_criteria).

        Returns:
            GradeReport with per-criterion grades and overall feedback.
        """
        criterion_grades: list[CriterionGrade] = []

        for i, criterion in enumerate(rubric.criteria):
            if progress_cb:
                progress_cb(i, len(rubric.criteria))

            # Get the student's answer for this criterion
            answer_text = script.answers.get(criterion.name, script.raw_text)

            # Retrieve relevant textbook passages
            chunks = self.retriever.retrieve_for_grading(
                criterion_description=criterion.description,
                student_answer=answer_text,
                chapter_hint=chapter_hint,
            )

            # Grade this criterion
            grade = self.grade_criterion(criterion, answer_text, chunks)
            criterion_grades.append(grade)

        if progress_cb:
            progress_cb(len(rubric.criteria), len(rubric.criteria))

        total_score = sum(g.score_awarded for g in criterion_grades)
        max_total = rubric.total_points

        # Synthesise overall feedback
        criterion_summary = "\n".join(
            f"- {g.criterion_name}: {g.score_awarded}/{g.max_points} — {g.justification}"
            for g in criterion_grades
        )
        feedback_prompt = OVERALL_FEEDBACK_PROMPT.format(
            assignment_name=rubric.assignment_name,
            total_score=round(total_score, 2),
            max_total=max_total,
            percentage=(total_score / max_total * 100) if max_total else 0,
            criterion_summary=criterion_summary,
        )
        feedback_response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": feedback_prompt}],
            temperature=0.3,
            max_tokens=300,
        )
        overall_feedback = feedback_response.choices[0].message.content.strip()

        return GradeReport(
            student_id=script.student_id,
            assignment_name=rubric.assignment_name,
            total_score=round(total_score, 2),
            max_total=max_total,
            criterion_grades=criterion_grades,
            overall_feedback=overall_feedback,
            graded_at=datetime.utcnow().isoformat(),
            model_used=self.model,
        )

    def grade_exam(
        self,
        exam_paper,              # ExamPaper from question_parser
        script: StudentScript,
        chapter_hint: Optional[int] = None,
        progress_cb=None,
    ) -> GradeReport:
        """
        Grade a student's answer sheet against a questions sheet.

        Converts the ExamPaper into a Rubric internally, then segments the
        student's answers by question number before calling grade_submission().

        Args:
            exam_paper: Parsed ExamPaper (questions + point values).
            script: Parsed student submission (raw text).
            chapter_hint: Optional chapter to bias retrieval toward.
            progress_cb: Optional callback(done, total).

        Returns:
            GradeReport with one CriterionGrade per question.
        """
        # Segment student answers by question number
        segmented = segment_answers_by_questions(
            raw_text=script.raw_text,
            questions=exam_paper.questions,
            client=self.client,
            model=self.model,
        )
        script.answers = segmented

        # Convert questions → Rubric and reuse existing grading pipeline
        rubric = exam_paper.to_rubric()
        return self.grade_submission(
            script=script,
            rubric=rubric,
            chapter_hint=chapter_hint,
            progress_cb=progress_cb,
        )
