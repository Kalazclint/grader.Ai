"""Tests for the grading pipeline."""

import json
import pytest
from unittest.mock import MagicMock, patch
from grading.grader import RAGGrader, GradeReport, CriterionGrade, _letter_grade
from grading.rubric_parser import Rubric, RubricCriterion
from grading.script_parser import StudentScript


def make_rubric() -> Rubric:
    return Rubric(
        rubric_id="test-rubric-1",
        assignment_name="Test Assignment",
        total_points=30,
        criteria=[
            RubricCriterion("c1", "Hypothesis", "State H0 and H1.", 10, True),
            RubricCriterion("c2", "Computation", "Compute t-statistic.", 10, True),
            RubricCriterion("c3", "Conclusion", "State conclusion.", 10, False),
        ],
    )


def make_script() -> StudentScript:
    return StudentScript(
        student_id="12345",
        file_name="student_12345.pdf",
        raw_text="H0: mean = 0. H1: mean != 0. t = 2.45. p < 0.05. Reject H0.",
        answers={
            "Hypothesis": "H0: mean = 0. H1: mean != 0.",
            "Computation": "t = 2.45",
            "Conclusion": "p < 0.05. Reject H0.",
        },
    )


def make_criterion_grade_response(score: float, name: str) -> str:
    return json.dumps({
        "criterion_name": name,
        "score_awarded": score,
        "max_points": 10,
        "justification": "Good answer.",
        "textbook_reference": "Chapter 2",
        "misconceptions": [],
        "strengths": ["Clear notation"],
        "improvement_suggestions": "None needed.",
    })


@patch("grading.grader.OpenAI")
def test_grade_criterion(mock_openai_class):
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices[0].message.content = make_criterion_grade_response(8.0, "Hypothesis")
    mock_client.chat.completions.create.return_value = mock_resp

    rubric = make_rubric()
    grader = RAGGrader(client=mock_client)

    grade = grader.grade_criterion(rubric.criteria[0], "H0: mu=0 H1: mu!=0", [])
    assert grade.score_awarded == 8.0
    assert grade.max_points == 10.0
    assert grade.criterion_name == "Hypothesis"


@patch("grading.grader.OpenAI")
def test_grade_submission_totals(mock_openai_class):
    mock_client = MagicMock()
    rubric = make_rubric()
    script = make_script()

    # Mock retriever
    mock_retriever = MagicMock()
    mock_retriever.retrieve_for_grading.return_value = []

    # Return different scores for criterion + overall feedback
    call_count = [0]

    def side_effect(**kwargs):
        call_count[0] += 1
        resp = MagicMock()
        if call_count[0] <= 3:  # criterion grading calls
            names = ["Hypothesis", "Computation", "Conclusion"]
            scores = [8.0, 7.0, 9.0]
            idx = call_count[0] - 1
            resp.choices[0].message.content = make_criterion_grade_response(
                scores[idx], names[idx]
            )
        else:
            resp.choices[0].message.content = "Good overall performance."
        return resp

    mock_client.chat.completions.create.side_effect = side_effect

    grader = RAGGrader(client=mock_client, retriever=mock_retriever)
    report = grader.grade_submission(script, rubric)

    assert report.total_score == pytest.approx(24.0)
    assert report.max_total == 30
    assert report.percentage == pytest.approx(80.0)
    assert len(report.criterion_grades) == 3


def test_letter_grade():
    assert _letter_grade(95) == "A"
    assert _letter_grade(91) == "A-"
    assert _letter_grade(85) == "B"
    assert _letter_grade(72) == "C-"
    assert _letter_grade(55) == "F"


def test_grade_report_roundtrip():
    report = GradeReport(
        student_id="99999",
        assignment_name="HW1",
        total_score=25.0,
        max_total=30.0,
        criterion_grades=[
            CriterionGrade("Hyp", 8.0, 10.0, "OK", "Textbook ref"),
        ],
        overall_feedback="Good work.",
    )
    d = report.to_dict()
    restored = GradeReport.from_dict(d)
    assert restored.student_id == report.student_id
    assert restored.total_score == report.total_score
    assert len(restored.criterion_grades) == 1
    assert restored.letter_grade == report.letter_grade
