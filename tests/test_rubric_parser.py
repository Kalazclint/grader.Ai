"""Tests for rubric_parser module."""

import json
import pytest
from unittest.mock import MagicMock, patch
from grading.rubric_parser import Rubric, RubricCriterion, _llm_extract_rubric


SAMPLE_RUBRIC_JSON = {
    "assignment_name": "Homework 2",
    "total_points": 30,
    "criteria": [
        {
            "name": "Hypothesis Statement",
            "description": "State H0 and H1 clearly with correct notation.",
            "max_points": 10,
            "partial_credit": True,
        },
        {
            "name": "Test Statistic",
            "description": "Compute the correct t-statistic.",
            "max_points": 10,
            "partial_credit": True,
        },
        {
            "name": "Conclusion",
            "description": "State conclusion in context at alpha=0.05.",
            "max_points": 10,
            "partial_credit": False,
        },
    ],
}


def test_rubric_from_dict():
    rubric = Rubric.from_dict(SAMPLE_RUBRIC_JSON)
    assert rubric.assignment_name == "Homework 2"
    assert rubric.total_points == 30
    assert len(rubric.criteria) == 3
    assert rubric.criteria[0].name == "Hypothesis Statement"
    assert rubric.criteria[0].max_points == 10


def test_rubric_to_dict_roundtrip():
    rubric = Rubric.from_dict(SAMPLE_RUBRIC_JSON)
    d = rubric.to_dict()
    rubric2 = Rubric.from_dict(d)
    assert rubric2.assignment_name == rubric.assignment_name
    assert rubric2.total_points == rubric.total_points
    assert len(rubric2.criteria) == len(rubric.criteria)


def test_criterion_from_dict():
    c = RubricCriterion.from_dict(SAMPLE_RUBRIC_JSON["criteria"][0])
    assert c.name == "Hypothesis Statement"
    assert c.max_points == 10.0
    assert c.partial_credit is True


def test_criterion_to_dict():
    c = RubricCriterion(
        criterion_id="abc",
        name="Test",
        description="Do the test",
        max_points=5.0,
        partial_credit=True,
    )
    d = c.to_dict()
    assert d["name"] == "Test"
    assert d["max_points"] == 5.0


@patch("grading.rubric_parser.OpenAI")
def test_llm_extract_rubric(mock_openai_class):
    """LLM extraction returns properly structured dict."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices[0].message.content = json.dumps(SAMPLE_RUBRIC_JSON)
    mock_client.chat.completions.create.return_value = mock_response

    result = _llm_extract_rubric("rubric text", mock_client, "gpt-4o")
    assert result["assignment_name"] == "Homework 2"
    assert len(result["criteria"]) == 3
