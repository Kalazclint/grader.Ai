"""Tests for evaluation metrics."""

import pytest
import numpy as np
from evaluation.metrics import compute_metrics, interpret_kappa, _rmse, _agreement_within


def test_perfect_agreement():
    scores = [5.0, 8.0, 10.0, 3.0, 7.0]
    result = compute_metrics(scores, scores, ["A", "B", "C", "D", "E"])
    assert result.overall_kappa == pytest.approx(1.0, abs=0.01)
    assert result.overall_rmse == pytest.approx(0.0, abs=0.01)
    assert result.overall_mae == pytest.approx(0.0, abs=0.01)
    assert result.agreement_within_1pt == pytest.approx(1.0)


def test_complete_disagreement():
    human = [0.0, 0.0, 0.0, 0.0, 0.0]
    rag = [10.0, 10.0, 10.0, 10.0, 10.0]
    result = compute_metrics(human, rag, ["A", "B", "C", "D", "E"])
    assert result.overall_rmse == pytest.approx(10.0, abs=0.01)
    assert result.score_bias == pytest.approx(10.0, abs=0.01)
    assert result.agreement_within_1pt == pytest.approx(0.0)


def test_per_criterion_breakdown():
    human =  [8.0, 9.0, 5.0, 6.0]
    rag    =  [7.0, 9.0, 6.0, 5.0]
    names  =  ["A", "B", "A", "B"]
    result = compute_metrics(human, rag, names)
    df = result.per_criterion_df
    assert set(df["criterion"]) == {"A", "B"}
    row_a = df[df["criterion"] == "A"].iloc[0]
    assert row_a["n"] == 2


def test_rmse():
    assert _rmse(np.array([0.0, 0.0]), np.array([3.0, 4.0])) == pytest.approx(3.5355, abs=0.01)


def test_agreement_within():
    yt = np.array([5.0, 5.0, 5.0, 5.0])
    yp = np.array([4.5, 6.5, 5.0, 3.9])
    # Within 1pt: 4.5 (yes), 6.5 (no), 5.0 (yes), 3.9 (no)  → 2/4 = 0.5
    assert _agreement_within(yt, yp, 1.0) == pytest.approx(0.5)


def test_interpret_kappa():
    assert "Almost perfect" in interpret_kappa(0.85)
    assert "Substantial" in interpret_kappa(0.70)
    assert "Moderate" in interpret_kappa(0.55)
    assert "Poor" in interpret_kappa(-0.1)
