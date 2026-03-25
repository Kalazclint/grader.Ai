"""
Evaluation metrics for comparing RAG grades against human ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score, mean_absolute_error


@dataclass
class EvaluationResult:
    n_submissions: int
    n_criteria_compared: int
    overall_kappa: float            # linear weighted Cohen's Kappa
    overall_rmse: float
    overall_mae: float
    overall_pearson_r: float
    overall_pearson_p: float
    agreement_within_1pt: float     # fraction of scores within 1 point
    agreement_within_2pt: float
    per_criterion_df: pd.DataFrame  # criterion-level breakdown
    score_bias: float               # mean(rag - human): positive = RAG grades higher


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _agreement_within(y_true: np.ndarray, y_pred: np.ndarray, n: float) -> float:
    return float(np.mean(np.abs(y_true - y_pred) <= n))


def _safe_kappa(y_true: list, y_pred: list) -> float:
    """Compute linear weighted kappa, handling edge cases."""
    try:
        # Discretize to nearest 0.5 for kappa
        yt = [round(x * 2) / 2 for x in y_true]
        yp = [round(x * 2) / 2 for x in y_pred]
        return float(cohen_kappa_score(yt, yp, weights="linear"))
    except Exception:
        return float("nan")


def compute_metrics(
    ground_truth_scores: list[float],
    rag_scores: list[float],
    criterion_names: list[str],
) -> EvaluationResult:
    """
    Compute all evaluation metrics comparing RAG grades to human grades.

    Args:
        ground_truth_scores: Human-assigned scores (one per data point).
        rag_scores: RAG-assigned scores (one per data point).
        criterion_names: Criterion name for each score pair (for per-criterion breakdown).

    Returns:
        EvaluationResult with all metrics.
    """
    assert len(ground_truth_scores) == len(rag_scores) == len(criterion_names)

    yt = np.array(ground_truth_scores, dtype=float)
    yp = np.array(rag_scores, dtype=float)

    kappa = _safe_kappa(ground_truth_scores, rag_scores)
    rmse = _rmse(yt, yp)
    mae = float(mean_absolute_error(yt, yp))
    bias = float(np.mean(yp - yt))

    try:
        pearson_r, pearson_p = pearsonr(yt, yp)
    except Exception:
        pearson_r, pearson_p = float("nan"), float("nan")

    agree_1 = _agreement_within(yt, yp, 1.0)
    agree_2 = _agreement_within(yt, yp, 2.0)

    # Per-criterion breakdown
    df = pd.DataFrame({
        "criterion": criterion_names,
        "human_score": yt,
        "rag_score": yp,
        "error": yp - yt,
        "abs_error": np.abs(yp - yt),
    })
    per_crit = (
        df.groupby("criterion")
        .agg(
            n=("human_score", "count"),
            human_mean=("human_score", "mean"),
            rag_mean=("rag_score", "mean"),
            mae=("abs_error", "mean"),
            bias=("error", "mean"),
        )
        .reset_index()
        .round(3)
    )

    return EvaluationResult(
        n_submissions=len(set(zip(ground_truth_scores, rag_scores))),
        n_criteria_compared=len(ground_truth_scores),
        overall_kappa=round(kappa, 4),
        overall_rmse=round(rmse, 4),
        overall_mae=round(mae, 4),
        overall_pearson_r=round(float(pearson_r), 4),
        overall_pearson_p=round(float(pearson_p), 6),
        agreement_within_1pt=round(agree_1, 4),
        agreement_within_2pt=round(agree_2, 4),
        per_criterion_df=per_crit,
        score_bias=round(bias, 4),
    )


def interpret_kappa(kappa: float) -> str:
    """Return Landis & Koch (1977) interpretation of kappa."""
    if kappa >= 0.81:
        return "Almost perfect agreement"
    if kappa >= 0.61:
        return "Substantial agreement"
    if kappa >= 0.41:
        return "Moderate agreement"
    if kappa >= 0.21:
        return "Fair agreement"
    if kappa >= 0.0:
        return "Slight agreement"
    return "Poor agreement (worse than chance)"
