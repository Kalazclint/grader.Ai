"""
Batch evaluator — loads ground truth grade reports and compares to RAG grades.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from evaluation.metrics import EvaluationResult, compute_metrics, interpret_kappa
from grading.grader import GradeReport


class GradeEvaluator:
    """Compare RAG-generated grade reports against human ground truth."""

    def load_ground_truth(self, folder_path: str | Path) -> list[GradeReport]:
        """Load all JSON grade report files from a folder."""
        folder = Path(folder_path)
        reports: list[GradeReport] = []
        for json_file in sorted(folder.glob("*.json")):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                reports.append(GradeReport.from_dict(data))
            except Exception as e:
                print(f"[evaluator] Skipping {json_file.name}: {e}")
        return reports

    def align_grades(
        self,
        ground_truth: list[GradeReport],
        rag_grades: list[GradeReport],
    ) -> list[tuple[GradeReport, GradeReport]]:
        """Pair ground truth and RAG reports by student_id."""
        gt_map = {r.student_id: r for r in ground_truth}
        pairs = []
        for rag in rag_grades:
            gt = gt_map.get(rag.student_id)
            if gt:
                pairs.append((gt, rag))
            else:
                print(f"[evaluator] No ground truth for student {rag.student_id}")
        return pairs

    def evaluate(
        self,
        ground_truth: list[GradeReport],
        rag_grades: list[GradeReport],
    ) -> EvaluationResult:
        """Compute evaluation metrics for aligned grade pairs."""
        pairs = self.align_grades(ground_truth, rag_grades)
        if not pairs:
            raise ValueError("No matching student IDs between ground truth and RAG grades.")

        gt_scores: list[float] = []
        rag_scores: list[float] = []
        criterion_names: list[str] = []

        for gt_report, rag_report in pairs:
            gt_criteria = {g.criterion_name: g.score_awarded for g in gt_report.criterion_grades}
            for rag_grade in rag_report.criterion_grades:
                gt_score = gt_criteria.get(rag_grade.criterion_name)
                if gt_score is not None:
                    gt_scores.append(gt_score)
                    rag_scores.append(rag_grade.score_awarded)
                    criterion_names.append(rag_grade.criterion_name)

        if not gt_scores:
            raise ValueError("No matching criteria found between ground truth and RAG grades.")

        return compute_metrics(gt_scores, rag_scores, criterion_names)

    def plot_score_comparison(
        self,
        result: EvaluationResult,
        title: str = "RAG vs Human Grades",
    ) -> bytes:
        """
        Generate a scatter plot of RAG scores vs human scores.
        Returns PNG bytes for Streamlit display.
        """
        import io

        df = result.per_criterion_df
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(title, fontsize=14, fontweight="bold")

        # --- Left: scatter plot ---
        ax = axes[0]
        colors = plt.cm.tab10(np.linspace(0, 1, len(df)))
        for i, row in df.iterrows():
            ax.scatter(row["human_mean"], row["rag_mean"], color=colors[i % len(colors)],
                       s=80, label=row["criterion"])
        # Perfect agreement line
        all_vals = list(df["human_mean"]) + list(df["rag_mean"])
        lim = (min(all_vals) - 0.5, max(all_vals) + 0.5)
        ax.plot(lim, lim, "k--", alpha=0.5, label="Perfect agreement")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Human Score (mean)")
        ax.set_ylabel("RAG Score (mean)")
        ax.set_title(
            f"κ={result.overall_kappa:.3f} — {interpret_kappa(result.overall_kappa)}"
        )
        ax.legend(fontsize=7, bbox_to_anchor=(1.0, 1.0))

        # --- Right: per-criterion MAE bar chart ---
        ax2 = axes[1]
        ax2.barh(df["criterion"], df["mae"], color=colors[: len(df)])
        ax2.set_xlabel("Mean Absolute Error (points)")
        ax2.set_title("Per-Criterion MAE")
        ax2.axvline(result.overall_mae, color="red", linestyle="--",
                    label=f"Overall MAE={result.overall_mae:.2f}")
        ax2.legend()

        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        return buf.getvalue()
