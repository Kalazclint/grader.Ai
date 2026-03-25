"""
CLI script for batch grading a folder of student scripts.
Usage:
    python scripts/batch_grade.py \\
        --rubric data/rubrics/hw3_rubric.pdf \\
        --scripts data/scripts/hw3/ \\
        --output data/outputs/hw3_grades/ \\
        --chapter 3
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Batch grade student scripts.")
    parser.add_argument("--rubric", required=True, help="Path to rubric file.")
    parser.add_argument("--scripts", required=True, help="Folder containing student scripts.")
    parser.add_argument("--output", default="data/outputs", help="Output folder for grade reports.")
    parser.add_argument("--chapter", type=int, default=0, help="Chapter hint for retrieval (0=none).")
    parser.add_argument("--no-segment", action="store_true", help="Disable answer segmentation.")
    args = parser.parse_args()

    rubric_path = Path(args.rubric)
    scripts_dir = Path(args.scripts)
    output_dir = Path(args.output)

    if not rubric_path.exists():
        print(f"ERROR: Rubric not found: {rubric_path}")
        sys.exit(1)
    if not scripts_dir.exists():
        print(f"ERROR: Scripts directory not found: {scripts_dir}")
        sys.exit(1)

    from grading.rubric_parser import parse_rubric
    from grading.script_parser import parse_script
    from grading.grader import RAGGrader
    from tqdm import tqdm

    print(f"Parsing rubric: {rubric_path}")
    rubric = parse_rubric(rubric_path)
    print(f"Rubric: {rubric.assignment_name} | {len(rubric.criteria)} criteria | {rubric.total_points} pts")

    script_files = sorted(
        list(scripts_dir.glob("*.pdf"))
        + list(scripts_dir.glob("*.docx"))
        + list(scripts_dir.glob("*.txt"))
    )
    if not script_files:
        print("No script files found.")
        sys.exit(0)

    print(f"Found {len(script_files)} scripts.")
    grader = RAGGrader()
    chapter_hint = args.chapter if args.chapter > 0 else None
    output_dir.mkdir(parents=True, exist_ok=True)

    results_summary = []

    for script_path in tqdm(script_files, desc="Grading"):
        try:
            script = parse_script(
                script_path,
                rubric=rubric,
                segment=not args.no_segment,
            )
            report = grader.grade_submission(script, rubric, chapter_hint=chapter_hint)
            saved = report.save(output_dir)
            results_summary.append({
                "student_id": report.student_id,
                "file": script_path.name,
                "score": f"{report.total_score}/{report.max_total}",
                "percentage": f"{report.percentage:.1f}%",
                "grade": report.letter_grade,
            })
            print(f"  {script_path.name}: {report.letter_grade} ({report.percentage:.1f}%)")
        except Exception as e:
            print(f"  ERROR grading {script_path.name}: {e}")

    # Save summary CSV
    import csv
    summary_path = output_dir / "summary.csv"
    with open(summary_path, "w", newline="") as f:
        if results_summary:
            writer = csv.DictWriter(f, fieldnames=results_summary[0].keys())
            writer.writeheader()
            writer.writerows(results_summary)

    print(f"\nDone. Graded {len(results_summary)}/{len(script_files)} scripts.")
    print(f"Reports saved to: {output_dir}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
