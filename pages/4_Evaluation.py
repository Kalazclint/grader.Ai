"""
Page 4: Evaluate RAG grades against human ground truth.
"""

import json
import tempfile
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Evaluation", page_icon="📈", layout="wide")
st.title("📈 Evaluate Grading Performance")
st.markdown(
    "Compare RAG-generated grades against pre-graded human reference papers "
    "to measure system quality."
)

GROUND_TRUTH_DIR = Path("data/ground_truth")
GROUND_TRUTH_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR = Path("data/outputs")

# ── Load ground truth ─────────────────────────────────────────────────────────
st.subheader("1. Load Ground Truth Grades")

gt_source = st.radio(
    "Ground truth source",
    ["Upload JSON files", "Use `data/ground_truth/` folder"],
    horizontal=True,
)

ground_truth_reports = []

if gt_source == "Upload JSON files":
    uploaded_gt = st.file_uploader(
        "Upload ground truth JSON grade reports",
        type=["json"],
        accept_multiple_files=True,
    )
    if uploaded_gt:
        from grading.grader import GradeReport
        for f in uploaded_gt:
            try:
                data = json.loads(f.read())
                ground_truth_reports.append(GradeReport.from_dict(data))
            except Exception as e:
                st.warning(f"Could not load {f.name}: {e}")
        if ground_truth_reports:
            st.success(f"Loaded {len(ground_truth_reports)} ground truth report(s).")
else:
    from evaluation.evaluator import GradeEvaluator
    evaluator = GradeEvaluator()
    try:
        ground_truth_reports = evaluator.load_ground_truth(GROUND_TRUTH_DIR)
        if ground_truth_reports:
            st.success(f"Loaded {len(ground_truth_reports)} reports from `data/ground_truth/`.")
        else:
            st.info("No JSON files found in `data/ground_truth/`. Upload ground truth reports there.")
    except Exception as e:
        st.error(f"Error loading ground truth: {e}")

# ── Load RAG grades ───────────────────────────────────────────────────────────
st.subheader("2. Load RAG Grades to Evaluate")

rag_source = st.radio(
    "RAG grades source",
    ["From last grading session", "Upload JSON files", "Use `data/outputs/` folder"],
    horizontal=True,
)

rag_reports = []

if rag_source == "From last grading session":
    if "last_rag_grades" in st.session_state:
        from grading.grader import GradeReport
        rag_reports = [GradeReport.from_dict(d) for d in st.session_state["last_rag_grades"]]
        st.success(f"{len(rag_reports)} RAG report(s) from last session.")
    else:
        st.info("No grading session found. Run grading on Page 3 first, or upload files.")

elif rag_source == "Upload JSON files":
    uploaded_rag = st.file_uploader(
        "Upload RAG grade JSON files",
        type=["json"],
        accept_multiple_files=True,
        key="rag_uploader",
    )
    if uploaded_rag:
        from grading.grader import GradeReport
        for f in uploaded_rag:
            try:
                data = json.loads(f.read())
                rag_reports.append(GradeReport.from_dict(data))
            except Exception as e:
                st.warning(f"Could not load {f.name}: {e}")
        if rag_reports:
            st.success(f"Loaded {len(rag_reports)} RAG report(s).")

else:
    from evaluation.evaluator import GradeEvaluator
    evaluator = GradeEvaluator()
    try:
        rag_reports = evaluator.load_ground_truth(OUTPUTS_DIR)
        if rag_reports:
            st.success(f"Loaded {len(rag_reports)} RAG reports from `data/outputs/`.")
        else:
            st.info("No JSON files in `data/outputs/`.")
    except Exception as e:
        st.error(f"Error loading RAG grades: {e}")

# ── Run evaluation ────────────────────────────────────────────────────────────
st.subheader("3. Run Evaluation")

if not ground_truth_reports or not rag_reports:
    st.info("Load both ground truth and RAG grades to evaluate.")
    st.stop()

st.write(f"Ground truth: {len(ground_truth_reports)} students | RAG grades: {len(rag_reports)} students")

if st.button("Run Evaluation", type="primary"):
    from evaluation.evaluator import GradeEvaluator
    from evaluation.metrics import interpret_kappa

    evaluator = GradeEvaluator()
    with st.spinner("Computing metrics..."):
        try:
            result = evaluator.evaluate(ground_truth_reports, rag_reports)
        except ValueError as e:
            st.error(str(e))
            st.stop()

    # ── Summary metrics ────────────────────────────────────────────────────────
    st.subheader("Results")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Cohen's Kappa (linear)",
            f"{result.overall_kappa:.3f}",
            help=interpret_kappa(result.overall_kappa),
        )
        st.caption(interpret_kappa(result.overall_kappa))
    with col2:
        st.metric("RMSE", f"{result.overall_rmse:.3f} pts")
    with col3:
        st.metric("MAE", f"{result.overall_mae:.3f} pts")
    with col4:
        st.metric("Pearson r", f"{result.overall_pearson_r:.3f}", f"p={result.overall_pearson_p:.4f}")

    col5, col6, col7 = st.columns(3)
    with col5:
        st.metric("Agreement within 1pt", f"{result.agreement_within_1pt*100:.1f}%")
    with col6:
        st.metric("Agreement within 2pt", f"{result.agreement_within_2pt*100:.1f}%")
    with col7:
        bias_label = "RAG grades higher" if result.score_bias > 0 else "RAG grades lower"
        st.metric("Score Bias", f"{result.score_bias:+.3f} pts", bias_label)

    # Per-criterion table
    st.subheader("Per-Criterion Breakdown")
    st.dataframe(result.per_criterion_df, use_container_width=True)

    # Plot
    st.subheader("Visualisation")
    with st.spinner("Generating plots..."):
        img_bytes = evaluator.plot_score_comparison(result)
    st.image(img_bytes, use_column_width=True)

    # Download evaluation report
    eval_summary = {
        "n_submissions": result.n_submissions,
        "n_criteria_compared": result.n_criteria_compared,
        "overall_kappa": result.overall_kappa,
        "kappa_interpretation": interpret_kappa(result.overall_kappa),
        "overall_rmse": result.overall_rmse,
        "overall_mae": result.overall_mae,
        "overall_pearson_r": result.overall_pearson_r,
        "overall_pearson_p": result.overall_pearson_p,
        "agreement_within_1pt": result.agreement_within_1pt,
        "agreement_within_2pt": result.agreement_within_2pt,
        "score_bias": result.score_bias,
    }
    st.download_button(
        "Download Evaluation Summary (JSON)",
        json.dumps(eval_summary, indent=2),
        file_name="evaluation_summary.json",
        mime="application/json",
    )
