"""
Page 3: Grade student scripts — supports two modes:
  • Rubric-based  — upload a rubric, then upload student scripts
  • Question-based — upload a questions sheet, then upload student answer sheets
"""

import json
import tempfile
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Grade Scripts", page_icon="✏️", layout="wide")
st.title("✏️ Grade Student Scripts")

RUBRICS_DIR = Path("data/rubrics")
OUTPUTS_DIR = Path("data/outputs")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
RUBRICS_JSON = RUBRICS_DIR / "rubrics_index.json"


def load_rubrics() -> dict:
    if RUBRICS_JSON.exists():
        return json.loads(RUBRICS_JSON.read_text())
    return {}


def _display_results(reports, assignment_name: str):
    import pandas as pd

    st.subheader("Results")

    summary = pd.DataFrame([
        {
            "Student": r.student_id,
            "Score": f"{r.total_score}/{r.max_total}",
            "Percentage": f"{r.percentage:.1f}%",
            "Grade": r.letter_grade,
        }
        for r in reports
    ])
    st.dataframe(summary, use_container_width=True)

    for report in reports:
        with st.expander(f"**{report.student_id}** — {report.letter_grade} ({report.percentage:.1f}%)"):
            st.markdown(f"**Overall Feedback:** {report.overall_feedback}")
            st.divider()
            for cg in report.criterion_grades:
                color = "green" if cg.score_awarded >= cg.max_points * 0.7 else \
                        "orange" if cg.score_awarded > 0 else "red"
                st.markdown(f"**{cg.criterion_name}**: :{color}[{cg.score_awarded}/{cg.max_points} pts]")
                st.write(cg.justification)
                if cg.textbook_reference:
                    st.caption(f"Textbook reference: {cg.textbook_reference}")
                if cg.misconceptions:
                    st.warning(f"Misconceptions: {'; '.join(cg.misconceptions)}")
                if cg.strengths:
                    st.info(f"Strengths: {'; '.join(cg.strengths)}")
                st.divider()

    csv = summary.to_csv(index=False)
    st.download_button(
        "Download Summary CSV",
        csv,
        file_name=f"{assignment_name.replace(' ', '_')}_grades.csv",
        mime="text/csv",
    )

    st.session_state["last_rag_grades"] = [r.to_dict() for r in reports]
    st.success("Grade reports saved to `data/outputs/`")


# ── Check textbook is ready ───────────────────────────────────────────────────
try:
    from vectorstore.chroma_store import GraderVectorStore
    store = GraderVectorStore()
    stats = store.collection_stats()
    textbook_ready = stats["textbook_chunks"] > 0
except Exception:
    textbook_ready = False

if not textbook_ready:
    st.error("Textbook not ingested yet. Go to **Ingest Textbook** first.")
    st.stop()

# ── Mode selector ─────────────────────────────────────────────────────────────
mode = st.radio(
    "Grading mode",
    ["Question-based (upload questions + answer sheets)", "Rubric-based (upload rubric + scripts)"],
    horizontal=True,
)
question_mode = mode.startswith("Question")

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# QUESTION-BASED MODE
# ══════════════════════════════════════════════════════════════════════════════
if question_mode:

    # Step 1 — Questions sheet
    st.subheader("1. Upload Questions Sheet")
    st.caption("Upload the exam/assignment questions file (PDF, DOCX, or TXT).")
    questions_file = st.file_uploader(
        "Questions sheet",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=False,
        key="questions_upload",
    )

    exam_paper = None

    if questions_file:
        suffix = Path(questions_file.name).suffix
        tmp_q = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp_q.write(questions_file.read())
        tmp_q.flush()

        with st.spinner("Extracting questions…"):
            try:
                from grading.question_parser import parse_questions
                exam_paper = parse_questions(tmp_q.name)
                st.success(
                    f"Extracted **{len(exam_paper.questions)} questions** "
                    f"from *{questions_file.name}* "
                    f"(total: {exam_paper.total_points:.0f} pts)"
                )
            except Exception as e:
                st.error(f"Failed to parse questions: {e}")

        if exam_paper:
            with st.expander("Preview extracted questions"):
                for q in exam_paper.questions:
                    pts = f"{q.max_points:.0f} pts" if q.max_points > 0 else "pts not specified"
                    st.markdown(f"**Q{q.question_num}** ({pts}): {q.question_text}")

    # Step 2 — Student answer sheets
    st.subheader("2. Upload Student Answer Sheets")
    uploaded_scripts = st.file_uploader(
        "Upload one or more student answer files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="answers_upload",
    )

    col1, col2 = st.columns(2)
    with col1:
        chapter_hint = st.number_input(
            "Chapter hint (optional — focuses retrieval on a specific chapter)",
            min_value=0, max_value=30, value=0,
        )
        chapter_hint = int(chapter_hint) if chapter_hint > 0 else None

    # Step 3 — Grade
    st.subheader("3. Grade")

    if not questions_file or exam_paper is None:
        st.info("Upload a questions sheet first.")
        st.stop()

    if not uploaded_scripts:
        st.info("Upload at least one student answer sheet to continue.")
        st.stop()

    st.write(f"{len(uploaded_scripts)} answer sheet(s) ready.")

    if st.button("Grade All Answer Sheets", type="primary"):
        from grading.script_parser import parse_script
        from grading.grader import RAGGrader

        grader = RAGGrader()
        all_reports = []
        overall_progress = st.progress(0, text="Starting…")

        for idx, uploaded_file in enumerate(uploaded_scripts):
            suffix = Path(uploaded_file.name).suffix
            tmp_s = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp_s.write(uploaded_file.read())
            tmp_s.flush()

            overall_progress.progress(
                int(idx / len(uploaded_scripts) * 100),
                text=f"Grading {uploaded_file.name}… ({idx + 1}/{len(uploaded_scripts)})",
            )
            crit_progress = st.progress(0, text="Segmenting answers…")

            with st.spinner(f"Grading {uploaded_file.name}"):
                # Parse without rubric — we'll segment by question inside grade_exam
                script = parse_script(tmp_s.name, rubric=None, segment=False)

                def crit_cb(done, total, _p=crit_progress):
                    _p.progress(int(done / total * 100), text=f"Question {done}/{total}")

                report = grader.grade_exam(
                    exam_paper=exam_paper,
                    script=script,
                    chapter_hint=chapter_hint,
                    progress_cb=crit_cb,
                )

            all_reports.append(report)
            report.save(OUTPUTS_DIR)
            crit_progress.empty()

        overall_progress.progress(100, text="Done!")
        _display_results(all_reports, exam_paper.exam_name)


# ══════════════════════════════════════════════════════════════════════════════
# RUBRIC-BASED MODE  (original behaviour)
# ══════════════════════════════════════════════════════════════════════════════
else:
    rubrics_index = load_rubrics()

    if not rubrics_index:
        st.error("No rubrics found. Go to **Manage Rubrics** to upload one first.")
        st.stop()

    st.subheader("1. Select Rubric")
    rubric_options = {v["assignment_name"]: k for k, v in rubrics_index.items()}
    selected_name = st.selectbox("Rubric", list(rubric_options.keys()))
    selected_id = rubric_options[selected_name]
    rubric_data = rubrics_index[selected_id]

    with st.expander("View rubric criteria"):
        for c in rubric_data.get("criteria", []):
            st.markdown(f"- **{c['name']}** ({c['max_points']} pts): {c['description'][:150]}")

    st.subheader("2. Upload Student Scripts")
    uploaded_scripts = st.file_uploader(
        "Upload one or more student submission files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        chapter_hint = st.number_input(
            "Chapter hint (optional)",
            min_value=0, max_value=30, value=0,
        )
        chapter_hint = int(chapter_hint) if chapter_hint > 0 else None
    with col2:
        segment_answers = st.checkbox("Auto-segment answers by criterion", value=True)

    st.subheader("3. Grade")

    if not uploaded_scripts:
        st.info("Upload at least one script to continue.")
        st.stop()

    st.write(f"{len(uploaded_scripts)} script(s) ready to grade.")

    if st.button("Grade All Scripts", type="primary"):
        from grading.rubric_parser import Rubric
        from grading.script_parser import parse_script
        from grading.grader import RAGGrader

        rubric = Rubric.from_dict(rubric_data)
        grader = RAGGrader()
        all_reports = []
        overall_progress = st.progress(0, text="Starting…")

        for idx, uploaded_file in enumerate(uploaded_scripts):
            suffix = Path(uploaded_file.name).suffix
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(uploaded_file.read())
            tmp.flush()

            overall_progress.progress(
                int(idx / len(uploaded_scripts) * 100),
                text=f"Grading {uploaded_file.name}… ({idx + 1}/{len(uploaded_scripts)})",
            )
            crit_progress = st.progress(0, text="Parsing script…")

            with st.spinner(f"Grading {uploaded_file.name}"):
                script = parse_script(tmp.name, rubric=rubric, segment=segment_answers)

                def crit_cb(done, total, _p=crit_progress):
                    _p.progress(int(done / total * 100), text=f"Criterion {done}/{total}")

                report = grader.grade_submission(
                    script, rubric, chapter_hint=chapter_hint, progress_cb=crit_cb
                )

            all_reports.append(report)
            report.save(OUTPUTS_DIR)
            crit_progress.empty()

        overall_progress.progress(100, text="All scripts graded!")
        _display_results(all_reports, selected_name)


