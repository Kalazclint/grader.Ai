"""
Page 2: Upload and manage grading rubrics.
"""

import json
import tempfile
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Manage Rubrics", page_icon="📋", layout="wide")
st.title("📋 Manage Rubrics")
st.markdown("Upload grading rubrics (PDF, DOCX, or TXT). The AI will extract and normalise criteria.")

RUBRICS_DIR = Path("data/rubrics")
RUBRICS_DIR.mkdir(parents=True, exist_ok=True)
RUBRICS_JSON = RUBRICS_DIR / "rubrics_index.json"


def load_rubrics_index() -> dict:
    if RUBRICS_JSON.exists():
        return json.loads(RUBRICS_JSON.read_text())
    return {}


def save_rubrics_index(index: dict):
    RUBRICS_JSON.write_text(json.dumps(index, indent=2))


rubrics_index = load_rubrics_index()

# ── Upload new rubric ─────────────────────────────────────────────────────────
st.subheader("Upload New Rubric")

uploaded = st.file_uploader("Select rubric file", type=["pdf", "docx", "txt", "md"])
rubric_label = st.text_input("Rubric label (optional — defaults to filename)")

if uploaded and st.button("Parse Rubric", type="primary"):
    suffix = Path(uploaded.name).suffix
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded.read())
    tmp.flush()

    with st.spinner("Extracting criteria with GPT..."):
        from grading.rubric_parser import parse_rubric
        rubric = parse_rubric(tmp.name)

    label = rubric_label.strip() or uploaded.name
    rubric.assignment_name = label or rubric.assignment_name

    # Save to index
    rubrics_index[rubric.rubric_id] = rubric.to_dict()
    save_rubrics_index(rubrics_index)

    st.success(f"Parsed rubric: **{rubric.assignment_name}** with {len(rubric.criteria)} criteria, {rubric.total_points} total points.")

    # Display parsed criteria
    st.subheader("Parsed Criteria")
    for c in rubric.criteria:
        with st.expander(f"{c.name} ({c.max_points} pts)"):
            st.write(c.description)
            st.caption(f"Partial credit: {c.partial_credit}")

# ── Existing rubrics ──────────────────────────────────────────────────────────
st.divider()
st.subheader("Stored Rubrics")

if not rubrics_index:
    st.info("No rubrics uploaded yet.")
else:
    for rid, rdata in rubrics_index.items():
        with st.expander(f"**{rdata['assignment_name']}** — {rdata['total_points']} pts | ID: `{rid[:8]}`"):
            criteria_data = rdata.get("criteria", [])
            for c in criteria_data:
                st.markdown(f"**{c['name']}** ({c['max_points']} pts)")
                st.caption(c["description"][:200])

            col1, col2 = st.columns([3, 1])
            with col1:
                new_name = st.text_input("Rename", value=rdata["assignment_name"], key=f"name_{rid}")
                if new_name != rdata["assignment_name"]:
                    rubrics_index[rid]["assignment_name"] = new_name
                    save_rubrics_index(rubrics_index)
                    st.success("Renamed.")
            with col2:
                if st.button("Delete", key=f"del_{rid}"):
                    del rubrics_index[rid]
                    save_rubrics_index(rubrics_index)
                    st.rerun()
