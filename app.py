"""
Statistics Grader AI — Streamlit entry point.
Run with: streamlit run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="Statistics Grader AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Lazy import (avoids failing if deps not installed yet) ────────────────────
try:
    from config.settings import settings
    from vectorstore.chroma_store import GraderVectorStore

    store = GraderVectorStore()
    stats = store.collection_stats()
    textbook_ready = stats["textbook_chunks"] > 0

except Exception as e:
    stats = {"textbook_chunks": 0, "rubric_chunks": 0}
    textbook_ready = False

# ── Layout ────────────────────────────────────────────────────────────────────
st.title("📊 Statistics Grader AI")
st.markdown(
    "AI-powered assignment grading for *The Statistical Sleuth* course.\n\n"
    "Use the sidebar to navigate between steps."
)

col1, col2, col3 = st.columns(3)

with col1:
    status = "✅ Ready" if textbook_ready else "❌ Not ingested"
    st.metric("Textbook", status, f"{stats['textbook_chunks']} chunks")

with col2:
    st.metric("Rubric Chunks", stats["rubric_chunks"])

with col3:
    try:
        from config.settings import settings
        st.metric("LLM Model", settings.chat_model)
    except Exception:
        st.metric("LLM Model", "Not configured")

st.divider()

st.markdown("""
### Getting Started

1. **Ingest Textbook** — Upload and parse *The Statistical Sleuth* PDF
2. **Manage Rubrics** — Upload grading rubrics for your assignments
3. **Grade Scripts** — Upload student submissions and get AI grades
4. **Evaluate** — Compare AI grades against your ground truth (already-graded papers)

Navigate using the sidebar pages.
""")

if not textbook_ready:
    st.warning(
        "Textbook not yet ingested. Go to **Ingest Textbook** to get started. "
        "This is a one-time step — results are cached."
    )
