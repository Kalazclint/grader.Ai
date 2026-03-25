"""
Page 1: Ingest the textbook PDF into the vector store.
"""

import tempfile
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Ingest Textbook", page_icon="📖", layout="wide")
st.title("📖 Ingest Textbook")
st.markdown(
    "Parse *The Statistical Sleuth* PDF into chunks and store embeddings. "
    "This is a one-time step — results are cached."
)

# ── Check existing state ──────────────────────────────────────────────────────
try:
    from vectorstore.chroma_store import GraderVectorStore
    store = GraderVectorStore()
    stats = store.collection_stats()
    existing_chunks = stats["textbook_chunks"]
except Exception as e:
    store = None
    existing_chunks = 0
    st.error(f"Could not connect to vector store: {e}")

if existing_chunks > 0:
    st.success(f"Textbook already ingested: **{existing_chunks} chunks** in vector store.")
    if not st.checkbox("Re-ingest (replaces existing data)"):
        st.stop()

# ── Upload / path selection ───────────────────────────────────────────────────
st.subheader("1. Select PDF")

default_path = Path("data/textbook/statistical_sleuth.pdf")
use_default = default_path.exists()

tab_default, tab_upload = st.tabs(
    ["Use bundled textbook" if use_default else "Default (not found)", "Upload PDF"]
)

pdf_path: Path | None = None

with tab_default:
    if use_default:
        st.info(f"Found: `{default_path}` ({default_path.stat().st_size / 1e6:.1f} MB)")
        if st.button("Use this file"):
            pdf_path = default_path
            st.session_state["selected_pdf"] = str(pdf_path)
    else:
        st.warning("Default textbook not found at `data/textbook/statistical_sleuth.pdf`.")

with tab_upload:
    uploaded = st.file_uploader("Upload PDF", type=["pdf"])
    if uploaded:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        tmp.write(uploaded.read())
        tmp.flush()
        pdf_path = Path(tmp.name)
        st.session_state["selected_pdf"] = str(pdf_path)

if "selected_pdf" in st.session_state and not pdf_path:
    pdf_path = Path(st.session_state["selected_pdf"])

# ── Parser & settings ─────────────────────────────────────────────────────────
st.subheader("2. Parser Settings")

col1, col2 = st.columns(2)
with col1:
    parser_choice = st.radio(
        "Parser",
        ["PyMuPDF (fast, recommended)", "Docling (accurate, slow — 45-90 min)"],
        index=0,
    )
    parser = "pymupdf" if "PyMuPDF" in parser_choice else "docling"

with col2:
    from config.settings import settings
    chunk_size = st.number_input("Chunk size (tokens)", 400, 2000, settings.chunk_size, 50)
    chunk_overlap = st.number_input("Chunk overlap (tokens)", 50, 400, settings.chunk_overlap, 25)

# ── Run ingestion ─────────────────────────────────────────────────────────────
st.subheader("3. Run Ingestion")

if pdf_path and pdf_path.exists():
    st.info(f"Ready to ingest: `{pdf_path.name}`")

    if st.button("Start Ingestion", type="primary"):
        from ingestion.pdf_parser import parse_pdf
        from ingestion.chunker import chunk_document
        from ingestion.embedder import OpenAIEmbedder

        progress_bar = st.progress(0, text="Parsing PDF...")
        status_text = st.empty()

        # Parse
        def parse_cb(current, total):
            pct = int(current / total * 40)
            progress_bar.progress(pct, text=f"Parsing page {current}/{total}...")

        with st.spinner("Parsing PDF..."):
            doc = parse_pdf(pdf_path, parser=parser, progress_cb=parse_cb)

        status_text.write(f"Parsed {doc.total_pages} pages.")
        progress_bar.progress(40, text="Chunking...")

        # Chunk
        chunks = chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        status_text.write(f"Created {len(chunks)} chunks.")
        progress_bar.progress(50, text="Embedding chunks (this may take a few minutes)...")

        # Embed
        embedder = OpenAIEmbedder()

        def embed_cb(done, total):
            pct = 50 + int(done / total * 40)
            progress_bar.progress(pct, text=f"Embedding {done}/{total} chunks...")

        embeddings = embedder.embed_chunks(chunks, progress_cb=embed_cb)
        progress_bar.progress(90, text="Storing in ChromaDB...")

        # Store
        if existing_chunks > 0:
            store.delete_textbook_collection()
        n = store.upsert_textbook_chunks(chunks, embeddings)

        progress_bar.progress(100, text="Done!")
        st.success(f"Ingested **{n} chunks** from {doc.total_pages} pages into the vector store.")

        # Show sample chunks
        st.subheader("Sample chunks")
        for c in chunks[:3]:
            with st.expander(f"Chapter {c.chapter} | {c.section_title or 'No section'} | {c.chunk_type}"):
                st.write(c.text[:400] + "...")
else:
    st.warning("Select or upload a PDF to continue.")
