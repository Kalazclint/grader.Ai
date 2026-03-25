"""
CLI script for one-time textbook ingestion.
Usage:
    python scripts/ingest_textbook.py
    python scripts/ingest_textbook.py --pdf path/to/textbook.pdf --parser pymupdf
    python scripts/ingest_textbook.py --force-reingest
"""

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="Ingest the Statistical Sleuth textbook into ChromaDB.")
    parser.add_argument(
        "--pdf",
        default="data/textbook/statistical_sleuth.pdf",
        help="Path to the textbook PDF.",
    )
    parser.add_argument(
        "--parser",
        choices=["auto", "pymupdf", "docling"],
        default="auto",
        help="PDF parser to use.",
    )
    parser.add_argument(
        "--force-reingest",
        action="store_true",
        help="Delete existing collection and re-ingest.",
    )
    args = parser.parse_args()

    from config.settings import settings
    from ingestion.pdf_parser import parse_pdf
    from ingestion.chunker import chunk_document
    from ingestion.embedder import OpenAIEmbedder
    from vectorstore.chroma_store import GraderVectorStore

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"ERROR: PDF not found: {pdf_path}")
        sys.exit(1)

    store = GraderVectorStore()
    stats = store.collection_stats()

    if stats["textbook_chunks"] > 0 and not args.force_reingest:
        print(f"Textbook already ingested ({stats['textbook_chunks']} chunks). Use --force-reingest to redo.")
        sys.exit(0)

    if args.force_reingest and stats["textbook_chunks"] > 0:
        print("Deleting existing textbook collection...")
        store.delete_textbook_collection()

    print(f"Parsing {pdf_path} with {args.parser}...")
    pbar_parse = tqdm(total=100, desc="Parsing", unit="%")

    def parse_cb(current, total):
        pct = int(current / total * 100)
        pbar_parse.n = pct
        pbar_parse.refresh()

    doc = parse_pdf(pdf_path, parser=args.parser, progress_cb=parse_cb)
    pbar_parse.close()
    print(f"Parsed {doc.total_pages} pages.")

    print("Chunking...")
    chunks = chunk_document(doc, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    print(f"Created {len(chunks)} chunks.")

    print("Embedding (using cache if available)...")
    embedder = OpenAIEmbedder()
    pbar_embed = tqdm(total=len(chunks), desc="Embedding", unit="chunk")

    def embed_cb(done, total):
        pbar_embed.n = done
        pbar_embed.refresh()

    embeddings = embedder.embed_chunks(chunks, progress_cb=embed_cb)
    pbar_embed.close()

    print("Storing in ChromaDB...")
    n = store.upsert_textbook_chunks(chunks, embeddings)
    print(f"Done! Ingested {n} chunks.")

    final_stats = store.collection_stats()
    print(f"Vector store now has {final_stats['textbook_chunks']} textbook chunks.")


if __name__ == "__main__":
    main()
