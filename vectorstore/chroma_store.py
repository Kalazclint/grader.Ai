"""
ChromaDB wrapper — manages textbook and rubric vector collections.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from config.settings import settings
from ingestion.chunker import TextChunk


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float          # cosine similarity (higher = more relevant)
    source: str
    page_start: int
    page_end: int
    chapter: int
    section_title: str
    chunk_type: str


class GraderVectorStore:
    """Persistent ChromaDB store for textbook and rubric chunks."""

    def __init__(self, persist_dir: Optional[str] = None):
        persist_dir = persist_dir or settings.chroma_persist_dir
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._textbook_col = self._client.get_or_create_collection(
            name=settings.textbook_collection,
            metadata={"hnsw:space": "cosine"},
        )
        self._rubric_col = self._client.get_or_create_collection(
            name=settings.rubric_collection,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Upsert ────────────────────────────────────────────────────────────────

    def upsert_textbook_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: dict[str, list[float]],
    ) -> int:
        """
        Store textbook chunks with their embeddings.
        Returns the number of chunks upserted.
        """
        valid = [(c, embeddings[c.chunk_id]) for c in chunks if c.chunk_id in embeddings]
        if not valid:
            return 0

        ids = [c.chunk_id for c, _ in valid]
        docs = [c.text for c, _ in valid]
        embs = [e for _, e in valid]
        metas = [c.to_chroma_dict() for c, _ in valid]

        # ChromaDB upsert in batches of 500 (API limit)
        batch_size = 500
        for i in range(0, len(ids), batch_size):
            self._textbook_col.upsert(
                ids=ids[i : i + batch_size],
                documents=docs[i : i + batch_size],
                embeddings=embs[i : i + batch_size],
                metadatas=metas[i : i + batch_size],
            )
        return len(valid)

    def upsert_rubric_chunks(
        self,
        rubric_id: str,
        chunks: list[TextChunk],
        embeddings: dict[str, list[float]],
    ) -> int:
        valid = [(c, embeddings[c.chunk_id]) for c in chunks if c.chunk_id in embeddings]
        if not valid:
            return 0

        ids = [c.chunk_id for c, _ in valid]
        docs = [c.text for c, _ in valid]
        embs = [e for _, e in valid]
        metas = [{**c.to_chroma_dict(), "rubric_id": rubric_id} for c, _ in valid]

        self._rubric_col.upsert(ids=ids, documents=docs, embeddings=embs, metadatas=metas)
        return len(valid)

    # ── Query ─────────────────────────────────────────────────────────────────

    def query_textbook(
        self,
        query_embedding: list[float],
        n_results: int = 10,
        chapter_filter: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        where = {"chapter": {"$eq": chapter_filter}} if chapter_filter else None
        kwargs: dict = dict(
            query_embeddings=[query_embedding],
            n_results=min(n_results, self._textbook_col.count() or 1),
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where

        results = self._textbook_col.query(**kwargs)
        return self._parse_results(results)

    def query_rubric(
        self,
        rubric_id: str,
        query_embedding: list[float],
        n_results: int = 5,
    ) -> list[RetrievedChunk]:
        where = {"rubric_id": {"$eq": rubric_id}}
        count = self._rubric_col.count()
        if count == 0:
            return []
        results = self._rubric_col.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, count),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return self._parse_results(results)

    # ── Stats / management ────────────────────────────────────────────────────

    def collection_stats(self) -> dict:
        return {
            "textbook_chunks": self._textbook_col.count(),
            "rubric_chunks": self._rubric_col.count(),
        }

    def delete_textbook_collection(self) -> None:
        self._client.delete_collection(settings.textbook_collection)
        self._textbook_col = self._client.get_or_create_collection(
            name=settings.textbook_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def delete_rubric(self, rubric_id: str) -> None:
        """Delete all chunks belonging to a rubric."""
        results = self._rubric_col.get(where={"rubric_id": {"$eq": rubric_id}})
        if results["ids"]:
            self._rubric_col.delete(ids=results["ids"])

    def list_rubric_ids(self) -> list[str]:
        results = self._rubric_col.get(include=["metadatas"])
        seen: set[str] = set()
        for meta in results.get("metadatas") or []:
            rid = meta.get("rubric_id", "")
            if rid:
                seen.add(rid)
        return sorted(seen)

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_results(results: dict) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            # ChromaDB cosine distance → similarity
            score = 1.0 - dist
            chunks.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=doc,
                    score=score,
                    source=meta.get("source", ""),
                    page_start=meta.get("page_start", 0),
                    page_end=meta.get("page_end", 0),
                    chapter=meta.get("chapter", 0),
                    section_title=meta.get("section_title", ""),
                    chunk_type=meta.get("chunk_type", "body"),
                )
            )
        return chunks
