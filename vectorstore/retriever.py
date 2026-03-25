"""
RAG retriever with multi-query expansion and MMR re-ranking.
"""

from __future__ import annotations

import math
from typing import Optional

from openai import OpenAI

from config.settings import settings
from ingestion.embedder import OpenAIEmbedder
from vectorstore.chroma_store import GraderVectorStore, RetrievedChunk


# ── MMR (Maximal Marginal Relevance) ──────────────────────────────────────────

def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _mmr(
    query_embedding: list[float],
    candidates: list[RetrievedChunk],
    candidate_embeddings: dict[str, list[float]],
    k: int,
    lambda_: float = 0.7,  # 0=max diversity, 1=max relevance
) -> list[RetrievedChunk]:
    """Select k chunks using Maximal Marginal Relevance."""
    if len(candidates) <= k:
        return candidates

    selected: list[RetrievedChunk] = []
    remaining = list(candidates)

    while len(selected) < k and remaining:
        best_score = -math.inf
        best_chunk = None

        for chunk in remaining:
            relevance = _cosine(query_embedding, candidate_embeddings.get(chunk.chunk_id, []))
            if selected:
                max_sim = max(
                    _cosine(
                        candidate_embeddings.get(chunk.chunk_id, []),
                        candidate_embeddings.get(s.chunk_id, []),
                    )
                    for s in selected
                )
            else:
                max_sim = 0.0

            score = lambda_ * relevance - (1 - lambda_) * max_sim
            if score > best_score:
                best_score = score
                best_chunk = chunk

        if best_chunk:
            selected.append(best_chunk)
            remaining.remove(best_chunk)

    return selected


# ── Query expansion ───────────────────────────────────────────────────────────

_EXPAND_SYSTEM = (
    "You are a retrieval query rewriter for a statistics textbook RAG system. "
    "Given a grading criterion and a student's answer, return 3 search queries "
    "that would retrieve the most relevant textbook passages for grading. "
    "Output ONLY a JSON array of 3 strings."
)


def _expand_queries(
    client: OpenAI,
    criterion_description: str,
    student_answer: str,
    model: str,
) -> list[str]:
    prompt = (
        f"Criterion: {criterion_description}\n\n"
        f"Student answer (excerpt): {student_answer[:500]}\n\n"
        "Write 3 retrieval queries:"
    )
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _EXPAND_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.3,
            max_tokens=200,
        )
        import json
        data = json.loads(response.choices[0].message.content)
        # Handle both {"queries": [...]} and direct list
        if isinstance(data, list):
            return data[:3]
        for v in data.values():
            if isinstance(v, list):
                return v[:3]
    except Exception:
        pass
    # Fallback: use criterion description directly
    return [criterion_description]


# ── Public retriever ──────────────────────────────────────────────────────────

class GraderRetriever:
    """Multi-query RAG retriever with MMR for grading."""

    def __init__(
        self,
        store: Optional[GraderVectorStore] = None,
        embedder: Optional[OpenAIEmbedder] = None,
    ):
        self.store = store or GraderVectorStore()
        self.embedder = embedder or OpenAIEmbedder()
        self._client = OpenAI(api_key=settings.openai_api_key)

    def retrieve_for_grading(
        self,
        criterion_description: str,
        student_answer: str,
        chapter_hint: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve the most relevant textbook chunks for grading a criterion.

        1. Expand into 3 query variants
        2. Retrieve top-K*2 for each query (with optional chapter filter)
        3. Deduplicate by chunk_id
        4. Re-rank with MMR
        5. Return top_k results
        """
        k = top_k or settings.retrieval_top_k

        # Step 1: expand queries
        queries = _expand_queries(
            self._client,
            criterion_description,
            student_answer,
            # Use a cheaper model for query expansion
            "gpt-4o-mini",
        )

        # Step 2: embed all query variants
        candidate_map: dict[str, RetrievedChunk] = {}
        first_query_embedding: list[float] = []

        for i, q in enumerate(queries):
            qemb = self.embedder.embed_query(q)
            if i == 0:
                first_query_embedding = qemb

            # Fetch extra candidates for MMR to have room to select from
            fetch_n = k * 3

            # Without chapter filter
            results = self.store.query_textbook(qemb, n_results=fetch_n)
            for r in results:
                candidate_map[r.chunk_id] = r

            # With chapter filter (if provided) — boost relevant chapter
            if chapter_hint:
                chapter_results = self.store.query_textbook(
                    qemb, n_results=k, chapter_filter=chapter_hint
                )
                for r in chapter_results:
                    # Bias score upward for chapter-matched results
                    existing = candidate_map.get(r.chunk_id)
                    if existing:
                        # Update score with boost
                        candidate_map[r.chunk_id] = RetrievedChunk(
                            **{**existing.__dict__, "score": min(1.0, existing.score * 1.3)}
                        )
                    else:
                        candidate_map[r.chunk_id] = r

        candidates = sorted(candidate_map.values(), key=lambda x: -x.score)

        if not candidates:
            return []

        # Step 3: fetch embeddings for MMR (re-embed candidate texts)
        candidate_texts = [c.text for c in candidates[:k * 3]]
        candidate_embs_list = self.embedder.embed_texts(candidate_texts)
        candidate_embs = {
            c.chunk_id: emb
            for c, emb in zip(candidates[: k * 3], candidate_embs_list)
        }

        # Step 4: MMR
        return _mmr(first_query_embedding, candidates[: k * 3], candidate_embs, k=k)
