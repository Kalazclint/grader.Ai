"""
OpenAI embedder with batching, retry logic, and disk caching.
Re-ingesting the textbook costs ~$1.50 — cache prevents repeat costs.
"""

from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path
from typing import Optional

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings
from ingestion.chunker import TextChunk


# ── Cached embedding store ────────────────────────────────────────────────────

def _load_cache(cache_path: Path) -> dict[str, list[float]]:
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    return {}


def _save_cache(cache: dict[str, list[float]], cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(cache, f)


def _cache_key(text: str, model: str) -> str:
    return hashlib.sha256(f"{model}:{text}".encode()).hexdigest()


# ── OpenAI calls ──────────────────────────────────────────────────────────────

@retry(wait=wait_exponential(min=1, max=60), stop=stop_after_attempt(5))
def _embed_batch(
    client: OpenAI,
    texts: list[str],
    model: str,
) -> list[list[float]]:
    response = client.embeddings.create(input=texts, model=model)
    return [item.embedding for item in response.data]


# ── Public API ────────────────────────────────────────────────────────────────

class OpenAIEmbedder:
    """Embed text chunks using OpenAI's embedding API with caching."""

    def __init__(
        self,
        model: Optional[str] = None,
        cache_path: Optional[Path] = None,
        batch_size: Optional[int] = None,
    ):
        self.model = model or settings.embedding_model
        self.cache_path = cache_path or settings.embedding_cache_path
        self.batch_size = batch_size or settings.max_embedding_batch
        self.client = OpenAI(api_key=settings.openai_api_key)
        self._cache: dict[str, list[float]] = _load_cache(self.cache_path)

    def embed_chunks(
        self,
        chunks: list[TextChunk],
        progress_cb=None,
    ) -> dict[str, list[float]]:
        """
        Embed all chunks, returning {chunk_id: embedding}.
        Uses cache to skip already-embedded chunks.
        """
        # Separate cached vs uncached
        to_embed: list[tuple[str, str]] = []  # (chunk_id, text)
        result: dict[str, list[float]] = {}

        for chunk in chunks:
            ck = _cache_key(chunk.text, self.model)
            if ck in self._cache:
                result[chunk.chunk_id] = self._cache[ck]
            else:
                to_embed.append((chunk.chunk_id, chunk.text))

        total_batches = (len(to_embed) + self.batch_size - 1) // self.batch_size

        for batch_idx in range(0, len(to_embed), self.batch_size):
            batch = to_embed[batch_idx : batch_idx + self.batch_size]
            ids, texts = zip(*batch) if batch else ([], [])

            # Prefix for asymmetric retrieval (passage side)
            prefixed = [f"passage: {t}" for t in texts]
            embeddings = _embed_batch(self.client, list(prefixed), self.model)

            for cid, text, emb in zip(ids, texts, embeddings):
                ck = _cache_key(text, self.model)
                self._cache[ck] = emb
                result[cid] = emb

            if progress_cb:
                done = min(batch_idx + self.batch_size, len(to_embed))
                progress_cb(done, len(to_embed))

        # Persist updated cache
        if to_embed:
            _save_cache(self._cache, self.cache_path)

        return result

    @retry(wait=wait_exponential(min=1, max=60), stop=stop_after_attempt(5))
    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string (query-side prefix)."""
        response = self.client.embeddings.create(
            input=[f"query: {query}"],
            model=self.model,
        )
        return response.data[0].embedding

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of arbitrary texts (no caching)."""
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            prefixed = [f"query: {t}" for t in batch]
            embs = _embed_batch(self.client, prefixed, self.model)
            all_embeddings.extend(embs)
        return all_embeddings
