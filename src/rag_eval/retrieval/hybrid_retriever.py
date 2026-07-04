from __future__ import annotations

from rag_eval.models import RetrievedChunk
from rag_eval.retrieval.bm25_index import BM25Index
from rag_eval.retrieval.embedder import Embedder
from rag_eval.retrieval.vector_store import VectorStore


class HybridRetriever:
    """Combines dense (embedding) and sparse (BM25) retrieval with score fusion."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        *,
        alpha: float = 0.5,
        default_top_k: int = 5,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._alpha = alpha
        self._default_top_k = default_top_k

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        k = top_k or self._default_top_k
        pool_size = min(k * 3, 30)

        embedding = self._embedder.embed_query(query)
        dense = self._vector_store.query(embedding, top_k=pool_size, document_id=document_id)
        sparse = self._bm25_index.search(query, top_k=pool_size)

        return _fuse_results(dense, sparse, alpha=self._alpha, top_k=k)


def _fuse_results(
    dense: list[RetrievedChunk],
    sparse: list[RetrievedChunk],
    *,
    alpha: float,
    top_k: int,
) -> list[RetrievedChunk]:
    scores: dict[str, float] = {}
    chunks: dict[str, RetrievedChunk] = {}

    for rank, item in enumerate(dense):
        rrf = 1.0 / (60 + rank + 1)
        scores[item.chunk.id] = scores.get(item.chunk.id, 0.0) + alpha * (item.score + rrf)
        chunks[item.chunk.id] = item

    for rank, item in enumerate(sparse):
        rrf = 1.0 / (60 + rank + 1)
        scores[item.chunk.id] = scores.get(item.chunk.id, 0.0) + (1 - alpha) * (item.score + rrf)
        chunks[item.chunk.id] = item

    ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]
    return [
        RetrievedChunk(chunk=chunks[cid].chunk, score=scores[cid])
        for cid in ranked_ids
    ]
