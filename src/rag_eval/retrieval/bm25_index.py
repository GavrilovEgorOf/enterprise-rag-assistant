from __future__ import annotations

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from rag_eval.models import Chunk, RetrievedChunk


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in re.findall(r"\w+", text) if len(t) > 1]


class BM25Index:
    """In-memory BM25 index with JSON persistence."""

    def __init__(self, persist_path: Path) -> None:
        self._persist_path = persist_path
        self._chunks: dict[str, Chunk] = {}
        self._bm25: BM25Okapi | None = None
        self._ids: list[str] = []
        self._load()

    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.id] = chunk
        self._rebuild()
        self._save()

    def delete_document(self, document_id: str) -> int:
        to_remove = [cid for cid, c in self._chunks.items() if c.document_id == document_id]
        for cid in to_remove:
            del self._chunks[cid]
        if to_remove:
            self._rebuild()
            self._save()
        return len(to_remove)

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievedChunk]:
        if not self._bm25 or not self._ids:
            return []

        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self._ids, scores, strict=True), key=lambda x: x[1], reverse=True)
        top = ranked[:top_k]

        if not top:
            return []

        min_score = min(s for _, s in top)
        max_score = max(s for _, s in top)
        span = max_score - min_score

        results: list[RetrievedChunk] = []
        for chunk_id, score in top:
            chunk = self._chunks[chunk_id]
            if span > 0:
                normalized = (float(score) - min_score) / span
            else:
                normalized = 1.0
            results.append(RetrievedChunk(chunk=chunk, score=normalized))
        return results

    def _rebuild(self) -> None:
        self._ids = list(self._chunks.keys())
        corpus = [_tokenize(self._chunks[cid].text) for cid in self._ids]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def _save(self) -> None:
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": [c.model_dump() for c in self._chunks.values()],
        }
        self._persist_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _load(self) -> None:
        if not self._persist_path.exists():
            return
        raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
        self._chunks = {c["id"]: Chunk.model_validate(c) for c in raw.get("chunks", [])}
        self._rebuild()
