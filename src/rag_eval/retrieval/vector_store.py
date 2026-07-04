from __future__ import annotations

import chromadb
from chromadb.config import Settings as ChromaSettings

from rag_eval.models import Chunk, RetrievedChunk


class VectorStore:
    COLLECTION_NAME = "rag_chunks"

    def __init__(self, persist_dir: str) -> None:
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self._collection.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "document_id": c.document_id,
                    "chunk_index": c.chunk_index,
                    **{k: str(v) for k, v in c.metadata.items()},
                }
                for c in chunks
            ],
        )

    def query(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        where = {"document_id": document_id} if document_id else None
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        retrieved: list[RetrievedChunk] = []
        ids = result["ids"][0] if result["ids"] else []
        docs = result["documents"][0] if result["documents"] else []
        metas = result["metadatas"][0] if result["metadatas"] else []
        distances = result["distances"][0] if result["distances"] else []

        for chunk_id, text, meta, distance in zip(ids, docs, metas, distances, strict=True):
            meta = meta or {}
            chunk = Chunk(
                id=chunk_id,
                document_id=str(meta.get("document_id", "")),
                text=text or "",
                chunk_index=int(meta.get("chunk_index", 0)),
            )
            # Chroma cosine distance: 0 = identical; convert to similarity score
            score = 1.0 - float(distance)
            retrieved.append(RetrievedChunk(chunk=chunk, score=score))

        return retrieved

    def delete_document(self, document_id: str) -> int:
        existing = self._collection.get(where={"document_id": document_id})
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def list_documents(self) -> dict[str, int]:
        all_data = self._collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in all_data.get("metadatas") or []:
            if not meta:
                continue
            doc_id = str(meta.get("document_id", ""))
            if doc_id:
                counts[doc_id] = counts.get(doc_id, 0) + 1
        return counts

    def get_chunk_ids_for_document(self, document_id: str) -> list[str]:
        data = self._collection.get(where={"document_id": document_id})
        return list(data.get("ids") or [])
