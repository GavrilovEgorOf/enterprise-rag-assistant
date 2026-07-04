from __future__ import annotations

import uuid
from pathlib import Path

from rag_eval.config import Settings
from rag_eval.generation.rag_pipeline import RAGPipeline, build_retriever
from rag_eval.ingestion.chunking import chunk_text
from rag_eval.ingestion.loaders import load_document
from rag_eval.models import Chunk, DocumentInfo
from rag_eval.retrieval.bm25_index import BM25Index
from rag_eval.retrieval.embedder import Embedder
from rag_eval.retrieval.vector_store import VectorStore


class DocumentService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._settings = settings
        self._embedder = Embedder(settings.embedding_model)
        self._vector_store = VectorStore(str(settings.chroma_persist_dir))
        self._bm25_index = BM25Index(settings.bm25_persist_path)
        self._retriever = build_retriever(
            settings, self._embedder, self._vector_store, self._bm25_index
        )
        self._pipeline = RAGPipeline(
            self._retriever,
            openai_api_key=settings.openai_api_key,
            openai_model=settings.openai_model,
            default_top_k=settings.top_k,
            retrieval_mode=settings.retrieval_mode,
        )
        self._pipeline._use_mock_llm = settings.use_mock_llm and not settings.openai_api_key
        self._filename_by_doc_id: dict[str, str] = {}

    @property
    def pipeline(self) -> RAGPipeline:
        return self._pipeline

    @property
    def vector_store(self) -> VectorStore:
        return self._vector_store

    def _index_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        self._vector_store.upsert_chunks(chunks, embeddings)
        self._bm25_index.upsert_chunks(chunks)

    def ingest_file(self, file_path: Path, *, filename: str | None = None) -> DocumentInfo:
        document_id = str(uuid.uuid4())
        display_name = filename or file_path.name
        text = load_document(file_path)
        chunks = chunk_text(
            text,
            document_id,
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
        )
        if not chunks:
            msg = "Document is empty after parsing"
            raise ValueError(msg)

        embeddings = self._embedder.embed_texts([c.text for c in chunks])
        self._index_chunks(chunks, embeddings)
        self._filename_by_doc_id[document_id] = display_name

        return DocumentInfo(
            document_id=document_id,
            filename=display_name,
            chunk_count=len(chunks),
        )

    def ingest_text(
        self,
        text: str,
        *,
        document_id: str,
        filename: str,
    ) -> DocumentInfo:
        chunks = chunk_text(
            text,
            document_id,
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
        )
        embeddings = self._embedder.embed_texts([c.text for c in chunks])
        self._index_chunks(chunks, embeddings)
        self._filename_by_doc_id[document_id] = filename
        return DocumentInfo(document_id=document_id, filename=filename, chunk_count=len(chunks))

    def ingest_chunks(self, chunks: list[Chunk], *, filename: str) -> DocumentInfo:
        if not chunks:
            msg = "No chunks to ingest"
            raise ValueError(msg)
        document_id = chunks[0].document_id
        embeddings = self._embedder.embed_texts([c.text for c in chunks])
        self._index_chunks(chunks, embeddings)
        self._filename_by_doc_id[document_id] = filename
        return DocumentInfo(
            document_id=document_id,
            filename=filename,
            chunk_count=len(chunks),
        )

    def list_documents(self) -> list[DocumentInfo]:
        counts = self._vector_store.list_documents()
        return [
            DocumentInfo(
                document_id=doc_id,
                filename=self._filename_by_doc_id.get(doc_id, doc_id),
                chunk_count=count,
            )
            for doc_id, count in sorted(counts.items())
        ]

    def delete_document(self, document_id: str) -> int:
        deleted = self._vector_store.delete_document(document_id)
        self._bm25_index.delete_document(document_id)
        self._filename_by_doc_id.pop(document_id, None)
        return deleted
