from __future__ import annotations

import time
from typing import Protocol

from openai import OpenAI

from rag_eval.models import Citation, RAGResponse, RetrievedChunk
from rag_eval.observability.logging import get_logger
from rag_eval.observability.metrics import RAG_RETRIEVAL_DURATION, RAG_RETRIEVAL_TOTAL
from rag_eval.retrieval.embedder import Embedder
from rag_eval.retrieval.hybrid_retriever import HybridRetriever
from rag_eval.retrieval.vector_store import VectorStore

logger = get_logger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided context.\n"
    "Rules:\n"
    "- If the context does not contain enough information, say you don't know.\n"
    "- Cite sources inline using [n] where n matches the context block number.\n"
    "- Be concise and factual. Do not invent facts."
)


class Retriever(Protocol):
    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]: ...


class DenseRetriever:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        *,
        default_top_k: int = 5,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._default_top_k = default_top_k

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        k = top_k or self._default_top_k
        embedding = self._embedder.embed_query(query)
        return self._vector_store.query(embedding, top_k=k, document_id=document_id)


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        *,
        openai_api_key: str = "",
        openai_model: str = "gpt-4o-mini",
        default_top_k: int = 5,
        retrieval_mode: str = "hybrid",
    ) -> None:
        self._retriever = retriever
        self._openai_api_key = openai_api_key
        self._openai_model = openai_model
        self._default_top_k = default_top_k
        self._retrieval_mode = retrieval_mode
        self._client: OpenAI | None = None
        if openai_api_key:
            self._client = OpenAI(api_key=openai_api_key)

    def retrieve(self, question: str, *, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k or self._default_top_k
        start = time.perf_counter()
        results = self._retriever.retrieve(question, top_k=k)
        duration = time.perf_counter() - start
        RAG_RETRIEVAL_DURATION.labels(mode=self._retrieval_mode).observe(duration)
        RAG_RETRIEVAL_TOTAL.labels(mode=self._retrieval_mode).inc()
        logger.info(
            "retrieval_complete",
            mode=self._retrieval_mode,
            top_k=k,
            hits=len(results),
            duration_ms=round(duration * 1000, 2),
        )
        return results

    def answer(self, question: str, *, top_k: int | None = None) -> RAGResponse:
        retrieved = self.retrieve(question, top_k=top_k)
        citations = [
            Citation(
                chunk_id=r.chunk.id,
                document_id=r.chunk.document_id,
                text=r.chunk.text,
                score=r.score,
            )
            for r in retrieved
        ]

        if self._client and retrieved and not getattr(self, "_force_mock", False):
            answer = self._generate_with_llm(question, retrieved)
        elif getattr(self, "_use_mock_llm", False) and retrieved:
            answer = self._mock_llm_answer(question, retrieved)
        else:
            answer = self._extractive_fallback(question, retrieved)

        return RAGResponse(
            question=question,
            answer=answer,
            citations=citations,
            retrieval_scores=[c.score for c in citations],
        )

    def _generate_with_llm(self, question: str, retrieved: list[RetrievedChunk]) -> str:
        assert self._client is not None
        context_blocks = "\n\n".join(
            f"[{i + 1}] (doc={r.chunk.document_id}, chunk={r.chunk.id})\n{r.chunk.text}"
            for i, r in enumerate(retrieved)
        )
        user_prompt = f"Context:\n{context_blocks}\n\nQuestion: {question}"

        response = self._client.chat.completions.create(
            model=self._openai_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        content = response.choices[0].message.content
        return content.strip() if content else self._extractive_fallback(question, retrieved)

    def _mock_llm_answer(self, question: str, retrieved: list[RetrievedChunk]) -> str:
        snippets = []
        for i, r in enumerate(retrieved[:3]):
            text = r.chunk.text.strip().replace("\n", " ")
            if len(text) > 200:
                text = text[:200] + "..."
            snippets.append(f"[{i + 1}] {text}")
        body = " ".join(snippets)
        return f"Based on the knowledge base, regarding '{question}': {body}"

    def _extractive_fallback(self, question: str, retrieved: list[RetrievedChunk]) -> str:
        if not retrieved:
            return "I don't have enough information in the knowledge base to answer this question."

        best = retrieved[0]
        preview = best.chunk.text[:400]
        if len(best.chunk.text) > 400:
            preview += "..."
        return (
            f"Based on the retrieved context [1]: {preview}\n\n"
            f"(Set OPENAI_API_KEY for generative answers.)"
        )


def build_retriever(
    settings: object,
    embedder: Embedder,
    vector_store: VectorStore,
    bm25_index: object,
) -> Retriever:
    from rag_eval.config import Settings
    from rag_eval.retrieval.bm25_index import BM25Index

    assert isinstance(settings, Settings)
    assert isinstance(bm25_index, BM25Index)

    if settings.retrieval_mode == "hybrid":
        return HybridRetriever(
            embedder,
            vector_store,
            bm25_index,
            alpha=settings.hybrid_alpha,
            default_top_k=settings.top_k,
        )
    return DenseRetriever(embedder, vector_store, default_top_k=settings.top_k)
