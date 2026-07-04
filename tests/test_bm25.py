from pathlib import Path

from rag_eval.models import Chunk
from rag_eval.retrieval.bm25_index import BM25Index


def test_bm25_search_finds_keyword(tmp_path: Path) -> None:
    index = BM25Index(tmp_path / "bm25.json")
    chunks = [
        Chunk(id="c1", document_id="d1", text="refund within 14 days", chunk_index=0),
        Chunk(id="c2", document_id="d1", text="embedding model MiniLM", chunk_index=1),
    ]
    index.upsert_chunks(chunks)
    results = index.search("refund policy", top_k=1)
    assert results
    assert results[0].chunk.id == "c1"


def test_bm25_persistence(tmp_path: Path) -> None:
    path = tmp_path / "bm25.json"
    index = BM25Index(path)
    index.upsert_chunks(
        [Chunk(id="c1", document_id="d1", text="RAG pipeline stages", chunk_index=0)]
    )
    reloaded = BM25Index(path)
    assert reloaded.search("RAG pipeline", top_k=1)
