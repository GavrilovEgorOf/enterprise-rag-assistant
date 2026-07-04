import pytest

from rag_eval.eval.llm_judge import _parse_score
from rag_eval.eval.metrics import faithfulness_score, precision_at_k, recall_at_k
from rag_eval.ingestion.chunking import chunk_text
from rag_eval.models import Chunk, RetrievedChunk
from rag_eval.retrieval.hybrid_retriever import _fuse_results


def test_chunk_text_splits_with_overlap() -> None:
    text = "word " * 300
    chunks = chunk_text(text, "doc1", chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.document_id == "doc1" for c in chunks)
    assert chunks[0].chunk_index == 0


def test_chunk_ids_are_stable() -> None:
    text = "RAG evaluation platform demo text."
    a = chunk_text(text, "doc1", chunk_size=50, chunk_overlap=10)
    b = chunk_text(text, "doc1", chunk_size=50, chunk_overlap=10)
    assert [c.id for c in a] == [c.id for c in b]


def test_precision_at_k() -> None:
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = {"a", "c", "x"}
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert precision_at_k([], relevant, 5) == 0.0


def test_recall_at_k() -> None:
    retrieved = ["a", "b", "c"]
    relevant = {"a", "c", "x", "y"}
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(0.5)


def test_faithfulness_grounded_answer() -> None:
    answer = "refund within fourteen days"
    context = ["Customers may request a full refund within 14 days of purchase."]
    score = faithfulness_score(answer, context)
    assert score > 0.3


def test_faithfulness_empty_answer() -> None:
    assert faithfulness_score("", ["some context"]) == 1.0


def test_llm_judge_parse_json() -> None:
    assert _parse_score('{"score": 0.85, "reason": "ok"}') == pytest.approx(0.85)


def test_llm_judge_parse_fallback() -> None:
    assert _parse_score("The score is 0.6") == pytest.approx(0.6)


def _chunk(cid: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(id=cid, document_id="d1", text=text, chunk_index=0),
        score=0.8,
    )


def test_hybrid_fusion_merges_results() -> None:
    dense = [_chunk("a", "alpha"), _chunk("b", "beta")]
    sparse = [_chunk("b", "beta"), _chunk("c", "gamma")]
    fused = _fuse_results(dense, sparse, alpha=0.5, top_k=2)
    ids = [r.chunk.id for r in fused]
    assert "b" in ids
    assert len(fused) == 2
