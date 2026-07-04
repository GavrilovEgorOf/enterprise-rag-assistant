def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of top-k retrieved chunks that are relevant."""
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for chunk_id in top_k if chunk_id in relevant_ids)
    return hits / len(top_k)


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = set(retrieved_ids[:k])
    hits = len(top_k & relevant_ids)
    return hits / len(relevant_ids)


def faithfulness_score(answer: str, context_chunks: list[str]) -> float:
    """
    Lexical faithfulness: share of answer tokens supported by retrieved context.
    Production systems often replace this with LLM-as-judge; this metric is
    deterministic, cheap, and useful for regression tests.
    """
    answer_tokens = _tokenize(answer)
    if not answer_tokens:
        return 1.0

    context_tokens = set()
    for chunk in context_chunks:
        context_tokens.update(_tokenize(chunk))

    if not context_tokens:
        return 0.0

    supported = sum(1 for token in answer_tokens if token in context_tokens)
    return supported / len(answer_tokens)


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in text.split() if len(t) > 2]
