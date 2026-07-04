from prometheus_client import Counter, Histogram

RAG_ASK_TOTAL = Counter(
    "rag_ask_requests_total",
    "Total RAG ask requests",
    ["status"],
)

RAG_RETRIEVAL_TOTAL = Counter(
    "rag_retrieval_total",
    "Total retrieval operations",
    ["mode"],
)

RAG_RETRIEVAL_DURATION = Histogram(
    "rag_retrieval_duration_seconds",
    "Retrieval latency in seconds",
    ["mode"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

EVAL_RUNS_TOTAL = Counter(
    "rag_eval_runs_total",
    "Total eval runs",
    ["status"],
)

EVAL_PRECISION = Histogram(
    "rag_eval_precision_at_k",
    "Precision@k from eval runs",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
