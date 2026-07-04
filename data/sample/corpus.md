# RAG Eval Platform — Sample Corpus

This document describes a fictional AI startup's internal knowledge base for RAG evaluation demos.

## Retrieval-Augmented Generation (RAG)

RAG combines information retrieval with large language models. The pipeline has four stages:
document ingestion, chunking, vector retrieval, and grounded answer generation with citations.

Chunking splits documents into overlapping segments (typically 256–1024 tokens) so embeddings
capture local semantics. Overlap preserves context across chunk boundaries.

## Evaluation Metrics

**Precision@k** measures how many of the top-k retrieved chunks are actually relevant to the
question. It answers: "Is our retriever finding the right evidence?"

**Faithfulness** measures whether the generated answer is supported by retrieved context.
Hallucinations hurt user trust in production RAG systems.

## Production Considerations

- Use persistent vector stores (Chroma, Pinecone, pgvector) with versioned embedding models.
- Run offline eval on every index or prompt change; block deploys on metric regressions.
- Log retrieval scores, chunk IDs, and latency per request for debugging.
- Separate ingestion from query paths so re-indexing does not block serving.

## Company Policy: Refund Window

Customers may request a full refund within 14 days of purchase if they have used fewer than
100 API calls. Enterprise contracts follow separate SLA terms documented in the MSA.

## Embedding Model

We use sentence-transformers/all-MiniLM-L6-v2 for local development. Production uses a
dedicated embedding endpoint with batching and rate limits.
