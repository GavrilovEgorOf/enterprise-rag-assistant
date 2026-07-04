# Enterprise RAG Assistant

[![CI](https://github.com/GavrilovEgorOf/enterprise-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/GavrilovEgorOf/enterprise-rag-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-1.0.0-blue)](https://github.com/GavrilovEgorOf/enterprise-rag-assistant/releases/tag/v1.0.0)

Production-oriented **RAG knowledge base** with document upload, vector search, **citations**, offline **evals**, **JWT auth**, **audit logs**, and Docker deployment.

## Problem

Enterprise teams need grounded answers from internal documents — with access control, audit trail, and measurable retrieval quality — not a generic chatbot demo.

## Features

- Upload PDF / TXT / MD documents
- Chunking, embeddings, hybrid retrieval (BM25 + dense)
- Answers with **source citations**
- **Mock LLM** by default (no API key required)
- JWT authentication + project-scoped audit logs
- Prompt-injection guardrails
- Offline eval suite: precision@k, faithfulness
- React/Vite dashboard + Prometheus metrics
- Docker Compose one-command setup

## Architecture

```mermaid
flowchart LR
    Client --> Auth[JWT Auth]
    Auth --> API[FastAPI]
    API --> Ingest[Document ingestion]
    Ingest --> Chroma[(ChromaDB)]
    API --> Retrieve[Hybrid retrieval]
    Chroma --> Retrieve
    Retrieve --> MockLLM[Mock / OpenAI]
    MockLLM --> Answer[Answer + citations]
    API --> Audit[(Audit DB SQLite)]
```

## Eval Results (demo corpus)

| Metric | Target | Typical (CI gate) |
|--------|--------|-------------------|
| precision@k | ≥ 0.70 | ≥ 0.70 |
| citation accuracy | manual review | sources in response |
| retrieval@k | logged per query | top-k chunks returned |
| faithfulness (lexical) | regression tests | CI eval gate |

Run locally: `rag-eval eval data/sample/eval_dataset.json --corpus data/sample/corpus.md --gate`

## Quick Start

```bash
git clone https://github.com/GavrilovEgorOf/enterprise-rag-assistant.git
cd enterprise-rag-assistant
pip install -e ".[dev]"
cp .env.example .env
uvicorn rag_eval.api.main:app --reload --port 8010
```

Login: `POST /api/v1/auth/login` with `{"username":"admin","password":"admin123"}`

```bash
TOKEN=$(curl -s -X POST http://localhost:8010/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"admin123"}' | jq -r .access_token)

curl -X POST http://localhost:8010/api/v1/ask \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question":"How many vacation days per year?"}'
```

Docker: `docker compose up --build`

## Demo Documents

Three demo files in `data/demo/`: HR policy, security guidelines, product FAQ.

## What This Project Proves

- RAG as a **product**: evals, grounding, auth, audit
- Hybrid retrieval and citation-backed answers
- Enterprise security thinking (JWT, injection guardrails, audit)

## Security

See [SECURITY.md](SECURITY.md)

## License

MIT
