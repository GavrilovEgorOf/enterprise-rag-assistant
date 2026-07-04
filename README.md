# doc-knowledge-base

[![CI](https://github.com/GavrilovEgorOf/enterprise-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/GavrilovEgorOf/enterprise-rag-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Internal doc search with sources** — upload PDFs or markdown, ask a question, get an answer that cites the chunks it used.

FastAPI service with hybrid retrieval, eval tests in CI, JWT auth, and audit logs for uploads and queries.

## What it does

- Ingest PDF / TXT / MD → chunk → embed → store in Chroma
- Hybrid search (BM25 + embeddings)
- Answers include citation links to source chunks
- JWT login; audit trail for uploads and queries
- Basic prompt-injection filter on questions
- Offline eval set (25 questions) with precision@k gate in CI
- Works with mock LLM — no OpenAI key required for demo

## Eval (demo corpus)

| Check | CI gate |
|-------|---------|
| precision@k | ≥ 0.70 |
| citations present | yes |
| faithfulness (lexical) | regression in CI |

## Stack

Python, FastAPI, ChromaDB, React (Vite), SQLite (audit)

## Run

```bash
git clone https://github.com/GavrilovEgorOf/enterprise-rag-assistant.git
cd enterprise-rag-assistant
pip install -e ".[dev]"
cp .env.example .env
uvicorn rag_eval.api.main:app --reload --port 8010
```

Login: `POST /api/v1/auth/login` with `{"username":"admin","password":"admin123"}`

Docker: `docker compose up --build`

Demo docs: `data/demo/` (HR policy, security notes, product FAQ)

## Security

See [SECURITY.md](SECURITY.md)

## Roadmap

See [ROADMAP.md](ROADMAP.md)

## License

MIT
