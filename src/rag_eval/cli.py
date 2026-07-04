"""CLI for local development and offline evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag_eval.config import get_settings
from rag_eval.services.document_service import DocumentService


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "rag_eval.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=args.reload,
    )


def _cmd_ingest(args: argparse.Namespace) -> None:
    service = DocumentService(get_settings())
    path = Path(args.path)
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)
    info = service.ingest_file(path)
    print(json.dumps(info.model_dump(), indent=2))


def _cmd_ask(args: argparse.Namespace) -> None:
    service = DocumentService(get_settings())
    response = service.pipeline.answer(args.question, top_k=args.top_k)
    print(json.dumps(response.model_dump(), indent=2, ensure_ascii=False))


def _cmd_eval(args: argparse.Namespace) -> None:
    from rag_eval.cli_eval import run_eval_command

    run_eval_command(args)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Eval Platform CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Start API server")
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=_cmd_serve)

    ingest = sub.add_parser("ingest", help="Ingest a document")
    ingest.add_argument("path", help="Path to txt/md/pdf file")
    ingest.set_defaults(func=_cmd_ingest)

    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=None)
    ask.set_defaults(func=_cmd_ask)

    eval_cmd = sub.add_parser("eval", help="Run offline evaluation")
    eval_cmd.add_argument("dataset", help="Path to eval dataset JSON")
    eval_cmd.add_argument("--corpus", help="Optional corpus file to ingest before eval")
    eval_cmd.add_argument("--document-id", default="eval_corpus")
    eval_cmd.add_argument("--top-k", type=int, default=None)
    eval_cmd.add_argument("--gate", action="store_true", help="Fail if precision@k below threshold")
    eval_cmd.add_argument("--threshold", type=float, default=None)
    eval_cmd.set_defaults(func=_cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
