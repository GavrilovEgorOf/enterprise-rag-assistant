"""Run offline eval and optionally enforce precision@k threshold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag_eval.config import get_settings
from rag_eval.eval.runner import EvalRunner
from rag_eval.ingestion.chunking import chunk_text
from rag_eval.models import EvalDataset
from rag_eval.services.document_service import DocumentService


def run_eval_command(args: argparse.Namespace) -> None:
    settings = get_settings()
    service = DocumentService(get_settings())

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}", file=sys.stderr)
        sys.exit(1)

    corpus_path = Path(args.corpus) if args.corpus else None
    if corpus_path and corpus_path.exists():
        text = corpus_path.read_text(encoding="utf-8")
        document_id = args.document_id or "eval_corpus"
        chunks = chunk_text(
            text,
            document_id,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        service.ingest_chunks(chunks, filename=corpus_path.name)

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset = EvalDataset.model_validate(raw)
    runner = EvalRunner(
        service.pipeline,
        top_k=args.top_k or settings.top_k,
        faithfulness_method=settings.faithfulness_method,
        openai_api_key=settings.openai_api_key,
        openai_model=settings.openai_model,
    )
    report = runner.run(dataset)
    print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))

    if args.gate:
        precision = next(m.value for m in report.metrics if m.name == "precision@k")
        threshold = args.threshold or settings.eval_precision_threshold
        if precision < threshold:
            print(
                f"FAIL: precision@k {precision:.4f} < {threshold}",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"PASS: precision@k {precision:.4f} >= {threshold}")
