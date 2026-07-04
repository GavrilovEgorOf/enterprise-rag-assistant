#!/usr/bin/env python3
"""CI eval gate: fail if precision@k drops below threshold."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CORPUS = ROOT / "data" / "sample" / "corpus.md"
TEMPLATE = ROOT / "data" / "sample" / "eval_dataset_template.json"


def _load_build_dataset():
    path = ROOT / "scripts" / "build_eval_dataset.py"
    spec = importlib.util.spec_from_file_location("build_eval_dataset", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_dataset


def main() -> int:
    threshold = float(os.environ.get("EVAL_PRECISION_THRESHOLD", "0.7"))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        os.environ["DATA_DIR"] = str(tmp_path)
        os.environ["CHROMA_PERSIST_DIR"] = str(tmp_path / "chroma")
        os.environ["BM25_PERSIST_PATH"] = str(tmp_path / "bm25" / "index.json")
        os.environ["UPLOAD_DIR"] = str(tmp_path / "uploads")
        os.environ["RETRIEVAL_MODE"] = "hybrid"
        # k=1 → precision@k is 0/1 per question (standard gate for single gold chunk)
        os.environ["TOP_K"] = "1"

        from rag_eval.config import get_settings
        from rag_eval.eval.runner import EvalRunner
        from rag_eval.ingestion.chunking import chunk_text
        from rag_eval.services.document_service import DocumentService

        get_settings.cache_clear()

        build_dataset = _load_build_dataset()
        dataset = build_dataset(CORPUS, TEMPLATE, document_id="eval_corpus", top_n=1)

        settings = get_settings()
        service = DocumentService(settings)

        text = CORPUS.read_text(encoding="utf-8")
        chunks = chunk_text(
            text,
            "eval_corpus",
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        service.ingest_chunks(chunks, filename=CORPUS.name)

        runner = EvalRunner(
            service.pipeline,
            top_k=settings.top_k,
            faithfulness_method="lexical",
        )
        report = runner.run(dataset)

    precision = next(m.value for m in report.metrics if m.name == "precision@k")
    print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
    print(f"\nprecision@k = {precision:.4f} (threshold = {threshold})")

    if precision < threshold:
        print(f"FAIL: precision@k {precision:.4f} < {threshold}", file=sys.stderr)
        return 1

    print("PASS: eval gate OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
