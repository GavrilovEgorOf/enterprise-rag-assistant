"""Build eval dataset with chunk IDs from corpus + question labels."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from rag_eval.config import get_settings
from rag_eval.ingestion.chunking import chunk_text
from rag_eval.models import EvalDataset, EvalQuestion


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in re.findall(r"\w+", text) if len(t) > 2}


def find_relevant_chunks(
    question: str,
    ground_truth: str | None,
    chunk_ids: list[str],
    chunk_texts: list[str],
    *,
    top_n: int = 2,
) -> list[str]:
    query_tokens = _tokenize(question)
    if ground_truth:
        query_tokens |= _tokenize(ground_truth)

    scored: list[tuple[float, str]] = []
    for chunk_id, text in zip(chunk_ids, chunk_texts, strict=True):
        chunk_tokens = _tokenize(text)
        if not chunk_tokens:
            continue
        overlap = len(query_tokens & chunk_tokens)
        if overlap > 0:
            scored.append((overlap / len(query_tokens or {1}), chunk_id))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [cid for _, cid in scored[:top_n]]


def build_dataset(
    corpus_path: Path,
    template_path: Path,
    document_id: str = "sample_corpus",
    *,
    top_n: int = 2,
) -> EvalDataset:
    settings = get_settings()
    text = corpus_path.read_text(encoding="utf-8")
    chunks = chunk_text(
        text,
        document_id,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    template = json.loads(template_path.read_text(encoding="utf-8"))
    questions: list[EvalQuestion] = []

    for item in template["questions"]:
        relevant = item.get("relevant_chunk_ids") or []
        if not relevant:
            relevant = find_relevant_chunks(
                item["question"],
                item.get("ground_truth_answer"),
                [c.id for c in chunks],
                [c.text for c in chunks],
                top_n=top_n,
            )
        questions.append(
            EvalQuestion(
                question=item["question"],
                relevant_chunk_ids=relevant,
                ground_truth_answer=item.get("ground_truth_answer"),
            )
        )

    return EvalDataset(name=template.get("name", "dataset"), questions=questions)


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python scripts/build_eval_dataset.py <corpus> <template> [output]")
        sys.exit(1)

    corpus = Path(sys.argv[1])
    template = Path(sys.argv[2])
    output = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("data/sample/eval_dataset.json")

    dataset = build_dataset(corpus, template)
    output.write_text(json.dumps(dataset.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {output} ({len(dataset.questions)} questions)")


if __name__ == "__main__":
    main()
