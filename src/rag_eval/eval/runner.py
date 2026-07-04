from __future__ import annotations

from openai import OpenAI

from rag_eval.eval.llm_judge import faithfulness_llm_judge
from rag_eval.eval.metrics import faithfulness_score, precision_at_k, recall_at_k
from rag_eval.generation.rag_pipeline import RAGPipeline
from rag_eval.models import EvalDataset, EvalReport, MetricResult
from rag_eval.observability.logging import get_logger
from rag_eval.observability.metrics import EVAL_PRECISION, EVAL_RUNS_TOTAL

logger = get_logger(__name__)


class EvalRunner:
    def __init__(
        self,
        pipeline: RAGPipeline,
        *,
        top_k: int = 5,
        faithfulness_method: str = "lexical",
        openai_api_key: str = "",
        openai_model: str = "gpt-4o-mini",
    ) -> None:
        self._pipeline = pipeline
        self._top_k = top_k
        self._faithfulness_method = faithfulness_method
        self._client: OpenAI | None = None
        if openai_api_key and faithfulness_method in {"llm", "both"}:
            self._client = OpenAI(api_key=openai_api_key)
        self._openai_model = openai_model

    def run(self, dataset: EvalDataset) -> EvalReport:
        per_question: list[dict[str, float | int | str | list[str]]] = []
        precisions: list[float] = []
        recalls: list[float] = []
        faithfulness_scores: list[float] = []
        faithfulness_llm_scores: list[float] = []

        for item in dataset.questions:
            response = self._pipeline.answer(item.question, top_k=self._top_k)
            retrieved_ids = [c.chunk_id for c in response.citations]
            relevant = set(item.relevant_chunk_ids)
            context_texts = [c.text for c in response.citations]

            p_at_k = precision_at_k(retrieved_ids, relevant, self._top_k)
            r_at_k = recall_at_k(retrieved_ids, relevant, self._top_k)
            faith_lexical = faithfulness_score(response.answer, context_texts)
            faith_llm: float | None = None

            if self._faithfulness_method in {"llm", "both"} and self._client:
                faith_llm = faithfulness_llm_judge(
                    response.answer,
                    context_texts,
                    client=self._client,
                    model=self._openai_model,
                )

            if self._faithfulness_method == "llm" and faith_llm is not None:
                faith = faith_llm
            elif self._faithfulness_method == "both" and faith_llm is not None:
                faith = (faith_lexical + faith_llm) / 2
            else:
                faith = faith_lexical

            precisions.append(p_at_k)
            recalls.append(r_at_k)
            faithfulness_scores.append(faith)
            if faith_llm is not None:
                faithfulness_llm_scores.append(faith_llm)

            row: dict[str, float | int | str | list[str]] = {
                "question": item.question,
                "precision_at_k": p_at_k,
                "recall_at_k": r_at_k,
                "faithfulness": faith,
                "retrieved_chunk_ids": retrieved_ids,
                "relevant_chunk_ids": item.relevant_chunk_ids,
                "answer": response.answer,
            }
            if faith_llm is not None:
                row["faithfulness_llm"] = faith_llm
                row["faithfulness_lexical"] = faith_lexical
            per_question.append(row)

        n = len(dataset.questions) or 1
        avg_precision = sum(precisions) / n
        metrics = [
            MetricResult(
                name="precision@k",
                value=avg_precision,
                details={"k": self._top_k, "n_questions": len(dataset.questions)},
            ),
            MetricResult(
                name="recall@k",
                value=sum(recalls) / n,
                details={"k": self._top_k},
            ),
            MetricResult(
                name="faithfulness",
                value=sum(faithfulness_scores) / n,
                details={"method": self._faithfulness_method},
            ),
        ]

        if faithfulness_llm_scores:
            metrics.append(
                MetricResult(
                    name="faithfulness_llm",
                    value=sum(faithfulness_llm_scores) / len(faithfulness_llm_scores),
                    details={"method": "llm_judge"},
                )
            )

        EVAL_PRECISION.observe(avg_precision)
        EVAL_RUNS_TOTAL.labels(status="success").inc()
        logger.info(
            "eval_complete",
            dataset=dataset.name,
            precision_at_k=round(avg_precision, 4),
            faithfulness=round(sum(faithfulness_scores) / n, 4),
        )

        return EvalReport(
            dataset_name=dataset.name,
            metrics=metrics,
            per_question=per_question,
        )
