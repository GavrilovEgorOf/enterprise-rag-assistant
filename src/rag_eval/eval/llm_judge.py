from __future__ import annotations

import json
import re

from openai import OpenAI

JUDGE_PROMPT = """You evaluate whether an answer is faithful to the provided context.
Faithful means: every factual claim in the answer is supported by the context.
Return ONLY valid JSON: {"score": <0.0-1.0>, "reason": "<brief>"}
Score 1.0 if fully supported, 0.0 if hallucinated or unsupported."""


def faithfulness_llm_judge(
    answer: str,
    context_chunks: list[str],
    *,
    client: OpenAI,
    model: str = "gpt-4o-mini",
) -> float:
    if not answer.strip():
        return 1.0
    if not context_chunks:
        return 0.0

    context = "\n\n---\n\n".join(context_chunks)
    user_msg = f"Context:\n{context}\n\nAnswer:\n{answer}"

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
    )
    content = response.choices[0].message.content or ""
    return _parse_score(content)


def _parse_score(content: str) -> float:
    content = content.strip()
    try:
        data = json.loads(content)
        return max(0.0, min(1.0, float(data.get("score", 0.0))))
    except (json.JSONDecodeError, TypeError, ValueError):
        match = re.search(r"0?\.\d+|1\.0|1|0", content)
        if match:
            return max(0.0, min(1.0, float(match.group())))
        return 0.0
