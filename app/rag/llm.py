"""调用 OpenAI 兼容的对话接口，并统计 token 与估算成本。"""

from __future__ import annotations

import time
from functools import lru_cache
from typing import NamedTuple

from ..config import settings


class LLMResult(NamedTuple):
    text: str
    input_tokens: int
    output_tokens: int
    cost_cny: float
    latency_ms: int


@lru_cache
def _client():
    from openai import OpenAI

    return OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)


def chat(system: str, user: str) -> LLMResult:
    if not settings.llm_enabled():
        return LLMResult("", 0, 0, 0.0, 0)

    started = time.perf_counter()
    response = _client().chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=settings.temperature,
        max_tokens=settings.max_answer_tokens,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    text = response.choices[0].message.content or ""
    usage = response.usage
    input_tokens = getattr(usage, "prompt_tokens", 0) or 0
    output_tokens = getattr(usage, "completion_tokens", 0) or 0
    cost = (
        input_tokens * settings.llm_input_price_per_m
        + output_tokens * settings.llm_output_price_per_m
    ) / 1_000_000

    return LLMResult(text.strip(), input_tokens, output_tokens, round(cost, 6), latency_ms)
