"""检索结果重排：向量分 + 关键词重合度，缓解纯向量检索"词不达意"的问题。"""

from __future__ import annotations

from ..config import settings


def _bigrams(text: str) -> set[str]:
    compact = "".join(text.split())
    return {compact[i : i + 2] for i in range(max(0, len(compact) - 1))}


def _lexical_overlap(question: str, content: str) -> float:
    q = _bigrams(question)
    if not q:
        return 0.0
    c = _bigrams(content)
    if not c:
        return 0.0
    return len(q & c) / len(q)


def rerank(question: str, hits: list[dict], top_k: int) -> list[dict]:
    alpha = settings.rerank_alpha
    for hit in hits:
        lexical = _lexical_overlap(question, hit["chunk"].content)
        hit["vector_score"] = hit["score"]
        hit["lexical_score"] = lexical
        hit["score"] = alpha * hit["vector_score"] + (1 - alpha) * lexical
    hits.sort(key=lambda item: item["score"], reverse=True)
    return hits[:top_k]
