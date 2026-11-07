"""用评估集网格搜索重排权重 alpha，不启动服务。

用法：
    python scripts/tune_alpha.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.rag.chunking import split_text  # noqa: E402
from app.rag.embeddings import get_embedder  # noqa: E402
from app.rag.retrieval import _lexical_overlap  # noqa: E402


def load_chunks() -> list[dict]:
    chunks: list[dict] = []
    for path in sorted(Path("data/raw").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for index, content in enumerate(
            split_text(text, settings.chunk_size, settings.chunk_overlap)
        ):
            chunks.append({"source": path.name, "index": index, "content": content})
    return chunks


def main() -> None:
    chunks = load_chunks()
    items = [
        json.loads(line)
        for line in Path("eval/qa_set.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    items = [item for item in items if not item.get("expect_no_answer")]

    embedder = get_embedder()
    matrix = np.asarray(embedder.embed([c["content"] for c in chunks]), dtype=np.float32)

    print(f"片段数 {len(chunks)}，评估题 {len(items)}，向量维度 {matrix.shape[1]}")
    print(f"{'alpha':>6}  {'Hit@1':>7}  {'Hit@5':>7}  {'MRR':>6}")

    all_results: list[tuple[float, float]] = []
    for alpha in [round(x * 0.1, 1) for x in range(0, 11)]:
        hits_at_1 = hits_at_5 = 0
        reciprocal = 0.0
        for item in items:
            query = np.asarray(embedder.embed([item["question"]])[0], dtype=np.float32)
            vector_scores = matrix @ query
            scored = [
                (
                    alpha * float(vector_scores[i])
                    + (1 - alpha) * _lexical_overlap(item["question"], chunk["content"]),
                    chunk,
                )
                for i, chunk in enumerate(chunks)
            ]
            scored.sort(key=lambda pair: pair[0], reverse=True)

            rank = None
            for position, (_, chunk) in enumerate(scored[:5], start=1):
                if chunk["source"] != item.get("gold_source"):
                    continue
                if all(k in chunk["content"] for k in item.get("gold_keywords", [])):
                    rank = position
                    break

            if rank == 1:
                hits_at_1 += 1
            if rank:
                hits_at_5 += 1
                reciprocal += 1 / rank

        total = len(items)
        hit1, hit5, mrr = hits_at_1 / total, hits_at_5 / total, reciprocal / total
        print(f"{alpha:>6.1f}  {hit1:>7.1%}  {hit5:>7.1%}  {mrr:>6.3f}")
        all_results.append((alpha, mrr))

    best_mrr = max(mrr for _, mrr in all_results)
    optimal = [alpha for alpha, mrr in all_results if mrr == best_mrr]
    recommended = min(optimal, key=lambda value: abs(value - 0.5))
    print(
        f"\nMRR 最优区间 alpha ∈ [{min(optimal):.1f}, {max(optimal):.1f}]，"
        f"推荐 {recommended:.1f}（兼顾向量与关键词），写进 .env 的 RERANK_ALPHA。"
    )
    print("说明：小样本上 alpha 过高会让哈希向量的噪声盖过关键词信号；换成真实 embedding 后应重新跑本脚本。")


if __name__ == "__main__":
    main()
