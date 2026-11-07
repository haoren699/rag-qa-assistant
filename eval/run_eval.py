"""跑评估集，输出 report.md。

用法：
    python eval/run_eval.py --api http://127.0.0.1:8000

指标说明：
- 上下文命中率：检索到的片段里是否包含标准答案关键词（衡量检索质量）
- 回答命中率：模型回答里是否包含标准答案关键词（衡量生成质量）
- 来源命中率：引用里是否有标注的正确文档（文档少时参考意义有限）
- 拒答正确率：知识库没有答案时，模型是否老实说"未提到"
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

import httpx


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((p / 100) * (len(ordered) - 1))))
    return ordered[index]


def load_items(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(api: str, items: list[dict]) -> list[dict]:
    results: list[dict] = []
    with httpx.Client(timeout=120) as client:
        for item in items:
            try:
                response = client.post(f"{api}/api/ask", json={"question": item["question"]})
                response.raise_for_status()
                data = response.json()
            except Exception as exc:  # 网络或服务异常
                results.append({"item": item, "error": str(exc)})
                continue

            citations = data.get("citations", [])
            sources = [c.get("source", "") for c in citations]
            context = "\n".join(c.get("snippet", "") for c in citations)
            answer = data.get("answer", "")

            if item.get("expect_no_answer"):
                refused = any(word in answer for word in ("未提到", "没有找到", "资料中未", "无法回答"))
                results.append(
                    {
                        "item": item,
                        "refused": refused,
                        "context_ok": None,
                        "answer_ok": None,
                        "source_ok": None,
                        "latency_ms": data.get("latency_ms", 0),
                        "cost": data.get("cost_cny", 0.0),
                        "answer": answer,
                        "sources": sources,
                    }
                )
                continue

            keywords = item.get("gold_keywords") or []
            context_ok = all(k in context for k in keywords) if keywords else True
            answer_ok = all(k in answer for k in keywords) if keywords else True
            source_ok = item.get("gold_source", "") in sources

            # 第一个「来源正确且包含全部答案关键词」的片段排在第几
            rank = None
            for position, citation in enumerate(citations, start=1):
                if citation.get("source") != item.get("gold_source"):
                    continue
                if all(k in citation.get("snippet", "") for k in keywords):
                    rank = position
                    break

            results.append(
                {
                    "item": item,
                    "refused": None,
                    "context_ok": context_ok,
                    "answer_ok": answer_ok,
                    "source_ok": source_ok,
                    "rank": rank,
                    "latency_ms": data.get("latency_ms", 0),
                    "cost": data.get("cost_cny", 0.0),
                    "answer": answer,
                    "sources": sources,
                }
            )
    return results


def build_report(results: list[dict], api: str, dataset: str) -> str:
    answerable = [r for r in results if "error" not in r and r["context_ok"] is not None]
    refusal = [r for r in results if "error" not in r and r["refused"] is not None]
    errors = [r for r in results if "error" in r]

    context_rate = sum(1 for r in answerable if r["context_ok"]) / len(answerable) if answerable else 0
    answer_rate = sum(1 for r in answerable if r["answer_ok"]) / len(answerable) if answerable else 0
    source_rate = sum(1 for r in answerable if r["source_ok"]) / len(answerable) if answerable else 0
    refusal_rate = sum(1 for r in refusal if r["refused"]) / len(refusal) if refusal else 0

    ranks = [r["rank"] for r in answerable if r["rank"]]
    hit1_rate = sum(1 for rank in ranks if rank == 1) / len(answerable) if answerable else 0
    hit5_rate = len(ranks) / len(answerable) if answerable else 0
    mrr = sum(1 / rank for rank in ranks) / len(answerable) if answerable else 0

    latencies = [r["latency_ms"] for r in results if "error" not in r]
    costs = [r["cost"] for r in results if "error" not in r]

    lines = [
        "# 评估报告",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 服务地址：{api}",
        f"- 评估集：{dataset}",
        f"- 样本数：{len(results)}（可回答 {len(answerable)}，应拒答 {len(refusal)}，异常 {len(errors)}）",
        "",
        "## 总体指标",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 上下文命中率 | {context_rate:.1%} |",
        f"| 回答命中率 | {answer_rate:.1%} |",
        f"| 正确片段 Hit@1 | {hit1_rate:.1%} |",
        f"| 正确片段 Hit@5 | {hit5_rate:.1%} |",
        f"| MRR | {mrr:.3f} |",
        f"| 来源命中率 | {source_rate:.1%} |",
        f"| 拒答正确率 | {refusal_rate:.1%} |",
        f"| 延迟 P50 / P95 | {percentile(latencies, 50):.0f} ms / {percentile(latencies, 95):.0f} ms |",
        f"| 单次平均成本 | {statistics.mean(costs):.6f} 元 |" if costs else "| 单次平均成本 | - |",
        "",
        "## 逐题结果",
        "",
        "| ID | 问题 | 上下文 | 回答 | 来源 | 排名 | 延迟(ms) | 结果 |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for r in results:
        item = r["item"]
        question = item["question"].replace("|", "\\|")
        if "error" in r:
            lines.append(f"| {item['id']} | {question} | - | - | - | - | - | ❌ {r['error'][:40]} |")
            continue
        if r["refused"] is not None:
            mark = "✅ 拒答" if r["refused"] else "❌ 未拒答"
            lines.append(f"| {item['id']} | {question} | - | - | - | - | {r['latency_ms']} | {mark} |")
            continue
        mark = "✅" if (r["context_ok"] and r["answer_ok"]) else "❌"
        lines.append(
            f"| {item['id']} | {question} | {'✅' if r['context_ok'] else '❌'} | "
            f"{'✅' if r['answer_ok'] else '❌'} | {'✅' if r['source_ok'] else '❌'} | "
            f"{r['rank'] or '-'} | {r['latency_ms']} | {mark} |"
        )

    lines += [
        "",
        "## 说明",
        "",
        "- 当前文档只有 3 篇，来源命中率参考意义有限，重点看上下文命中率和回答命中率。",
        "- Mock 模式下回答直接引用检索片段，数字只用于验证链路，不代表真实模型效果；配置 LLM_API_KEY 后重跑才是有效数据。",
        "- 把失败的题记到 docs/badcase.md，写明原因和修法，面试时比数字更有说服力。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--set", default="eval/qa_set.jsonl")
    parser.add_argument("--out", default="eval/report.md")
    args = parser.parse_args()

    dataset = Path(args.set)
    items = load_items(dataset)
    results = evaluate(args.api, items)
    report = build_report(results, args.api, str(dataset))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")

    print(report)
    print(f"已写入 {out}")


if __name__ == "__main__":
    main()
