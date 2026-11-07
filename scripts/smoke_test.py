"""不启动 HTTP 服务，直接验证「解析 → 入库 → 检索 → 回答」链路。

用法：
    python scripts/smoke_test.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("DATABASE_URL", "sqlite:///./data/smoke.db")
os.environ.setdefault("LLM_PROVIDER", "mock")

from app.db import SessionLocal, init_db  # noqa: E402
from app.models import Chunk, Document  # noqa: E402
from app.services.ingest import ingest_file  # noqa: E402
from app.services.qa import ask_question  # noqa: E402


def main() -> None:
    db_path = Path("data/smoke.db")
    if db_path.exists():
        db_path.unlink()

    init_db()
    db = SessionLocal()

    for path in sorted(Path("data/raw").glob("*.md")):
        document = ingest_file(db, path.name, path.read_bytes())
        print(f"入库 {document.filename}：{document.chunk_count} 段")

    print(f"文档数 {db.query(Document).count()}，片段数 {db.query(Chunk).count()}")

    for question in [
        "公司年假有几天？需要提前多久申请？",
        "旗舰版多少钱，包含什么功能？",
        "VPN 权限怎么申请？",
        "公司的股票代码是多少？",
    ]:
        response = ask_question(db, question)
        top = response.citations[0] if response.citations else None
        print("\nQ:", question)
        print("A:", response.answer[:160].replace("\n", " "))
        print("引用:", f"{top.source} 第 {top.chunk_index + 1} 段 (score={top.score})" if top else "无")
        print("耗时:", response.latency_ms, "ms")


if __name__ == "__main__":
    main()
