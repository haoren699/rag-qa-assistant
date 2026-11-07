"""把 data/raw 下的文档批量灌进知识库（调用运行中的服务）。

用法：
    python scripts/ingest_dir.py
    python scripts/ingest_dir.py --dir data/raw --api http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx

SUPPORTED = {".pdf", ".txt", ".md", ".markdown"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--dir", default="data/raw")
    parser.add_argument("--replace", action="store_true", help="先删除同名文档再上传")
    args = parser.parse_args()

    folder = Path(args.dir)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED)
    if not files:
        print(f"{folder} 下没有可上传的文件")
        return

    with httpx.Client(timeout=120) as client:
        existing = {d["filename"]: d for d in client.get(f"{args.api}/api/documents").json()}

        for path in files:
            if path.name in existing:
                if not args.replace:
                    print(f"跳过（已存在）：{path.name}")
                    continue
                client.delete(f"{args.api}/api/documents/{existing[path.name]['id']}")

            with path.open("rb") as handle:
                response = client.post(
                    f"{args.api}/api/documents",
                    files={"file": (path.name, handle, "application/octet-stream")},
                )
            if response.status_code == 200:
                data = response.json()
                print(f"已入库：{path.name}（{data['chunk_count']} 段）")
            else:
                print(f"失败：{path.name} → {response.status_code} {response.text}")


if __name__ == "__main__":
    main()
