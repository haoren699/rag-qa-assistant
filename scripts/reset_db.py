"""清空本地数据库，重新灌库前使用。"""

from pathlib import Path

DB = Path("data/app.db")

for suffix in ("", "-journal", "-wal", "-shm"):
    path = Path(str(DB) + suffix)
    if path.exists():
        path.unlink()
        print(f"已删除 {path}")

print("数据库已重置，重新启动服务后会自动建表。")
