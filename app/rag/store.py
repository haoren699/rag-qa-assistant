"""轻量向量检索：向量存在 SQLite，检索时用 numpy 算余弦相似度。

数据量小（几千块）时完全够用；上量后把 search() 换成 pgvector / Milvus 即可，
上层接口不变。
"""

from __future__ import annotations

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Chunk, Document


def search(db: Session, query_vec: list[float], limit: int = 10) -> list[dict]:
    rows = db.execute(select(Chunk, Document).join(Document, Chunk.document_id == Document.id)).all()
    if not rows:
        return []

    query = np.asarray(query_vec, dtype=np.float32)
    scored: list[tuple[float, Chunk, Document]] = []
    for chunk, doc in rows:
        vector = np.frombuffer(chunk.embedding, dtype=np.float32)
        if vector.shape != query.shape:
            continue
        # 向量已归一化，点积即余弦相似度
        scored.append((float(np.dot(query, vector)), chunk, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "score": score,
            "chunk": chunk,
            "document": doc,
        }
        for score, chunk, doc in scored[:limit]
    ]
