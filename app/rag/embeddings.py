"""向量化。

默认 hash 模式：字符 n-gram 哈希，本地计算，无需下载模型，保证离线可跑。
生产可切换 api 模式，接 OpenAI 兼容的 embeddings 接口。
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from ..config import settings


class HashEmbedder:
    """字符 1~3-gram 哈希向量，带符号散列并做 L2 归一化。"""

    name = "hash-ngram"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        normalized = "".join(text.split())
        for n in (1, 2, 3):
            for i in range(max(0, len(normalized) - n + 1)):
                gram = normalized[i : i + n]
                h = int(hashlib.md5(gram.encode("utf-8")).hexdigest()[:8], 16)
                idx = h % self.dim
                sign = 1.0 if (h >> 8) & 1 else -1.0
                vec[idx] += sign / math.sqrt(n)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()


class ApiEmbedder:
    """调用 OpenAI 兼容的 /v1/embeddings 接口。"""

    name = "api"

    def __init__(self):
        from openai import OpenAI

        self.client = OpenAI(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url or None,
        )
        self.model = settings.embedding_model

    def embed(self, texts: list[str]) -> list[list[float]]:
        # 部分供应商单次条数有限制，分批处理
        out: list[list[float]] = []
        batch = 10
        for i in range(0, len(texts), batch):
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + batch])
            out.extend([d.embedding for d in resp.data])
        return out


def get_embedder():
    if settings.embedding_provider == "api" and settings.embedding_api_key:
        return ApiEmbedder()
    return HashEmbedder(dim=settings.embedding_dim)
