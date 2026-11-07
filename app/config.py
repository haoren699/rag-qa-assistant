from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "RAG-KB 企业知识库问答"

    # ---- 存储 ----
    database_url: str = "sqlite:///./data/app.db"

    # ---- 大模型（OpenAI 兼容接口） ----
    # mock: 不调用模型，用检索结果拼一个答案，方便离线演示
    # deepseek / qwen / openai: 需要填 API Key
    llm_provider: str = "mock"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    max_answer_tokens: int = 800
    temperature: float = 0.2

    # 成本估算单价（元 / 百万 tokens），按你实际使用的供应商改
    llm_input_price_per_m: float = 2.0
    llm_output_price_per_m: float = 8.0

    # ---- 向量化 ----
    # hash: 本地字符 n-gram 哈希，零依赖、零下载，先跑通用
    # api:  调用 OpenAI 兼容的 embeddings 接口（如通义 text-embedding-v3）
    embedding_provider: str = "hash"
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 512

    # ---- 检索 ----
    top_k: int = 5
    candidate_k: int = 12          # 粗排候选数，再重排取 top_k
    rerank_alpha: float = 0.5      # 重排时向量分权重，剩下给关键词重合度（用 eval 调出来的）

    # ---- 切分 ----
    chunk_size: int = 500
    chunk_overlap: int = 80

    def llm_enabled(self) -> bool:
        return self.llm_provider != "mock" and bool(self.llm_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
