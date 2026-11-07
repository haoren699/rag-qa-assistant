from datetime import datetime

from pydantic import BaseModel, Field


class Citation(BaseModel):
    index: int
    document_id: int
    source: str
    chunk_index: int
    score: float
    snippet: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    session_id: str
    message_id: int
    latency_ms: int
    cost_cny: float
    mode: str  # mock / llm


class DocumentOut(BaseModel):
    id: int
    filename: str
    title: str
    chunk_count: int
    created_at: datetime

    model_config = {"from_attributes": True}


class FeedbackRequest(BaseModel):
    message_id: int
    rating: int = Field(ge=-1, le=1)
    comment: str = ""


class StatsOut(BaseModel):
    documents: int
    chunks: int
    questions: int
    avg_latency_ms: float
    total_cost_cny: float
