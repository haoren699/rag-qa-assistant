from __future__ import annotations

import json
import time
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import settings
from ..models import Conversation, Message
from ..rag.embeddings import get_embedder
from ..rag.llm import chat
from ..rag.prompts import SYSTEM_PROMPT, build_user_prompt
from ..rag.retrieval import rerank
from ..rag.store import search
from ..schemas import AskResponse, Citation


def _get_conversation(db: Session, session_id: str | None) -> Conversation:
    if session_id:
        conversation = db.execute(
            select(Conversation).where(Conversation.session_id == session_id)
        ).scalar_one_or_none()
        if conversation:
            return conversation

    conversation = Conversation(session_id=session_id or uuid.uuid4().hex)
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def _mock_answer(citations: list[Citation]) -> str:
    if not citations:
        return "资料中未提到。（当前是 Mock 模式：知识库为空，或没有检索到相关内容。）"
    lines = [f"[{c.index}] {c.snippet}" for c in citations[:2]]
    return (
        "（Mock 模式，未调用真实模型）根据检索到的资料：\n\n"
        + "\n\n".join(lines)
        + "\n\n配置 .env 里的 LLM_API_KEY 后，这里会变成模型生成的回答。"
    )


def ask_question(db: Session, question: str, session_id: str | None = None) -> AskResponse:
    started = time.perf_counter()

    query_vector = get_embedder().embed([question])[0]
    candidates = search(db, query_vector, limit=settings.candidate_k)
    hits = rerank(question, candidates, top_k=settings.top_k)

    citations = [
        Citation(
            index=i,
            document_id=hit["document"].id,
            source=hit["document"].filename,
            chunk_index=hit["chunk"].chunk_index,
            score=round(hit["score"], 4),
            snippet=hit["chunk"].content,
        )
        for i, hit in enumerate(hits, start=1)
    ]

    prompt_items = [
        {
            "source": hit["document"].filename,
            "chunk_index": hit["chunk"].chunk_index,
            "content": hit["chunk"].content,
        }
        for hit in hits
    ]

    llm_error = ""
    try:
        result = chat(SYSTEM_PROMPT, build_user_prompt(question, prompt_items))
    except Exception as exc:  # 模型调用失败时仍然返回检索结果
        result = None
        llm_error = f"模型调用失败：{exc}"

    answer = result.text if result and result.text else _mock_answer(citations)
    if llm_error:
        answer = f"{llm_error}\n\n先给你检索到的资料：\n" + "\n\n".join(
            f"[{c.index}] {c.snippet}" for c in citations[:2]
        )

    latency_ms = int((time.perf_counter() - started) * 1000)
    cost = result.cost_cny if result else 0.0
    mode = "llm" if result and result.text else "mock"

    conversation = _get_conversation(db, session_id)
    db.add(
        Message(
            conversation_id=conversation.id,
            role="user",
            content=question,
        )
    )
    assistant_message = Message(
        conversation_id=conversation.id,
        role="assistant",
        content=answer,
        citations_json=json.dumps([c.model_dump() for c in citations], ensure_ascii=False),
        latency_ms=latency_ms,
        cost_cny=cost,
    )
    db.add(assistant_message)
    db.commit()
    db.refresh(assistant_message)

    return AskResponse(
        answer=answer,
        citations=citations,
        session_id=conversation.session_id,
        message_id=assistant_message.id,
        latency_ms=latency_ms,
        cost_cny=cost,
        mode=mode,
    )
