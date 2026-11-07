from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from .config import settings
from .db import get_db, init_db
from .models import Chunk, Document, Feedback, Message
from .schemas import (
    AskRequest,
    AskResponse,
    DocumentOut,
    FeedbackRequest,
    StatsOut,
)
from .services.ingest import ingest_file
from .services.qa import ask_question

BASE_DIR = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "llm_mode": "llm" if settings.llm_enabled() else "mock",
        "embedding": settings.embedding_provider,
    }


@app.post("/api/documents", response_model=DocumentOut)
async def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="文件为空")
    try:
        return ingest_file(db, file.filename or "untitled", raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/documents", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    return db.execute(select(Document).order_by(Document.created_at.desc())).scalars().all()


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: int, db: Session = Depends(get_db)):
    document = db.get(Document, document_id)
    if not document:
        raise HTTPException(status_code=404, detail="文档不存在")
    db.execute(delete(Chunk).where(Chunk.document_id == document_id))
    db.delete(document)
    db.commit()
    return {"ok": True}


@app.post("/api/ask", response_model=AskResponse)
def ask(request: AskRequest, db: Session = Depends(get_db)):
    return ask_question(db, request.question.strip(), request.session_id)


@app.post("/api/feedback")
def create_feedback(request: FeedbackRequest, db: Session = Depends(get_db)):
    if not db.get(Message, request.message_id):
        raise HTTPException(status_code=404, detail="消息不存在")
    db.add(Feedback(message_id=request.message_id, rating=request.rating, comment=request.comment))
    db.commit()
    return {"ok": True}


@app.get("/api/stats", response_model=StatsOut)
def stats(db: Session = Depends(get_db)):
    document_count = db.scalar(select(func.count()).select_from(Document)) or 0
    chunk_count = db.scalar(select(func.count()).select_from(Chunk)) or 0
    question_count = db.scalar(
        select(func.count()).select_from(Message).where(Message.role == "assistant")
    ) or 0
    avg_latency = db.scalar(select(func.avg(Message.latency_ms))) or 0
    total_cost = db.scalar(select(func.sum(Message.cost_cny))) or 0
    return StatsOut(
        documents=document_count,
        chunks=chunk_count,
        questions=question_count,
        avg_latency_ms=round(float(avg_latency), 1),
        total_cost_cny=round(float(total_cost), 6),
    )
