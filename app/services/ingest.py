from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from ..config import settings
from ..models import Chunk, Document
from ..rag.chunking import split_text
from ..rag.embeddings import get_embedder

SUPPORTED = {".pdf", ".txt", ".md", ".markdown"}


def extract_text(filename: str, raw: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"暂不支持 {suffix or '无后缀'} 格式，支持 .pdf / .txt / .md")

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)

    for encoding in ("utf-8", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("无法识别文件编码，请转成 UTF-8 后重试")


def ingest_file(db: Session, filename: str, raw: bytes) -> Document:
    text = extract_text(filename, raw).strip()
    if not text:
        raise ValueError("文件里没有可读取的文字")

    chunks = split_text(text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise ValueError("切分后没有内容")

    vectors = get_embedder().embed(chunks)

    document = Document(filename=filename, title=Path(filename).stem, chunk_count=len(chunks))
    db.add(document)
    db.flush()

    for index, (content, vector) in enumerate(zip(chunks, vectors)):
        array = np.asarray(vector, dtype=np.float32)
        db.add(
            Chunk(
                document_id=document.id,
                chunk_index=index,
                content=content,
                embedding=array.tobytes(),
                dim=int(array.shape[0]),
            )
        )

    db.commit()
    db.refresh(document)
    return document
