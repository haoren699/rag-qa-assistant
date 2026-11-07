"""文档切分。

优先按 Markdown 标题切：每个小节独立成块，避免把「年假」「报销」这类
不同主题混进同一个 chunk。没有标题的纯文本再退化为按段落/句子切分。
"""

from __future__ import annotations

import re

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_SENTENCE_RE = re.compile(r"(?<=[。！？!?；;])")


def _split_long_text(text: str, size: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_RE.split(text):
        if not sentence.strip():
            continue
        if len(current) + len(sentence) <= size:
            current += sentence
        else:
            if current.strip():
                pieces.append(current.strip())
            current = sentence
    if current.strip():
        pieces.append(current.strip())
    return pieces


def _sections(text: str) -> list[tuple[str, str]]:
    """按 Markdown 标题拆分，返回 [(标题行, 正文)]。没有标题时整篇算一节。"""
    sections: list[tuple[str, str]] = []
    title = ""
    body: list[str] = []

    for line in text.split("\n"):
        if _HEADING_RE.match(line):
            if title or any(part.strip() for part in body):
                sections.append((title, "\n".join(body).strip()))
            title = line.strip()
            body = []
        else:
            body.append(line)

    if title or any(part.strip() for part in body):
        sections.append((title, "\n".join(body).strip()))

    return sections or [("", text)]


def split_text(text: str, size: int = 500, overlap: int = 80) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    pieces: list[tuple[int, str]] = []
    for index, (title, body) in enumerate(_sections(text)):
        section = f"{title}\n{body}".strip() if title else body
        if not section:
            continue
        if len(section) <= size:
            pieces.append((index, section))
        else:
            pieces.extend((index, part) for part in _split_long_text(section, size))

    # 太短的小节并进上一块，避免出现只有标题的碎片
    merged: list[tuple[int, str]] = []
    for index, piece in pieces:
        if merged and len(piece) < 80 and len(merged[-1][1]) + len(piece) + 1 <= size:
            prev_index, prev = merged[-1]
            merged[-1] = (prev_index, f"{prev}\n{piece}")
        else:
            merged.append((index, piece))

    if not merged:
        return []
    if overlap <= 0 or len(merged) == 1:
        return [piece for _, piece in merged]

    # 只在同一小节内部加重叠，跨主题加重叠反而会污染检索
    result = [merged[0][1]]
    for i in range(1, len(merged)):
        index, piece = merged[i]
        if merged[i - 1][0] == index:
            result.append(f"{merged[i - 1][1][-overlap:]}\n{piece}")
        else:
            result.append(piece)
    return result
