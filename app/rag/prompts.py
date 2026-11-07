SYSTEM_PROMPT = """你是企业内部的资料问答助手，只能依据给定的<资料>回答。

规则：
1. 资料里没有的信息，直接回答“资料中未提到”，不要编造，也不要用常识补充。
2. 每个结论后面用 [编号] 标注来源，编号要和资料片段的编号一致。
3. 如果多个片段说法冲突，指出冲突并分别标注来源。
4. 用简体中文回答，先给结论，再给依据，不要重复资料原文的整段内容。
"""


def build_user_prompt(question: str, citations: list[dict]) -> str:
    blocks = []
    for i, item in enumerate(citations, start=1):
        blocks.append(f"[{i}] 来源：{item['source']}（第 {item['chunk_index'] + 1} 段）\n{item['content']}")
    context = "\n\n".join(blocks) if blocks else "（没有检索到任何资料）"
    return f"<资料>\n{context}\n</资料>\n\n<问题>\n{question}\n</问题>"
