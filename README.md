# 企业知识库问答（RAG）

一个可以直接跑起来、也能拿去面试讲的项目：上传 PDF / Markdown 文档，基于检索增强生成回答问题，**每条回答带引用来源**，并且有一套可量化的评估。

默认用 Mock 模型 + 本地哈希向量，**不填任何 Key、不下载模型就能完整跑通**；换成 DeepSeek / 通义只需要改 `.env`。

## 功能

- 文档解析：PDF / TXT / Markdown，按段落和句子切分并加重叠
- 检索：向量粗排 + 关键词重排，返回 top-k 片段
- 生成：OpenAI 兼容接口，支持 DeepSeek / 通义 / OpenAI；未配置时走 Mock
- 引用：回答带 `[1] [2]` 编号，前端可展开看原文出处
- 兜底：资料里没有的内容要求模型回答"未提到"，不编造
- 记录：会话、消息、延迟、token 成本、用户点赞点踩
- 评估：内置 17 条评估集，一键输出 Hit@1 / MRR、命中率、延迟 P50/P95、单次成本

## 快速开始

```bash
cd rag-kb-intern
python -m venv .venv

# Windows CMD
.venv\Scripts\activate
# Git Bash / macOS / Linux
source .venv/Scripts/activate

pip install -r requirements.txt
cp .env.example .env

uvicorn app.main:app --reload
```

打开 <http://127.0.0.1:8000>。

首次使用把示例文档灌进去（另开一个终端，服务保持运行）：

```bash
python scripts/ingest_dir.py
```

然后在页面里问："公司年假有几天？""旗舰版多少钱？"

## 接入真实模型

编辑 `.env`（以 DeepSeek 为例）：

```ini
LLM_PROVIDER=deepseek
LLM_API_KEY=sk-你的key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```

通义（DashScope 兼容模式）：

```ini
LLM_PROVIDER=qwen
LLM_API_KEY=sk-你的key
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus
```

向量想换成真实 embedding 接口：

```ini
EMBEDDING_PROVIDER=api
EMBEDDING_API_KEY=sk-你的key
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v3
EMBEDDING_DIM=1024
```

> 切换 embedding 方式后维度会变，需要删掉 `data/app.db` 重新灌库：`python scripts/reset_db.py`。

## 跑评估

服务启动后：

```bash
python eval/run_eval.py
```

输出 `eval/report.md`，包含：

| 指标 | 含义 |
|---|---|
| 上下文命中率 | 检索到的片段里是否包含答案关键词（检索质量） |
| Hit@1 / Hit@5 | 正确片段排在检索结果第 1 位 / 前 5 位的比例 |
| MRR | 正确片段排名的倒数均值，越接近 1 越好 |
| 回答命中率 | 模型回答里是否包含答案关键词（生成质量） |
| 来源命中率 | 引用是否指向正确文档 |
| 拒答正确率 | 知识库里没有答案时是否老实说"未提到" |
| 延迟 P50 / P95 | 端到端耗时 |
| 单次平均成本 | 按 token 单价估算 |

**Mock 模式下的数字只用来验证链路，不代表真实效果。** 配上真实模型后重跑，把结果抄进简历。

## 架构

```
上传 → 解析(PDF/MD) → 切分(500字/80重叠) → 向量化 → SQLite
                                                      ↓
提问 → 向量化 → 粗排(12条) → 重排(向量0.7 + 关键词0.3) → top5
                                                      ↓
                              Prompt(带编号资料) → LLM → 答案 + 引用
```

关键设计：

- **引用溯源**：prompt 里每段资料带编号，回答要求标 `[n]`，前端映射回文档和段落。
- **拒答兜底**：system prompt 明确"资料里没有就答未提到"，评估集里放了一条知识库没有的问题专门测这个。
- **重排**：纯哈希向量对专有名词不敏感，用关键词 char-bigram 重合度补 30% 权重，成本几乎为零。
- **成本统计**：每次调用记录 token 用量，按 `.env` 里的单价折算，直接进评估报告。

## 目录结构

```
rag-kb-intern/
├── app/
│   ├── main.py              # FastAPI 路由
│   ├── config.py            # 配置
│   ├── db.py / models.py    # SQLite + SQLAlchemy
│   ├── schemas.py           # 请求/响应模型
│   ├── rag/
│   │   ├── chunking.py      # 切分
│   │   ├── embeddings.py    # 哈希 / API 向量
│   │   ├── store.py         # 向量检索
│   │   ├── retrieval.py     # 重排
│   │   ├── prompts.py       # 提示词
│   │   └── llm.py           # 模型调用与计费
│   ├── services/
│   │   ├── ingest.py        # 解析 + 入库
│   │   └── qa.py            # 检索 → 生成 → 落库
│   └── static/index.html    # 前端
├── eval/                    # 评估集、评估脚本、报告
├── scripts/                 # 批量灌库、重置
├── data/raw/                # 示例文档
├── docs/                    # 面试讲解、badcase 记录
└── Dockerfile
```

## 部署

```bash
docker build -t rag-kb .
docker run -p 8000:8000 -v $(pwd)/data:/app/data --env-file .env rag-kb
```

或者直接在一台学生机（阿里云/腾讯云，几十块一个月）上 `uvicorn app.main:app --host 0.0.0.0 --port 8000`，前面加 Nginx。

## 已知限制（面试时主动说，是加分项）

- 哈希向量只适合演示和小数据，语义泛化弱，生产应换成 bge / text-embedding-3 这类模型。
- 检索是 SQLite 全表扫描 + numpy 点积，几千片段的规模没问题，上万后要换 pgvector / Milvus。
- 多轮对话只做了会话存储，没有把历史带进 prompt，也没有做上下文压缩。
- 没有登录和权限，文档所有人可见。
- 没有流式输出。

## 下一步（按优先级）

1. 接真实 embedding，重跑评估，把上下文命中率拉上去
2. 多轮：带最近 3 轮历史 + 指代消解
3. 流式输出（SSE）
4. 文档级权限和用户隔离
5. 把 SQLite 检索换成 pgvector

## 写到简历上

用评估报告里的真实数字替换占位符：

> **企业知识库 RAG 问答系统**（个人项目）
> - 基于 FastAPI + SQLite 实现文档解析、切分、向量检索与关键词重排的完整 RAG 链路，支持 PDF/Markdown
> - 自建 17 条评估集，正确片段 Hit@1 **XX%**、MRR **X.XX**、上下文命中率 **XX%**、拒答正确率 **XX%**，P95 延迟 **XXX ms**
> - 实现引用溯源与拒答兜底，接入 DeepSeek 后单次问答成本约 **0.00X 元**
> - Docker 部署上线，支持文档管理、会话记录与用户反馈闭环

数字怎么来：`python eval/run_eval.py` → 看 `eval/report.md`。
