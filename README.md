# 安心保 · 保险顾问 Agent

基于 LangGraph 多 Agent 编排与混合检索 RAG 的保险条款问答与产品推荐服务，使用 FastAPI 提供接口、PostgreSQL 持久化、Milvus 承载向量检索。

## 功能

- **条款问答**：父子块 RAG（子块入 Milvus 保召回、父块入 PostgreSQL 保上下文），回答带原文溯源
- **智能检索**：Milvus 稠密召回 + BM25 稀疏召回，RRF 融合后接 Rerank 精排
- **产品推荐**：按险种、年龄段等标量条件过滤 + 多轮对话收集需求
- **多 Agent 路由**：LangGraph 主图 + 子图，按意图路由到闲聊 / 产品推荐 / 条款问答
- **流式输出**：SSE 推送，首字延迟 < 1s
- **文档解析**：MinerU 解析保险条款 PDF，结构感知切分

## 架构

> 【待填：放一张架构图，推荐 draw.io 或 excalidraw 导出 PNG 放 docs/ 目录】

```
客户端 ──▶ FastAPI (Router/Service/Repository)
              │
              ├─▶ LangGraph 主图 ──▶ 闲聊 / 产品推荐 / 条款问答 子图
              │         │
              │         └─▶ Tool Calling ──▶ 检索 / 查库 / 算费
              │
              ├─▶ RAG：MinerU 解析 → 切分 → Embedding → Milvus + BM25 → RRF → Rerank
              │
              └─▶ PostgreSQL（父块、会话、Checkpointer）/ Milvus（向量）
```

## 技术栈

| 层 | 选型 |
|---|---|
| Web | FastAPI · Uvicorn · Pydantic-Settings |
| 编排 | LangChain · LangGraph（状态图、子图、Checkpointer） |
| 检索 | Milvus · BM25 · BGE Rerank · RRF 融合 |
| 模型 | DeepSeek（硅基流动）· Qwen Embedding · DashScope · Ollama |
| 存储 | PostgreSQL（SQLAlchemy + asyncpg）· Milvus |
| 解析 | MinerU |
| 工程 | uv · structlog · JWT · Pytest |

## 核心指标

> 【待填：换成你实测的数字，面试官会追问测试集规模】
> - 条款问答召回命中率：71% → 89%（测试集 N 条）
> - 工具误选率：18% → 4%
> - 首字延迟：< 1s

## 快速开始

```bash
# 1. 准备环境
cp .env.example .env          # 填入自己的密钥
uv sync

# 2. 启动依赖（PostgreSQL / Milvus）
docker compose up -d          # 【待填：如无 compose 文件，改为手动启动说明】

# 3. 灌入知识库
python scripts/ingest_rag.py

# 4. 启动服务
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

接口文档：`http://localhost:8001/docs`

## 目录结构

```
app/
├── agents/        # LangGraph 图与 Agent 定义
├── rag/           # 解析、切分、向量化、检索链路
├── modules/       # 业务模块：chat / chat_thread / product
├── infra/         # 数据库、Milvus 等外部依赖适配
├── core/          # 配置、日志、鉴权等基础设施
└── main.py        # 应用入口
scripts/
└── ingest_rag.py  # 知识库灌入脚本
```

## 设计取舍

- **为什么子块入 Milvus、父块入 PostgreSQL**：保险条款篇幅长且跨条款引用多，最小检索单元要小才能保精度，但送进模型的上下文要完整；命中子块后回查父块，兼顾召回精度与语义完整。
- **为什么用 RRF 而不是加权融合**：稠密与稀疏两路分数量纲不同，加权需要归一化和调参，RRF 只依赖排名，对新增数据更鲁棒。
- **为什么把确定性计算交回系统**：保费试算、条款编号这类有唯一答案的事由工具查库计算，模型只负责需要判断的部分，降低幻觉风险。
- 【待填：补 1—2 条你自己踩过的坑，比如工具死循环怎么解决的】

## 说明

本项目为学习与求职展示用途，知识库中的保险条款与费率表来自公开渠道，版权归原保险公司所有，未随仓库分发。

## License

MIT
Test
