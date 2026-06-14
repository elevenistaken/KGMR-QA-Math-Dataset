# run_math_lightrag.py 系统说明文档

## 快速启动（终端命令）

```bash
# 进入项目目录
cd /home/beau/lightrag/math_rag

# 1) 基础构建（使用 math_rag.yaml 配置）
python run_math_lightrag.py
```

```bash
# 2) 指定文档目录并构建
cd /home/beau/lightrag/math_rag
export DOCUMENTS_DIR="/path/to/math/docs"
export DOCUMENT_PATTERN="*.md"
python run_math_lightrag.py
```

```bash
# 3) 切换到 Ollama embedding 并构建
cd /home/beau/lightrag/math_rag
export EMBEDDING_MODE="ollama"
export OLLAMA_EMBEDDING_MODEL="qwen3-embedding:0.6b"
export EMBEDDING_DIM=1024
python run_math_lightrag.py
```

```bash
# 4) 切换到本地模型路径并构建
cd /home/beau/lightrag/math_rag
export EMBEDDING_MODE="/home/beau/train_embedding/merged_qwen3_embedding_sft"
export EMBEDDING_DIM=1024
python run_math_lightrag.py
```

```bash
# 5) 非交互环境自动重建（跳过人工输入确认）
cd /home/beau/lightrag/math_rag
export AUTO_REBUILD_ON_MISS_NON_INTERACTIVE=true
python run_math_lightrag.py
```

```bash
# 6) 后台运行并保存日志
cd /home/beau/lightrag/math_rag
nohup python run_math_lightrag.py > build_math_rag.log 2>&1 &
tail -f build_math_rag.log
```

```bash
# 7) 仅切换 embedding 向量（复用已抽取知识图谱，不重复抽取实体关系）
#    会先清理当前 embedding 对应的 LightRAG 向量库（entities/relationships/chunks），
#    再基于已有 graph + chunks 重新向量化，并回填 OpenSearch 文档向量索引
cd /home/beau/lightrag/math_rag
export EMBEDDING_SWITCH_MODE=true
export AUTO_REBUILD_AFTER_MERGE=true
export ENTITY_MERGE_METHOD=embedding_merge
export EMBEDDING_MODE="/home/beau/train_embedding/merged_qwen3_embedding_sft"
export EMBEDDING_DIM=1024
python run_math_lightrag.py
```

## OpenSearch 索引查看（向量库）

```bash
# 进入项目目录
cd /home/beau/lightrag/math_rag

# 按当前 embedding 设置目标索引（示例）
export OS_HOST="http://127.0.0.1:9200"
export OS_USER="admin"
export OS_PASS="admin"
export INDEX="math_rag_chunks__qwen3_embedding_0_6b_1024"
```

```bash
# 1) 查看索引是否存在
curl -s -u "$OS_USER:$OS_PASS" -I "$OS_HOST/$INDEX"

# 2) 查看文档总数
curl -s -u "$OS_USER:$OS_PASS" "$OS_HOST/$INDEX/_count?pretty"
```

```bash
# 0) 查看 OpenSearch 当前有哪些索引
# 全量索引（含健康状态、文档数、存储大小）
curl -s -u "$OS_USER:$OS_PASS" "$OS_HOST/_cat/indices?v"

# 仅查看 math_rag 相关索引
curl -s -u "$OS_USER:$OS_PASS" "$OS_HOST/_cat/indices/math_*?v"
```

```bash
# 3) 抽样查看前 5 条（仅展示常用字段）
curl -s -u "$OS_USER:$OS_PASS" -H "Content-Type: application/json" \
  "$OS_HOST/$INDEX/_search?pretty" \
  -d '{
    "size": 5,
    "_source": [
      "knowledge_content",
      "reference",
      "file_id",
      "chunk_id",
      "chunk_cnt",
      "chunk_uid"
    ],
    "query": {"match_all": {}}
  }'
```

```bash
# 4) 按文件过滤查看（定位某个文档分块是否入库）
curl -s -u "$OS_USER:$OS_PASS" -H "Content-Type: application/json" \
  "$OS_HOST/$INDEX/_search?pretty" \
  -d '{
    "size": 20,
    "query": {
      "term": {
        "file_id.keyword": "你的file_id"
      }
    },
    "sort": [
      {"chunk_id.keyword": {"order": "asc"}}
    ]
  }'
```

```bash
# 5) 先列出当前 OpenSearch 中全部索引（全局总览）
curl -s -u "$OS_USER:$OS_PASS" "$OS_HOST/_cat/indices?v&s=index"
```

```bash
# 6) 查看目标索引映射（确认向量字段，如 embedding_1024_vec）
curl -s -u "$OS_USER:$OS_PASS" "$OS_HOST/$INDEX/_mapping?pretty"
```

```bash
# 7) 删除索引（危险操作，先确认 INDEX 变量）
echo "Will delete index: $INDEX"

# 仅执行删除（不可恢复）
curl -s -u "$OS_USER:$OS_PASS" -X DELETE "$OS_HOST/$INDEX?pretty"

# 删除后再次检查是否已不存在（应返回 404）
curl -s -u "$OS_USER:$OS_PASS" -I "$OS_HOST/$INDEX"
```

```bash
# 8) 批量删除某前缀索引（示例：删除当前 embedding 对应索引）
# 先预览匹配结果
curl -s -u "$OS_USER:$OS_PASS" "$OS_HOST/_cat/indices/math_rag_chunks__*?v"

# 再执行删除（不可恢复）
curl -s -u "$OS_USER:$OS_PASS" -X DELETE "$OS_HOST/math_rag_chunks__qwen3_embedding_0_6b_1024?pretty"
```

## 目录

- [项目概述](#项目概述)
- [系统架构](#系统架构)
- [文件结构](#文件结构)
- [数据流总览](#数据流总览)
- [配置参数详解](#配置参数详解)
- [核心函数说明](#核心函数说明)
- [双路 RAG 架构设计](#双路-rag-架构设计)
- [LightRAG 侵入点说明](#lightrag-侵入点说明)
- [运行指南](#运行指南)
- [常见问题与排查](#常见问题与排查)

---

## 项目概述

本项目在 LightRAG 框架之上构建了一套**数学领域混合 RAG 系统**，核心设计理念是"双路 RAG 耦合"：

1. **LightRAG（知识图谱路径）**：使用大块（1200 tokens）进行实体/关系抽取，构建数学领域知识图谱
2. **ModularNaiveRAG（向量检索路径）**：在大块基础上二次切块（300 tokens），通过 OpenSearch 实现 BM25 + HNSW ANN 混合检索，配合 Small2Big 扩展上下文

两条路径共享分块来源，当前实现由总开关 `MODULAR_QUERY_HOOK_ENABLED` 控制：
- `MODULAR_QUERY_HOOK_ENABLED=true`：
  - `naive`：走 ModularNaiveRAG
  - `mix`：KG 分支原生 + 向量分支优先 Modular（失败回退原生）
    - chunks 组装策略：若 OpenSearch/vector 命中，则仅保留 vector chunks（不再合并 kg_chunks）；若未命中，再回退 kg_chunks
- `MODULAR_QUERY_HOOK_ENABLED=false`：
  - `naive/mix` 都走 LightRAG 原生
- `local/global/hybrid`：始终保持 LightRAG 原生

---

## 系统架构

```
┌──────────────────────────────────────────────────────────────────┐
│                    run_math_lightrag.py                          │
│  ┌─────────────────┐   ┌────────────────────────────────────┐   │
│  │  配置参数（环境变量）│   │  核心函数                           │   │
│  │  LLM / Embedding │   │  initialize_rag()                  │   │
│  │  Chunk / Query    │   │  initialize_modular_naive()        │   │
│  │  Modular Naive    │   │  filter_graph_entities_by_types()  │   │
│  │  Entity Merge     │   │  sync_existing_chunks_to_modular() │   │
│  └─────────────────┘   │  main()                             │   │
│                         └────────────────────────────────────┘   │
└─────────────────────────────┬────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼                               ▼
┌──────────────────────┐        ┌──────────────────────────────┐
│     LightRAG 框架     │        │    ModularNaiveRAG 适配器     │
│  (LightRAG-main/)    │        │   (modular_naive_rag.py)     │
│                      │        │                              │
│  • 文档分块(1200 tok)│  hook  │  • 二次切块(300 tok)          │
│  • 实体/关系抽取     │───────▶│  • OpenSearch 索引(HNSW)      │
│  • 知识图谱构建      │        │  • BM25 + HNSW ANN 混合检索   │
│  • GraphML 存储      │        │  • RRF 融合 + Rerank          │
│  • 向量/KV 存储      │        │  • Small2Big 上下文扩展       │
│                      │        │  • QA 例题库检索（可选）       │
└──────────────────────┘        └──────────────────────────────┘
        │                                    │
        ▼                                    ▼
┌──────────────────────┐        ┌──────────────────────────────┐
│    查询（5种模式）     │        │     OpenSearch                │
│  local/global/hybrid: │        │  • doc 索引: BM25 全文 +      │
│  native               │        │    ANN 向量（HNSW/nmslib）    │
│  mix: KG native +     │        │  • qa 索引: 数学例题 Q&A      │
│  vector Modular优先   │        │    (question 检索, Q+A 拼接)  │
│  naive: Modular hook  │        │  • cosinesimil 距离度量       │
│  +QA例题(qa_enabled)  │        │                               │
└──────────────────────┘        └──────────────────────────────┘
```

---

## 文件结构

```
math_rag/
├── run_math_lightrag.py          # 【核心入口】构建知识图谱 + 初始化双路 RAG
├── query_math_lightrag.py        # 【查询入口】5 种模式查询，复用 run 的初始化
├── insert_qa_data.py             # 【QA 数据构建】独立向 OpenSearch QA 索引插入数学问答对
├── math_rag.yaml                 # 【统一配置】所有参数的唯一配置源（环境变量可覆盖）
├── math_prompt.py                # 数学领域提示词（13 种实体类型 + PROMPTS + QA 拼接模板）
├── modular_naive_rag.py          # ModularNaiveRAG 适配器（OpenSearch 混合检索）
├── entity_merge_pipeline.py      # 实体融合管线（embedding 聚类 + LLM 判别）
│
├── modular_rag/                  # modular_rag 底层包
│   ├── modular_rag/
│   │   ├── stores.py             # OpenSearchService（CRUD 封装）
│   │   ├── models.py             # SegmentService（jieba 分词）+ RerankerService
│   │   ├── retrieval.py          # FullText/Embedding/HybridRetriever
│   │   ├── pipeline.py           # Small2BigRetriever + KnowledgeFormatter
│   │   ├── config.py / runtime.py / indexing.py  # 配置/运行时/索引工具
│   │   └── __init__.py
│
├── .env.example                  # 环境变量模板
├── .env.vllm.example             # vLLM 专用环境变量模板
└── run_math_lightrag.sh          # Shell 启动脚本

LightRAG-main/                    # LightRAG 框架（侵入修改了 2 个文件）
├── lightrag/
│   ├── lightrag.py               # 核心类（hook 点：ainsert 内部同步 chunk 到外部检索器）
│   ├── operate.py                # 查询逻辑（hook 点：naive_query 分支委托外部检索器）
│   ├── base.py                   # 存储抽象基类
│   ├── prompt.py                 # PROMPTS 全局字典
│   └── kg/                       # 各存储后端实现（JSON/Redis/Postgres/Mongo/...）
```

---

## 数据流总览

### 构建阶段（`python run_math_lightrag.py`）

```
文档目录 (*.txt)
    │
    ▼
load_texts_from_directory()  ── 递归扫描、过滤图片链接
    │
    ▼
rag.ainsert(texts)  ── LightRAG 内部处理：
    │
    ├──▶ 文本分块（1200 tokens, 100 overlap）
    │       │
    │       ├──▶ 实体/关系抽取（vLLM LLM）
    │       │       └──▶ 写入 GraphML + entities_vdb + relationships_vdb
    │       │
    │       └──▶ 【hook】同步 chunk 到 ModularNaiveRAG
    │               │
    │               ▼
    │           index_chunk_records()（内部 IO 通过 asyncio.to_thread 异步化）
    │               │
    │               ├──▶ _sub_chunk_records()  ── 二次切块（300 tokens）
    │               ├──▶ embedding_func()      ── 向量化（async）
    │               ├──▶ jieba 分词             ── 中文分词（to_thread）
    │               └──▶ OpenSearch bulk        ── 写入索引（to_thread）
    │
    ▼
filter_graph_entities_by_allowed_types()  ── 白名单过滤（13 类数学实体）
    │                                         清理 graph + entities_vdb + relationships_vdb
    ▼
[可选] entity_merge_pipeline  ── 实体融合（embedding 聚类 + LLM 判别）
    │
    ▼
构建完成
```

### 查询阶段（`python query_math_lightrag.py`）

```
用户查询
    │
    ▼
rag.aquery(query, QueryParam(mode="hybrid"))
    │
    ├── mode=local   → 实体向量检索 + 关系扩展 → LLM 回答
    ├── mode=global  → 社区检测 + 高层摘要    → LLM 回答
    ├── mode=hybrid  → local + global 合并（原生）→ LLM 回答
    ├── mode=naive   → 委托 ModularNaiveRAG：
    │       │
    │       ├──▶ [可选] query_rewrite（LLM 改写查询）
    │       ├──▶ build_context()
    │       │       ├── BM25 全文检索
    │       │       ├── HNSW ANN 向量检索
    │       │       ├── RRF 融合排序
    │       │       ├── [可选] Reranker 重排
    │       │       └── [可选] Small2Big 扩展上下文（相关性+位置排序）
    │       ├──▶ [可选] QA 例题检索（qa_context_func）
    │       └──▶ 返回上下文(doc + QA) → LLM 回答
    │
    └── mode=mix     → KG(native) + vector(Modular优先)
                       + [可选] QA 例题 → LLM 回答
                       （vector命中时 chunks 仅保留 OpenSearch 侧，
                        不再与 kg_chunks 混合；vector未命中时回退 kg_chunks）
```

> 查询脚本会复用 `run_math_lightrag.py` 的同一套配置计算当前 `workspace` 与 OpenSearch 索引名（含 `storage_tag`）。  
> 因此，切换 embedding 后只要 `query` 进程读取到与构建时一致的 embedding 配置（YAML/环境变量），就能命中同一套数据库。  
> 若当前 embedding 未命中已有库，`query_math_lightrag.py` 只会告警，不会自动重构；需要先运行 `run_math_lightrag.py` 并完成二次确认后再查询。

### 各模式上下文拼接（当前实现）

- `local`：`entities + relationships + kg_chunks`
- `global`：`entities + relationships + kg_chunks`
- `hybrid`：`entities + relationships + kg_chunks`（纯 KG 路径）
- `naive`：以 OpenSearch/modular 检索 chunks 为主（通常无 KG 实体关系）
- `mix`：
  - 保留 KG 的 `entities/relationships`
  - chunks 侧优先 OpenSearch/vector；当 vector chunks 非空时，不再计算/合并 `kg_chunks`
  - 当 vector 未命中时，回退到 `kg_chunks`
  - 可额外追加 QA 例题上下文（若启用）

---

## 配置参数详解

所有配置参数统一定义在 `math_rag.yaml`，由 `run_math_lightrag.py` 启动时加载。
每个参数同时支持同名大写环境变量覆盖（优先级：**环境变量 > YAML > 代码硬编码默认值**）。

修改参数时只需编辑 `math_rag.yaml`，无需改动任何 Python 代码。

### LLM 推理配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `VLLM_API_BASE` | `http://localhost:8000/v1` | vLLM 服务地址（OpenAI 兼容接口） |
| `VLLM_API_KEY` | `token-abcd` | vLLM API Key |
| `VLLM_MODEL_NAME` | `qwen3-14b-fp8` | 模型名称 |
| `MAX_TOKENS` | `12000` | LLM 最大输出 token（所有阶段统一） |
| `LLM_TEMPERATURE` | `0.3` | 温度系数 |
| `LLM_TIMEOUT` | `300` | 单次 LLM 调用超时（秒） |

> Token 预算说明（基于 vLLM max-model-len=36864）：
> - Entity Extraction: 输入 ~8000 + 输出 12000 = 20000
> - Summary: 输入 ~4000 + 输出 12000 = 16000
> - Query Response: 输入 ~22000 + 输出 12000 = 34000 < 36864

### Summary 配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `SUMMARY_MAX_TOKENS` | `500` | 实体/关系描述最大 token 数 |
| `SUMMARY_LENGTH_RECOMMENDED` | `400` | 摘要推荐输出长度（必须 <= SUMMARY_MAX_TOKENS） |
| `SUMMARY_CONTEXT_SIZE` | `12000` | 摘要上下文最大 token 数 |

### 文本分块配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CHUNK_TOKEN_SIZE` | `1200` | LightRAG 固定窗口主切块大小（递归关闭时生效） |
| `CHUNK_OVERLAP_TOKEN_SIZE` | `100` | 固定窗口主切块重叠 token 数（递归关闭时生效） |
| `SHARED_CHUNK_INDEX_ENABLED` | `false` | 旧版外部预分块模式（仅在 `MODULAR_QUERY_HOOK_ENABLED=true` 时与 hook 自动同步冲突） |
| `RECURSIVE_CHUNKING_ENABLED` | `false` | 是否启用 LightRAG 主链路递归切块（KG 抽取链路） |
| `RECURSIVE_CHUNK_MAX_SIZE` | `1200` | LightRAG 递归切块最大块大小（tokens） |
| `RECURSIVE_CHUNK_MIN_SIZE` | `300` | LightRAG 递归切块最小块大小（tokens） |
| `RECURSIVE_CHUNK_SPLIT_LOGIC` | `["\n\n","\n","。 ","。","；","，",". ","; ",", "," "]` | 递归分割优先级，支持 `||` 分隔字符串或 JSON 数组 |

> 递归切块长文档保护：当文档 token 超过阈值时，会先做“窗口分段”，再在子段内递归切块，避免深度过大导致性能与稳定性问题。  
> 可选环境变量：`RECURSIVE_CHUNK_MAX_DEPTH`、`RECURSIVE_CHUNK_LONG_DOC_THRESHOLD_TOKENS`、`RECURSIVE_CHUNK_LONG_DOC_WINDOW_TOKENS`、`RECURSIVE_CHUNK_LONG_DOC_OVERLAP_TOKENS`。
> `split_logic` 会按原样使用，不会自动 `strip`，因此 `"\n# "`、`". "`、`" "` 等分隔符语义可被保留；环境变量可用 JSON 数组或 `||` 分隔字符串传入。

### Embedding 配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `EMBEDDING_MODE` | 本地 SFT 模型路径 | `"ollama"` 或本地模型路径 |
| `EMBEDDING_DIM` | `1024` | 向量维度 |
| `USE_CUSTOM_DIMENSIONS` | `true` | 是否启用自定义维度（仅 qwen3-embedding 支持） |
| `EMBEDDING_BATCH_SIZE` | `10` | 每批 embedding 处理文本数 |
| `MAX_EMBED_TOKENS` | `512` | 单文本最大 token 长度 |

### 查询配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `TOP_K` | `60` | KG 实体/关系向量召回数量 |
| `CHUNK_TOP_K` | `16` | 最终保留给 LLM 的 chunk 数量上限（最终截断） |
| `KG_CHUNK_RERANK_TOP_K` | `0` | KG/mix chunk 融合阶段 rerank 的 top_n（`0` 表示跟随 `CHUNK_TOP_K`） |
| `KG_CHUNK_MIN_RERANK_SCORE` | `0.0` | KG/mix chunk 融合阶段 rerank 最低分阈值（仅 KG chunk 链路） |
| `KG_CHUNK_EMBEDDING_SCORE_THRESHOLD` | `0.0` | KG/mix 内部 chunks_vdb 检索最低向量分阈值（`0` 表示不过滤） |
| `ENTITY_EMBEDDING_SCORE_THRESHOLD` | `0.0` | KG 实体向量召回最低分阈值（`0` 表示不过滤） |
| `MAX_ENTITY_TOKENS` | `5000` | 实体上下文 token 预算 |
| `MAX_RELATION_TOKENS` | `6000` | 关系上下文 token 预算 |
| `MAX_TOTAL_TOKENS` | `20000` | 总上下文 token 预算 |
| `KG_RERANK_TOP_K` | `0` | KG 实体/关系候选 rerank 后保留数量（`0` 表示跟随 `TOP_K`） |
| `KG_MIN_RERANK_SCORE` | `0.0` | KG 实体/关系候选 rerank 最低分阈值（仅 KG 路径生效） |

> 说明（非常重要）：
> - `TOP_K` 是 KG 初始向量召回上限，不是最终上下文中的实体/关系条数上限。
> - 最终保留多少实体/关系，主要由 `MAX_ENTITY_TOKENS` 与 `MAX_RELATION_TOKENS` 的 token 预算决定。
> - 关系 rerank 目前仍与实体共用 KG 参数（`KG_RERANK_TOP_K`、`KG_MIN_RERANK_SCORE`），尚未拆分独立 relation rerank 参数。

### Modular Naive RAG 配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MODULAR_NAIVE_ENABLED` | `true` | 是否启用 ModularNaiveRAG |
| `MODULAR_QUERY_REWRITE_ENABLED` | `true` | 是否启用查询改写 |
| `MODULAR_QUERY_HOOK_ENABLED` | `true` | 总开关：控制 naive/mix 是否复用 external modular retriever |
| `MODULAR_NAIVE_STRICT_INIT` | `false` | 严格初始化：开启后若 Modular 初始化失败则直接报错退出 |
| `EMBEDDING_SWITCH_MODE` | `false` | 向量切换模式：`true` 时仅检查并构建目标 embedding 的向量库，不重新做文档插入与实体关系抽取 |
| `REBUILD_CONFIRM_ENABLED` | `true` | embedding 未命中时是否要求终端二次确认 |
| `REBUILD_CONFIRM_KEYWORD` | `YES` | 二次确认口令（输入后才继续构建） |
| `REBUILD_CONFIRM_TIMEOUT_SECONDS` | `0` | 交互确认超时秒数（`0`=不超时；超时默认取消本次构建） |
| `AUTO_REBUILD_ON_MISS_NON_INTERACTIVE` | `false` | 非交互终端未命中时是否自动继续构建 |
| `OPENSEARCH_HOST` | `127.0.0.1` | OpenSearch 地址 |
| `OPENSEARCH_PORT` | `9200` | OpenSearch 端口 |
| `OPENSEARCH_INDEX_NAME` | `math_rag_chunks` | doc 索引基名（运行时自动追加 embedding 标识后缀） |
| `OPENSEARCH_VECTOR_METHOD` | `hnsw` | 向量索引算法（`hnsw` 启用显式 HNSW，其他值使用集群默认） |
| `OPENSEARCH_VECTOR_ENGINE` | `nmslib` | ANN 引擎（`nmslib` / `lucene`） |
| `OPENSEARCH_VECTOR_SPACE_TYPE` | `cosinesimil` | 向量距离度量（`cosinesimil` / `l2` / `innerproduct`） |
| `OPENSEARCH_HNSW_M` | `24` | HNSW 图每节点最大连接数（越大精度越高、索引越慢） |
| `OPENSEARCH_HNSW_EF_CONSTRUCTION` | `128` | HNSW 构建阶段动态候选列表大小 |
| `OPENSEARCH_HNSW_EF_SEARCH` | `128` | HNSW 查询阶段动态候选列表大小（越大召回越高、延迟越大） |
| `MODULAR_RETRIEVAL_MODE` | `hybrid` | 检索模式（hybrid/embedding_only/fulltext_only） |
| `MODULAR_NAIVE_CHUNK_TOKEN_SIZE` | `300` | 二次切块大小（0 或 >= 大块则禁用） |
| `MODULAR_NAIVE_CHUNK_OVERLAP_TOKEN_SIZE` | `50` | 二次切块重叠 |
| `MODULAR_RECURSIVE_CHUNKING_ENABLED` | `false` | 是否启用 Modular 二次递归切块（向量检索链路）；当 `RECURSIVE_CHUNKING_ENABLED=true` 时会被主链路强制拉起 |
| `MODULAR_RECURSIVE_CHUNK_MAX_SIZE` | `300` | Modular 递归切块最大块大小（tokens） |
| `MODULAR_RECURSIVE_CHUNK_MIN_SIZE` | `120` | Modular 递归切块最小块大小（tokens） |
| `MODULAR_RECURSIVE_CHUNK_SPLIT_LOGIC` | 同主链路 | Modular 递归分割优先级（未配置时继承主链路） |
| `MODULAR_ENABLE_SMALL2BIG` | `true` | 是否启用 Small2Big 上下文扩展 |
| `MODULAR_SMALL2BIG_PREV` | `1` | Small2Big 向前扩展块数 |
| `MODULAR_SMALL2BIG_NEXT` | `1` | Small2Big 向后扩展块数 |
| `MODULAR_CONTEXT_FORMAT` | `simple` | 上下文格式（simple/detailed/json） |

> Modular 递归长文档保护环境变量：`MODULAR_RECURSIVE_CHUNK_MAX_DEPTH`、`MODULAR_RECURSIVE_CHUNK_LONG_DOC_THRESHOLD_TOKENS`、`MODULAR_RECURSIVE_CHUNK_LONG_DOC_WINDOW_TOKENS`、`MODULAR_RECURSIVE_CHUNK_LONG_DOC_OVERLAP_TOKENS`。
> 联动规则：为保证 KG 与向量链路分块一致，`RECURSIVE_CHUNKING_ENABLED=true` 时，Modular 递归切块会自动开启（无需额外设置 `MODULAR_RECURSIVE_CHUNKING_ENABLED`）。

#### QA 例题库配置（可选）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MODULAR_QA_ENABLED` | `false` | QA 例题库总开关 |
| `OPENSEARCH_QA_INDEX_NAME` | `math_rag_qa` | QA 索引基名（运行时自动追加 embedding 标识后缀） |
| `MODULAR_QA_TOP_N` | `3` | 每次查询检索的 QA 例题数 |
| `MODULAR_QA_RETRIEVAL_MODE` | 同 `MODULAR_RETRIEVAL_MODE` | QA 检索模式（hybrid/embedding_only/fulltext_only） |
| `MODULAR_QA_DATA_PATH` | `""` | QA 数据文件路径（JSONL，每行 `{"question":"...","answer":"...","category":"..."}` ） |

> QA 例题库为 OpenSearch 中独立的索引，与 doc 索引共享同一个 HNSW ANN 配置。
> 当 `MODULAR_QA_ENABLED=true` 且 `MODULAR_QUERY_HOOK_ENABLED=true` 时，会在 naive/mix 的 modular 路径中额外检索最相关 QA，将 **question + answer** 拼接到上下文末尾作为参考示例。
>
> 命名策略：`WORKING_DIR` 固定不变；脚本会将当前 embedding 模型标准化为 `storage_tag` 作为 LightRAG `workspace`，并自动拼接到 `OPENSEARCH_INDEX_NAME`、`OPENSEARCH_QA_INDEX_NAME`。这样可在同一 `WORKING_DIR` 下按模型命中对应数据库。

#### Reranker 配置（OpenSearch/Modular 路径）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `RERANKER_ENABLED` | `false` | 是否启用 Reranker |
| `RERANKER_BACKEND` | `legacy_http` | 后端类型（`legacy_http` / `qwen3_vllm_yesno`） |
| `RERANKER_URL` | `""` | Reranker HTTP 服务地址 |
| `RERANKER_API_KEY` | `""` | Reranker 服务鉴权 token（vLLM `--api-key` 对应） |
| `RERANKER_MODEL` | `bge-reranker-v2-m3` | Reranker 模型名 |
| `RERANKER_TOKENIZER` | `""` | Qwen3 reranker tokenizer 路径/模型名 |
| `RERANKER_INSTRUCTION` | web-search 默认指令 | Qwen3 reranker 的 instruction |
| `RERANKER_TOP_N` | `10` | Reranker 返回 top N |
| `RERANKER_SCORE_THRESHOLD` | `0.1` | OpenSearch/Modular rerank 最低分阈值 |
| `RERANKER_MAX_LENGTH` | `1024` | Reranker 最大输入长度 |
| `RERANKER_TIMEOUT` | `10` | HTTP 超时秒数 |

> 上述 `RERANKER_*` 参数用于 Modular(OpenSearch) 路径，也用于构建 `LightRAG.rerank_model_func` 的底层模型连接。  
> 当前已解耦的查询侧控制项：
> - KG 实体/关系 rerank：`KG_RERANK_TOP_K`、`KG_MIN_RERANK_SCORE`
> - KG/mix chunk rerank：`KG_CHUNK_RERANK_TOP_K`、`KG_CHUNK_MIN_RERANK_SCORE`
> - KG 向量召回阈值：`ENTITY_EMBEDDING_SCORE_THRESHOLD`、`KG_CHUNK_EMBEDDING_SCORE_THRESHOLD`

### 实体融合配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `ENTITY_MERGE_METHOD` | `native_merge` | 融合方法（native_merge / embedding_merge） |
| `AUTO_REBUILD_AFTER_MERGE` | `true` | embedding_merge 后是否自动重构 work_dir |
| `MERGE_OUTPUT_DIR` | `{WORKING_DIR}/merge_outputs` | 融合产出目录 |

### 性能配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MAX_PARALLEL_INSERT` | `8` | LLM 并行抽取数 |
| `ENTITY_EXTRACT_MAX_RETRIES` | `0` | 实体抽取异常重试次数 |

---

## 核心函数说明

### `llm_model_func(prompt, system_prompt, ...)`

LLM 调用函数，通过 OpenAI 兼容接口调用 vLLM 服务。被 LightRAG 内部的实体抽取、摘要生成、查询回答等所有阶段使用。

### `modular_naive_query_rewrite(query, ...)`

查询改写函数。当 `MODULAR_QUERY_REWRITE_ENABLED=true` 时，在 naive 检索之前将用户问题改写为更适合检索的形式。通过 `rag.naive_query_rewrite_func` hook 注入到 LightRAG 内部。

### `embedding_func(texts) -> np.ndarray`

Embedding 函数，支持双模式：
- **Ollama 模式**：通过 HTTP API 调用 Ollama 服务（如 qwen3-embedding:0.6b）
- **本地模型模式**：直接加载 transformers 模型推理（支持 SFT 微调模型）

使用 `@wrap_embedding_func_with_attrs` 装饰器附加元数据（维度、模型名、max_token_size），LightRAG 和 ModularNaiveRAG 共用同一个 embedding 函数。

### `initialize_rag() -> LightRAG`

初始化 LightRAG 实例：
1. 创建工作目录
2. 注入数学领域提示词（`prompt.PROMPTS.update(MATH_PROMPTS)`）
3. 构造 `LightRAG` 对象并传入所有配置参数
4. 调用 `rag.initialize_storages()` 初始化存储后端

补充：
- 会基于 `RERANKER_*` 构建异步 `rerank_model_func` 注入 `LightRAG`
- 会通过 `addon_params` 注入查询侧解耦参数（`kg_rerank_top_k`、`kg_min_rerank_score`、`kg_chunk_rerank_top_k`、`kg_chunk_min_rerank_score`、`kg_chunk_embedding_score_threshold`、`entity_embedding_score_threshold`）

### `initialize_modular_naive(rag) -> ModularNaiveRAG | None`

初始化 ModularNaiveRAG 适配器：
1. 构建 config 字典（OpenSearch 连接、检索超参、Reranker、管线开关等）
2. 创建 `ModularNaiveRAG` 实例并初始化 OpenSearch 索引
3. 设置 4 个 hook 到 `rag` 实例：
   - `rag.naive_external_retriever = mnr` — naive 查询委托
   - `rag.naive_external_context_format` — 上下文格式
   - `rag.naive_query_rewrite_func` — 查询改写
   - `rag.naive_qa_context_func` — QA 例题上下文（仅 `MODULAR_QA_ENABLED=true` 且 `MODULAR_QUERY_HOOK_ENABLED=true` 时挂载）
4. 若 `MODULAR_QA_ENABLED=true`，初始化 QA 索引；若 QA 索引为空且 `MODULAR_QA_DATA_PATH` 非空，自动加载 JSONL 数据并索引
5. 如果 OpenSearch doc 索引为空但 LightRAG 已有历史 chunk，自动回填（仅在 `MODULAR_QUERY_HOOK_ENABLED=true` 时执行）

> 说明：hook 挂载在 `naive` 路径；`mix` 模式可复用该 external retriever 作为向量分支（KG 分支仍为原生），是否启用由 `MODULAR_QUERY_HOOK_ENABLED` 决定。QA 例题 hook 在 naive 和 mix 模式的 LLM 回答阶段追加例题上下文。

### `sync_existing_lightrag_chunks_to_modular(rag, mnr, batch_size) -> int`

历史 chunk 回填函数。当 LightRAG 已经构建过知识图谱但 OpenSearch 为空时（如首次启用 ModularNaiveRAG），从 `kv_store_text_chunks.json` 读取 LightRAG 的 text_chunks 数据，按 `full_doc_id` 分组重建 chunk records，然后索引到 OpenSearch。

数据读取策略：优先通过 JSON 文件路径读取（`_file_name`），fallback 到内存 `_data` 属性。

### `filter_graph_entities_by_allowed_types(rag, allowed_types) -> dict`

实体类型白名单过滤（异步函数）。遍历知识图谱中所有实体节点，移除不在白名单中的实体，**同步清理三端存储**：
- `chunk_entity_relation_graph`（GraphML）
- `entities_vdb`（实体向量库）
- `relationships_vdb`（关系向量库）

清理完毕后调用 `index_done_callback()` 持久化。返回统计字典包含：`total_nodes`（图节点总数）、`entity_nodes`（实体节点数）、`kept_entity_nodes`（保留的实体节点数）、`removed_nodes`（移除数）、`kept_nodes`（保留的图节点总数，含非实体节点）。

### `main()`

主流程：
1. `initialize_rag()` — 初始化 LightRAG
2. `initialize_modular_naive(rag)` — 初始化 ModularNaiveRAG（含 hook 注入）
3. 冲突检测 — `SHARED_CHUNK_INDEX_ENABLED` 与 hook 同步互斥
4. 加载文档 → `rag.ainsert(texts)` — 实体抽取 + 图谱构建 + hook 同步 OpenSearch
5. `filter_graph_entities_by_allowed_types()` — 白名单过滤
6. [可选] `entity_merge_pipeline` — 实体融合 + 重构
7. `finally` — 清理 ModularNaiveRAG OpenSearch 连接 + `rag.finalize_storages()`

> `query_math_lightrag.py` 的 `main()` 同样在 `finally` 中清理 ModularNaiveRAG OpenSearch 连接和 LightRAG 资源，与构建脚本保持一致。

---

## 双路 RAG 架构设计

### 分块耦合机制

```
原始文档
    │
    ▼
LightRAG 主切块（递归开启时走递归；否则走固定窗口）
    │
    ├──▶ 大块直接用于：实体/关系抽取 → 知识图谱
    │
    └──▶ 通过 hook 传递给 ModularNaiveRAG
            │
            ▼
        _sub_chunk_records() 二次切块（递归开启时走递归；否则固定窗口）
            │
            ├──▶ 小块索引到 OpenSearch（BM25 + HNSW ANN，含 chunk_uid 字段）
            └──▶ Small2Big 通过 chunk_id 顺序回溯相邻小块恢复上下文
                 排序策略：(原始相关性排名, file_id, chunk_id) 三级排序
                 同一命中组内按文档位置连续，组间按检索相关性优先
```

### 为什么要二次切块？

- **大块（1200 tokens）**：信息密度高，适合实体/关系抽取（LLM 需要足够上下文理解实体间关系）
- **小块（300 tokens）**：粒度细，向量检索更精准（避免长文本中无关内容稀释语义相似度）
- **Small2Big**：检索命中小块后，回溯前后相邻小块，恢复完整上下文供 LLM 生成回答。扩展后按 `(原始相关性排名, file_id, chunk_id)` 三级排序，兼顾相关性优先与上下文连贯性

### Hook 同步机制

LightRAG 的 `ainsert()` 内部在完成文档分块后，检查 `self.naive_external_retriever` 是否存在，如果存在则调用其 `index_chunk_records()` 方法，将分块结果同步到外部检索器。

关键代码位置：`LightRAG-main/lightrag/lightrag.py` L2018-L2057

```python
external_retriever = getattr(self, "naive_external_retriever", None)
if external_retriever is not None and hasattr(external_retriever, "index_chunk_records"):
    chunk_records = [...]  # 从内部 chunks 构建 records
    await external_retriever.index_chunk_records(chunk_records, batch_size=...)
```

每个 chunk record 包含：`content`, `reference`(文件路径), `file_id`(文档ID), `chunk_id`(块序号), `chunk_cnt`(总块数), `chunk_uid`(唯一标识)。这些字段全部持久化到 OpenSearch `_source` 中（包含 `chunk_uid`），供 `operate.py` mix 模式直接读取。

### QA 例题库机制

OpenSearch 中维护两类独立索引：

| 索引 | 默认名称 | 用途 | 字段结构 |
|------|----------|------|----------|
| **doc 索引** | `math_rag_chunks` | 文档切块检索 | `knowledge_content`(文本), `knowledge_content_seg`(BM25), `embedding_*_vec`(向量), `file_id`, `chunk_id`, `chunk_cnt`, `chunk_uid`, `document` |
| **qa 索引** | `math_rag_qa` | 数学例题检索 | `knowledge_content`(**question**), `answer`, `knowledge_content_seg`(BM25), `embedding_*_vec`(向量), `category` |

QA 索引与 doc 索引共享同一套 HNSW ANN + BM25 混合检索管线和 embedding 函数，区别在于：
- **检索目标**：对 question 字段做 BM25 + 向量混合匹配
- **上下文拼接**：将 question + answer 一起拼接到 LLM 上下文末尾
- **启用条件**：`MODULAR_QA_ENABLED=true` 且 `MODULAR_QUERY_HOOK_ENABLED=true`（作为 modular 路径的子能力）

数据加载方式：提供 JSONL 文件路径（`MODULAR_QA_DATA_PATH`），首次初始化时自动索引。格式为每行一个 JSON 对象：
```json
{"question": "已知 f(x)=x²-2x+1，求最小值", "answer": "f(x)=(x-1)²≥0，当 x=1 时取最小值 0", "category": "函数"}
```

---

## LightRAG 侵入点说明

对 LightRAG 源码的修改仅限 2 个文件，均为**增量式 hook**，不修改原有逻辑：

### 1. `lightrag.py` — 插入阶段 chunk 同步 + 查询 hook 注入

**位置**：`ainsert()` 方法内部，文档分块完成后；`aquery_data()` / `aquery_llm()` 中 global_config 构建处

**修改内容**：新增 ~40 行代码，检查 `naive_external_retriever` 属性，如果存在则将分块数据同步到外部检索器。同时在 `aquery_data()` 和 `aquery_llm()` 中将 4 个 hook 属性注入到 `global_config`：
- `naive_external_retriever` — 外部检索器实例
- `naive_query_rewrite_func` — 查询改写函数
- `naive_external_context_format` — 上下文格式
- `naive_qa_context_func` — QA 例题上下文构建函数

**影响**：仅在设置了对应 hook 属性时生效，否则无任何副作用。

### 2. `operate.py` — 查询阶段 external retriever 接入（naive + mix 向量分支）+ KG 候选 rerank

**位置**：`naive_query()` 与 `mix` 模式向量召回分支

**修改内容**：在查询阶段优先检查 `global_config["naive_external_retriever"]`，如果存在则：
1. 执行可选的查询改写（`naive_query_rewrite_func`）
2. naive 模式：调用外部检索器 `build_context()` 生成上下文
3. mix 模式：向量分支优先使用外部检索器命中结果，失败回退原生向量检索
4. QA 例题追加：在 system prompt 格式化前，检查 `global_config["naive_qa_context_func"]`，若存在则调用并将返回的 QA 例题上下文追加到 `context_content` 末尾（naive 两条路径 + mix 模式均支持）
5. KG 实体/关系候选 rerank：在 `_get_node_data()` / `_get_edge_data()` 中对候选进行 rerank，并读取 `addon_params.kg_rerank_top_k` 与 `addon_params.kg_min_rerank_score`
6. KG chunk 融合 rerank：在 `process_chunks_unified()` 中读取 `addon_params.kg_chunk_rerank_top_k`、`addon_params.kg_chunk_min_rerank_score`
7. KG 向量阈值过滤：实体检索读取 `addon_params.entity_embedding_score_threshold`；KG chunk 检索读取 `addon_params.kg_chunk_embedding_score_threshold`
8. mix 上下文去重与裁剪一致性：移除对 `modular_context_blocks` 的二次拼接，避免 OpenSearch 文本重复注入并绕过 token 预算；同时在 chunk 合并阶段实现“vector-only 优先”（vector 命中时不再合并 kg_chunks）

**影响**：当 `MODULAR_QUERY_HOOK_ENABLED=true` 时，`naive` 分支会被外部检索器接管，`mix` 分支优先复用外部检索器做向量召回（失败时回退原生）；关闭时两者都回到原生。当前 `mix` 的 chunks 策略为“vector-only 优先 + kg 回退”，并避免重复注入 OpenSearch 文本。QA 例题仅在 modular 路径启用时追加，作为该路径的可选子功能。KG 的 rerank 截断和阈值独立由 `query` 段参数控制。

---

## 运行指南

### 环境准备

```bash
# 1. 启动 vLLM 服务（LLM 推理）
vllm serve /home/beau/models/qwen3-14b-fp8/ \
    --api-key token-abcd \
    --max-model-len 36864 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching

# 2. 启动 OpenSearch（ModularNaiveRAG 存储）
# 确保 OpenSearch 在 127.0.0.1:9200 运行

# 3. [可选] 启动 Ollama（如果使用 Ollama embedding）
# ollama serve
```

### 构建知识图谱

```bash
cd math_rag/

# 基本运行
python run_math_lightrag.py

# 自定义配置运行
export DOCUMENTS_DIR="/path/to/math/docs"
export DOCUMENT_PATTERN="*.md"
export VLLM_MODEL_NAME="qwen3-14b-fp8"
export MODULAR_NAIVE_CHUNK_TOKEN_SIZE=300
python run_math_lightrag.py
```

```bash
# 启用递归切块（KG + Modular 同时生效）
cd math_rag/
export RECURSIVE_CHUNKING_ENABLED=true
export RECURSIVE_CHUNK_MAX_SIZE=1200
export RECURSIVE_CHUNK_MIN_SIZE=300
export RECURSIVE_CHUNK_SPLIT_LOGIC='["\n\n","\n","。 ","。","；","，",". ","; ",", "," "]'
export MODULAR_RECURSIVE_CHUNKING_ENABLED=true
export MODULAR_RECURSIVE_CHUNK_MAX_SIZE=300
export MODULAR_RECURSIVE_CHUNK_MIN_SIZE=120
python run_math_lightrag.py
```

### 构建 QA 例题库（构建阶段独立于知识图谱）

QA 例题库是 OpenSearch 中独立的索引，可与 LightRAG 知识图谱构建分开执行、单独维护。查询侧是否追加 QA 上下文，取决于 `MODULAR_QA_ENABLED=true` 且 `MODULAR_QUERY_HOOK_ENABLED=true`（作为 modular 路径子能力）。

```bash
cd math_rag/

# 准备 QA 数据文件（JSONL 格式，每行一个 JSON 对象；也支持 .json 数组）
# 格式：{"question": "...", "answer": "...", "category": "..."}

# 导入 QA 数据（增量插入）
python insert_qa_data.py --data-path /path/to/qa.jsonl

# 清空旧索引后重新导入
python insert_qa_data.py --data-path /path/to/qa.jsonl --clear

# 查看当前 QA 索引状态
python insert_qa_data.py --status

# 测试 QA 检索效果
python insert_qa_data.py --test-query "求函数 f(x)=x²-2x+1 的最小值"

# 自定义 embedding 批处理大小
python insert_qa_data.py --data-path qa.jsonl --batch-size 20
```

> 说明：`insert_qa_data.py` 复用 `run_math_lightrag.py` 的 embedding 函数和 OpenSearch 连接配置，无需额外配置。构建完成后，在查询时设置 `MODULAR_QA_ENABLED=true` 即可启用 QA 例题检索。

### 查询测试

```bash
# 交互式查询（默认 hybrid 模式）
python query_math_lightrag.py

# 指定查询模式
python query_math_lightrag.py --mode naive
python query_math_lightrag.py --mode mix

# 单次查询
python query_math_lightrag.py --query "什么是勾股定理？"

# 仅查看检索上下文（调试）
python query_math_lightrag.py --query "二次函数" --context-only
```

---

## 常见问题与排查

### Q1: LightRAG 警告 `summary_length_recommended > summary_max_tokens`

**原因**：`SUMMARY_LENGTH_RECOMMENDED` 默认值大于 `SUMMARY_MAX_TOKENS`

**解决**：确保 `SUMMARY_LENGTH_RECOMMENDED`（默认 400）<= `SUMMARY_MAX_TOKENS`（默认 500）。当前代码已修复此问题。

### Q2: OpenSearch 索引为空但 LightRAG 已有数据

**原因**：首次启用 ModularNaiveRAG 时，历史数据未同步

**解决**：`initialize_modular_naive()` 会自动检测并调用 `sync_existing_lightrag_chunks_to_modular()` 回填。如仍为空，检查 `kv_store_text_chunks.json` 是否存在。

### Q3: `SHARED_CHUNK_INDEX_ENABLED=true` 与 ModularNaiveRAG 冲突

**原因**：共享分块模式将每个 chunk 当作独立文档，破坏 `file_id` 分组，导致 Small2Big 失效

**解决**：当 `MODULAR_QUERY_HOOK_ENABLED=true` 且 ModularNaiveRAG 已初始化时，代码会自动检测冲突并禁用共享分块模式；若 `MODULAR_QUERY_HOOK_ENABLED=false`，则不会触发该自动禁用。推荐保持 `SHARED_CHUNK_INDEX_ENABLED=false`（默认值）。

### Q4: 实体抽取阶段 LLM 超时

**原因**：复杂数学文档的实体抽取 LLM 调用耗时较长

**解决**：增大 `LLM_TIMEOUT`（默认 300s，Worker 超时为 LLM_TIMEOUT × 2 = 600s）。

### Q5: `lightrag` 模块导入报 pylint 警告

**原因**：`sys.path.insert(0, _lightrag_local)` 动态注入路径，静态分析器无法解析

**影响**：仅影响 IDE 提示，不影响运行。可忽略。

### Q6: 如何切换 embedding 模型？

```bash
# 使用 Ollama
export EMBEDDING_MODE="ollama"
export OLLAMA_EMBEDDING_MODEL="qwen3-embedding:0.6b"
export EMBEDDING_DIM=1024

# 使用本地 SFT 模型
export EMBEDDING_MODE="/path/to/your/model"
export EMBEDDING_DIM=1024
```

> 当前实现采用“以空间换效率”：切换模型后 `WORKING_DIR` 保持不变，但会切换到对应 embedding 的 `workspace` 与 OpenSearch 索引后缀。若当前 embedding 未命中已有数据库，会先进行终端二次确认（可配置），确认后仅追加构建当前 embedding 数据库；不会删除任何已有数据库，历史库仅会在你手动删除时变化。

### Q7: 为什么启用了 Modular，但查询结果看起来还是原生？

**原因**：
- `local/global/hybrid` 本来就是原生路径
- 若 `MODULAR_QUERY_HOOK_ENABLED=false`，`naive/mix` 也都会走原生路径
- 若 `MODULAR_QUERY_HOOK_ENABLED=true`，`mix` 仅其“向量分支”优先走 Modular，KG 分支仍为原生；external retriever 失败会自动回退原生向量。并且当前 chunks 策略为：vector 命中时仅保留 OpenSearch chunks，未命中时回退 kg_chunks

**排查**：
1. 检查 `MODULAR_QUERY_HOOK_ENABLED` 是否为 `true`
2. 查询时先用 `--mode naive` 验证 external retriever 已启用
3. 再用 `--mode mix` 验证混合链路
4. 检查启动日志中的 mode backend 映射
5. 若希望初始化失败直接终止，设置 `MODULAR_NAIVE_STRICT_INIT=true`

---

## 数学领域实体类型（13 种）

| 序号 | 类型 | 说明 |
|------|------|------|
| 1 | 数学概念 | 数学研究对象或基本概念的抽象定义性描述 |
| 2 | 数学对象 | 具体数学情境中被研究或操作的实例化对象 |
| 3 | 数学关系 | 作为研究对象的关系概念，描述对象间结构性联系 |
| 4 | 数学性质 | 刻画数学对象状态或特征的客观属性 |
| 5 | 数学公式 | 数学符号表达运算规则或数量关系的形式化表达式 |
| 6 | 数学定理 | 基于明确条件、经严格证明的普遍适用数学命题 |
| 7 | 求解方法 | 解题时采用的具体方法、技巧或操作工具 |
| 8 | 数学思想 | 分析和解决数学问题时的宏观策略性思维理念 |
| 9 | 题目类型 | 按考查目标或解题结构对题目进行的分类 |
| 10 | 数学题目 | 具有完整题干和求解要求的独立文本单元 |
| 11 | 数学答案 | 针对数学题目的解释性回答内容 |
| 12 | 条件 | 对数学对象或问题情境施加的前提假设或约束 |
| 13 | 结论 | 通过数学推理或运算得到的确定结果 |

定义位置：`math_prompt.py` L41-L55（`MATH_ENTITIES` 列表）

---

## 关键依赖版本

| 组件 | 用途 | 备注 |
|------|------|------|
| LightRAG | 知识图谱框架 | 本地部署，`LightRAG-main/` |
| vLLM | LLM 推理 | OpenAI 兼容接口，qwen3-14b-fp8 |
| OpenSearch | 混合检索存储 | BM25 + HNSW ANN（nmslib, cosinesimil）；双索引: doc + qa |
| tiktoken | Token 计数 | `cl100k_base` 编码器 |
| jieba | 中文分词 | 用于 BM25 全文检索 |
| numpy | 向量运算 | embedding 结果处理 |
| torch + transformers | 本地 embedding | 可选，SFT 模型推理 |
| aiohttp | HTTP 异步调用 | Ollama/Reranker 通信 |
