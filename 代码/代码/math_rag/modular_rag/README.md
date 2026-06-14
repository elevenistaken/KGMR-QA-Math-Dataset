# modular_rag

一个参考 `rag_adv4/Code4` 思路整理的模块化 RAG 工程，目标是：

- 提供可拼装组件（BM25、Embedding、Rerank、Query Rewrite、Small2Big、Knowledge Formatter、Answer Trace）。
- 提供两个统一入口：
  - `build_hybrid_index.py`：混合数据库构建/入库入口。
  - `query_entry.py`：统一查询入口。

## 目录结构

```text
modular_rag/
  configs/
    databases.yaml
    models.yaml
    components.yaml
    opensearch_config.json
  data/
    demo_records.jsonl
  modular_rag/
    config.py
    stores.py
    models.py
    retrieval.py
    indexing.py
    pipeline.py
    runtime.py  # 兼容层（保留旧导入路径）
  build_hybrid_index.py
  query_entry.py
  requirements.txt
```

## 1) 安装依赖

```bash
cd modular_rag
pip install -r requirements.txt
```

## 2) 修改配置

- `configs/databases.yaml`：OpenSearch 地址与账号。
- `configs/models.yaml`：segment/embedding/reranker/llm 模型服务。
- `configs/components.yaml`：组件开关与检索参数。

### 2.1) Qwen3-Reranker（vLLM）配置示例

先启动 vLLM（示例）：

```bash
CUDA_VISIBLE_DEVICES=0 \
vllm serve /home/beau/models/qwen3-reranker-0.6b/ \
  --served-model-name qwen3-reranker-0.6b \
  --host 0.0.0.0 \
  --port 18001 \
  --tensor-parallel-size 1 \
  --max-model-len 10000 \
  --gpu-memory-utilization 0.4 \
  --api-key token-abcd
```

然后在 `configs/models.yaml` 的 `reranker` 段使用：

```yaml
reranker:
  enabled: true
  backend: "qwen3_vllm_yesno"
  model: "qwen3-reranker-0.6b"
  tokenizer: "/home/beau/models/qwen3-reranker-0.6b"
  url: "http://127.0.0.1:18001/v1"
  api_key: "token-abcd"
  timeout: 30
  instruction: "Given a web search query, retrieve relevant passages that answer the query"
```

说明：
- `backend=qwen3_vllm_yesno` 时，按官方思路仅比较 `yes/no` 概率并计算相关分。
- `backend=legacy_http` 时，保持旧版 HTTP reranker 协议（`{"result":{"data":[...]}}`）。

## 2.2) 是否要提前启动模型和数据库

需要，默认依赖外部服务可用：

- **必须**：OpenSearch（检索与入库都依赖）。
- **必须**：Embedding 服务（入库与向量检索都依赖）。
- **可选**：Reranker 服务（`enable_rerank=true` 时需要）。
- **可选**：LLM 服务（生成答案/改写 query 时需要）。
- **可本地**：分词器可用 `local://jieba`，无需额外服务。

换句话说：不一定都要“本地启动”，但必须是你机器可访问的地址（本机或远程都行）。

## 3) 统一数据库管理入口

输入支持：`jsonl` 或 `csv`。  
字段建议（最少）：

- `record_type`: `doc` 或 `qa`
- `reference`
- `answer`
- `question`（仅 `qa` 需要）
- `knowledge_type`（可选，默认 text）
- `chunk_id/chunk_cnt`（`doc` 推荐提供）

### 入库

```bash
python build_hybrid_index.py \
  --action ingest \
  --index test_doc \
  --input data/demo_records.jsonl \
  --create-index
```

### 统计

```bash
python build_hybrid_index.py --action count --index test_doc
```

### 删除（新增）

按 `_id` 删除：

```bash
python build_hybrid_index.py \
  --action delete_by_ids \
  --index test_doc \
  --ids 123,456,789
```

按字段删除（单值）：

```bash
python build_hybrid_index.py \
  --action delete_by_field \
  --index test_doc \
  --field file_id \
  --value 12595995740208554032458226108270575107
```

按字段删除（多值）：

```bash
python build_hybrid_index.py \
  --action delete_by_field \
  --index test_doc \
  --field reference \
  --values "A.docx,B.docx"
```

删除整个索引（危险）：

```bash
python build_hybrid_index.py \
  --action delete_index \
  --index test_doc \
  --yes
```

## 4) 统一查询入口

示例命令：

```bash
python query_entry.py \
  --query "什么是混合检索" \
  --indexes test_doc
```

### 查询入口调参（推荐）

支持两种方式：

1) 常用参数直传（更方便）  
2) 通用 `--set key=value`（覆盖任意配置）

示例：直接调检索参数

```bash
python query_entry.py \
  --query "介绍一下small2big" \
  --indexes test_doc \
  --fulltext-topn 50 \
  --embedding-topn 60 \
  --embedding-score-threshold 0.2 \
  --rrf-k 30 \
  --coarse-topn 25 \
  --reranker-topn 8 \
  --small2big-prev 2 \
  --small2big-next 2
```

示例：动态切换模型/服务地址

```bash
python query_entry.py \
  --query "什么是RAG" \
  --indexes test_doc \
  --segment-url local://jieba \
  --embedding-url http://127.0.0.1:9200/Rag/Embedding \
  --embedding-model bge-m3 \
  --reranker-backend qwen3_vllm_yesno \
  --reranker-url http://127.0.0.1:18001/v1 \
  --reranker-model qwen3-reranker-0.6b \
  --reranker-tokenizer /home/beau/models/qwen3-reranker-0.6b \
  --reranker-api-key token-abcd \
  --llm-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --llm-model qwen2.5-32b-instruct \
  --llm-api-key "$DASHSCOPE_API_KEY"
```

示例：通用覆盖（任意配置键）

```bash
python query_entry.py \
  --query "那它优势呢" \
  --indexes test_doc \
  --set component.pipeline.enable_query_rewrite=true \
  --set component.pipeline.enable_small2big=true \
  --set component.retrieval.hybrid.coarse.rrf_k=10
```

查看最终生效配置：

```bash
python query_entry.py --print-effective-config
```

多轮历史（可选）：

```bash
python query_entry.py \
  --query "那它的优势呢" \
  --indexes test_doc \
  --history '[{"question":"什么是混合检索","answer":"..."}]'
```

## 5) 组件拼装说明

`configs/components.yaml` 中可以按需开关：

- `enable_query_rewrite`
- `enable_rerank`
- `enable_small2big`
- `enable_knowledge_formatter`
- `enable_answer_trace`

`build_hybrid_index.py` 同样支持上述调参参数和 `--set`，便于你在不同 embedding/segment 服务间快速切换入库策略。

## 说明

- 当前是“完整可扩展骨架 + 双统一入口”，便于你按业务继续加 Prompt、引用格式、多索引路由和 API 服务层。
- 若你想进一步变成 HTTP 服务，可在此基础上新增 FastAPI `app.py`，复用 `runtime.py` 的 `build_bundle()` 与 `run_query()`。

