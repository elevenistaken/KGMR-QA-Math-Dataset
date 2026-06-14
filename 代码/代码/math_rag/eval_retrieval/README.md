# 数学 RAG 召回评测工具集

## 1. 概览

本目录包含两个核心脚本：

| 脚本 | 功能 |
|---|---|
| `build_retrieval_testset.py` | 从三类知识源（chunks / QA / KG 实体与关系）抽样，生成 `original_query` 和可选的 `rewritten_query` |
| `eval_recall.py` | 在同源同库上执行检索并评测召回指标（Recall / Precision / F1 / MRR / Hit Rate） |

---

## 2. 测试集构建 (`build_retrieval_testset.py`)

### 2.1 设计目标

每条样本同时提供两种查询：

- `original_query`：从知识源直接构造的原始查询
- `rewritten_query`：由 LLM 改写的语义等价查询（可通过 `--rewrite-temperature` 控制多样性）

在**同一批样本**上可做两轮检索评测（original / rewritten），无需将数据文件扩成两倍。

### 2.2 构建命令

#### 仅 original_query（不调用 LLM）

```bash
cd /home/beau/lightrag/math_rag/eval_retrieval

python build_retrieval_testset.py \
  --samples-per-stage 1000 \
  --output-dir outputs \
  --config-yaml /home/beau/lightrag/math_rag/math_rag.yaml
```

#### original + rewritten（推荐）

```bash
python build_retrieval_testset.py \
  --samples-per-stage 1000 \
  --output-dir outputs_new \
  --config-yaml /home/beau/lightrag/math_rag/math_rag.yaml \
  --rewrite \
  --resample-max-rounds 1 \
  --api-base https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --api-key sk-abeb34d948b94a65989f1294e5dd8bad \
  --model qwen3.5-plus \
  --rewrite-reranker-model bge-reranker-large \
  --rewrite-reranker-url http://127.0.0.1:18001/v1 \
  --rewrite-reranker-key token-abcd \
  --rewrite-reranker-backend vllm_openai_rerank \
  --rewrite-reranker-threshold 0.6 \
  --concurrency 8 \
  --rewrite-temperature 0.3
```

#### 增量补写 rewritten_query

对已有 JSONL 中 `rewritten_query` 为空的条目进行补写：

```bash
python build_retrieval_testset.py \
  --backfill \
  --output-dir outputs_new \
  --config-yaml /home/beau/lightrag/math_rag/math_rag.yaml \
  --api-base https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --api-key sk-abeb34d948b94a65989f1294e5dd8bad \
  --model qwen3.5-plus \
  --rewrite-reranker-model qwen3-reranker-0.6b \
  --rewrite-reranker-url http://127.0.0.1:18001/v1 \
  --rewrite-reranker-key token-abcd \
  --rewrite-reranker-backend vllm_openai_rerank \
  --rewrite-reranker-threshold 0.40 \
  --concurrency 32 \
  --max-retries 3 \
  --rewrite-temperature 3
```

### 2.3 LLM 改写温度 (`--rewrite-temperature`)

| 值 | 行为 | 适用场景 |
|---|---|---|
| `0.0`（默认） | 确定性输出，相同输入产生相同改写 | 可复现的评测基线 |
| `0.1 ~ 0.3` | 轻微多样性，大部分表述一致 | 轻微扰动测试 |
| `0.3 ~ 0.7` | 显著多样性，词汇和句式变化较大 | 测试召回鲁棒性 |
| `> 0.7` | 高随机性，可能偏离原义 | 不推荐，容易产生无关改写 |

建议首次构建使用 `0.0`，后续做鲁棒性测试时可调至 `0.3`。

### 2.4 改写质量校验（Reranker 辅助）

LLM 改写可能产生语义偏离甚至无关的查询（幻觉）。脚本内置两级质量校验：

1. **Reranker 校验（优先）**：通过命令行直接传入 reranker 参数（`--rewrite-reranker-model` / `--rewrite-reranker-url` / `--rewrite-reranker-key` / `--rewrite-reranker-backend` / `--rewrite-reranker-threshold`），计算 `original_query` 与 `rewritten_query` 的语义相似度分数并按阈值判定是否通过。
2. **字符重叠度降级**：若 reranker 不可用，使用字符级重叠度检查（阈值 `0.15`），过滤完全无关的改写。

当启用 `--rewrite` 时，若样本改写未通过校验，不会删除整条样本，而是按缺口触发补采并尝试回填 `rewritten_query`。若多轮补采后仍不足，则保留 `rewritten_query` 为空。

补采控制参数：

- `--resample-max-rounds`：最大补采轮次（默认 `8`，每轮按“缺多少补多少”）

### 2.4.1 同源同库一致性（重要）

为避免 `chunk` 严格命中因索引不一致而失真，测试集构建默认从 `--config-yaml`（默认 `math_rag.yaml`）读取：

- `modular_naive.opensearch.index_name`（chunk 索引模板）
- `modular_naive.qa.index_name`（QA 索引模板）
- `embedding.mode` / `embedding.ollama_model` / `embedding.dim`（用于拼接 embedding 后缀）

并按学段自动替换 `primary/junior/senior`，再按 embedding 配置自动追加索引后缀（`__{storage_tag}`）。  
如需临时覆盖，可使用：

- `--chunk-index-template ...`
- `--qa-index-template ...`

### 2.5 输出结构

```
outputs/
├── retrieval_testset_primary.jsonl
├── retrieval_testset_junior.jsonl
├── retrieval_testset_senior.jsonl
└── build_stats.json
```

每条 JSONL 核心字段：

| 字段 | 说明 |
|---|---|
| `original_query` | 从知识源构造的原始查询 |
| `rewritten_query` | LLM 改写查询（未开启 `--rewrite` 时为空） |
| `evaluation_queries` | 数组，含 `original` / `rewritten` 两个变体 |
| `gold_ids` | 命中判定主键 |
| `source_type` | 来源类型：`chunk` / `qa` / `entity` / `relation` |

### 2.6 抽样来源比例

默认比例（可在脚本 `SOURCE_RATIO` 中修改）：

- `chunk`: 30%
- `qa`: 30%
- `entity`: 20%
- `relation`: 20%

---

## 3. 召回评测 (`eval_recall.py`)

### 3.1 评测原则

同源同库检索：

| source_type | 检索通道 |
|---|---|
| `chunk` | chunks 库（OpenSearch） |
| `qa` | QA 库（OpenSearch） |
| `entity` / `relation` | KG 检索链路（`local` / `global` / `hybrid`） |

### 3.2 命中判定口径

| 指标 | 含义 |
|---|---|
| `StrictHit` | 基于 ID / 锚点严格命中（主指标） |
| `RerankerAssistHit` | 严格未命中时的 reranker 辅助判定（可选） |
| `FinalHit` | `StrictHit OR RerankerAssistHit` |

### 3.3 评测命令

#### 基础评测（仅严格命中）

```bash
cd /home/beau/lightrag/math_rag/eval_retrieval

python eval_recall.py \
  --dataset outputs/retrieval_testset_senior.jsonl \
  --output-dir outputs_eval/senior_strict \
  --k-values 1,3,5,10 \
  --kg-mode hybrid \
  --chunk-retrieval-mode hybrid \
  --qa-retrieval-mode hybrid
```

#### 双查询 + reranker 辅助

```bash
python eval_recall.py \
  --dataset outputs_new/retrieval_testset_primary.jsonl \
  --output-dir outputs_eval_sft/primary_dual_rerank \
  --k-values 1,3,5,10 \
  --use-rewritten \
  --kg-mode hybrid \
  --chunk-retrieval-mode hybrid \
  --qa-retrieval-mode hybrid \
  --enable-reranker-assist \
  --reranker-threshold 0.65 \
  --reranker-threshold-kg 0.60 \
  --sample-offset 0 \
  --max-samples 100 
```

#### 仅评测部分测试集样本

```bash
# 从第 100 条开始，评测 300 条
python eval_recall.py \
  --dataset outputs_new/retrieval_testset_senior.jsonl \
  --output-dir outputs_eval/senior_subset_100_300 \
  --sample-offset 100 \
  --max-samples 300 \
  --k-values 1,3,5,10
```

> 默认 `--sample-offset 0 --max-samples 0`，即全量评测。

### 3.4 评测指标说明

在 `StrictHit / RerankerAssistHit / FinalHit` 基础上输出：

| 指标 | 计算方式 |
|---|---|
| `recall` | `FinalHit` 命中记 `1`，否则 `0` |
| `precise` | 命中记 `1/K`，否则 `0` |
| `f1` | `recall` 与 `precise` 的调和平均 |
| `mrr` | 已知首命中排名时 `1/rank`；命中但排名不可观测时 `0`（不作保守近似） |
| `avg_latency` | 该分组的平均检索延迟（秒） |

> MRR 策略说明：对于 reranker 辅助命中或 KG 场景下排名不可直接获取的情况，MRR 记为 `0` 而非之前的 `1/K` 保守近似，以避免 MRR 随 K 值变化而产生伪波动。

### 3.5 输出文件

```
outputs_eval/xxx/
├── recall_eval_details.jsonl   # 逐条明细（按 query 变体展开）
├── recall_eval_report.json     # 结构化汇总（便于脚本二次分析）
└── recall_eval_report.md       # 可读报告
```

报告 (`recall_eval_report.md`) 包含以下维度的分组统计，每个维度均含 `avg_latency` 列：

| 维度 | 说明 |
|---|---|
| 总体 | 全局汇总 |
| 按 TopK | 不同 K 值下的指标对比 |
| 按来源类型 | `chunk` / `qa` / `entity` / `relation` 各自的指标与延迟 |
| 按查询变体 | `original` vs `rewritten` 的效果对比 |

### 3.6 KG TopK 结果复用（减少冗余检索）

`chunk` / `qa` 检索本身就是一次取 `max_k` 后切片，不会为 `k=1,3,5,10` 重复发起四次检索。

`entity` / `relation`（KG）使用以下优化策略（默认开启）：

1. 先评测 `max_k`
2. 若 `max_k` 未命中 → 更小 `k` 全部推断为未命中，直接跳过
3. 若 `max_k` 命中 → 逐 `k` 独立检索以捕获精确行为

命令行控制：

```bash
# 默认开启
python eval_recall.py ... --kg-topk-reuse

# 关闭（每个 k 独立检索）
python eval_recall.py ... --no-kg-topk-reuse
```

> 当启用 `--enable-reranker-assist` 时，KG 分支仍按逐 k 独立检索执行，同样先查 `max_k` 做快速排除。

### 3.7 Chunk ID 匹配增强

评测时 `chunk` 样本的严格命中依赖 `gold_ids` 与 OpenSearch 返回 `_source` 中 ID 的匹配。脚本会从以下字段提取候选 ID 进行匹配：

- 直接字段：`chunk_uid` / `chunk_id` / `file_id` / `document` / `_id`
- 复合 ID：`{file_id}:{chunk_order_index}` / `{file_id}:{chunk_id}` / `{file_id}:{chunk_idx}`

覆盖多种 ID 格式，避免因索引 schema 差异导致的假阴性。

### 3.8 进度条说明

进度条计数基于**唯一查询变体数**（而非 `查询数 × K 值数`）。例如 12 条测试集 + rewritten = 24 条唯一查询，进度条总量为 24，每个查询处理完成后前进 1 步。

### 3.9 全部命令行参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--dataset` | （必填） | 测试集 JSONL 路径 |
| `--output-dir` | `outputs_eval` | 评测输出目录 |
| `--config-yaml` | `math_rag.yaml` | 配置文件路径 |
| `--sample-offset` | `0` | 从第几条样本开始评测（0 基） |
| `--max-samples` | `0` | 最多评测条数；`<=0` 表示全量 |
| `--use-rewritten` | 关闭 | 同时评测 `rewritten_query` |
| `--kg-mode` | `hybrid` | KG 检索模式：`local` / `global` / `hybrid` |
| `--chunk-retrieval-mode` | `hybrid` | chunk 检索模式：`hybrid` / `embedding_only` / `fulltext_only` |
| `--qa-retrieval-mode` | `hybrid` | QA 检索模式：同上 |
| `--k-values` | `1,3,5,10` | TopK 列表，逗号分隔 |
| `--kg-topk-reuse` | 开启 | KG 场景复用 TopK 减少冗余检索 |
| `--no-kg-topk-reuse` | — | 关闭 KG TopK 复用 |
| `--enable-reranker-assist` | 关闭 | 启用 reranker 辅助命中 |
| `--reranker-threshold` | `0.65` | chunk / QA reranker 阈值 |
| `--reranker-threshold-kg` | `0.60` | KG reranker 阈值 |
| `--reranker-max-length` | `1024` | reranker 最大输入长度 |
