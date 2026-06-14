# Entity Merge Pipeline 说明文档

## 快速调用（手动命中当前 embedding 数据库）

> 适用场景：你在同一 `WORKING_DIR` 下维护多个 embedding 的 workspace，需要确保 `entity_merge_pipeline.py` 处理的是“当前 embedding 对应的已构建库”。

```bash
# 1) 进入目录
cd /home/beau/lightrag/math_rag

# 2) 指向当前 embedding 的 workspace 子目录（关键）
#    示例：/home/beau/lightrag/test_rag/test_kg/qwen3_embedding_0_6b_1024
python entity_merge_pipeline.py \
  --mode merge_rebuild \
  --working-dir "/你的WORKING_DIR/你的EMBEDDING_WORKSPACE"
```

```bash
# 可选：显式指定 GRAPH_PATH（当你希望强制绑定具体 graphml 文件时）
export GRAPH_PATH="/你的WORKING_DIR/你的EMBEDDING_WORKSPACE/graph_chunk_entity_relation.graphml"
python entity_merge_pipeline.py \
  --mode merge_rebuild \
  --working-dir "/你的WORKING_DIR/你的EMBEDDING_WORKSPACE"
```

```bash
# 只做聚类与别名导出（不改工作目录）
python entity_merge_pipeline.py \
  --mode merge_only \
  --working-dir "/你的WORKING_DIR/你的EMBEDDING_WORKSPACE"
```

```bash
# 仅应用已有 merge_outputs 到当前 workspace（不重新跑 merge）
python entity_merge_pipeline.py \
  --mode rebuild_only \
  --working-dir "/你的WORKING_DIR/你的EMBEDDING_WORKSPACE"
```

---

本文档对应当前实现：`math_rag/entity_merge_pipeline.py`。  
目标是为 LightRAG 数学图谱做实体消岐（embedding 召回 + LLM 严格判别），并在需要时把合并结果重建回工作目录（图谱 + 向量库 + 关系索引）。

---

## 1. 能解决什么问题

- 同一实体被多种写法重复抽取（同义、别名、表达式差异）
- 图谱节点过多导致关系分散，检索命中变差
- 已有 `work_dir` 需要离线重跑消岐，不想重新抽取全部文档

---

## 2. 两种使用方式

- `merge_only`：仅生成合并结果，不改原工作目录数据
- `merge_rebuild` / `rebuild_only`：把合并结果应用到 `work_dir`，原位重建

典型场景：
- 构建完成后自动接入（在 `run_math_lightrag.py` 中触发）
- 对历史 `work_dir` 离线重融合与重嵌入

---

## 3. 全流程（核心算法）

### 3.1 实体读取与过滤

- 从 `graph_chunk_entity_relation.graphml` 读取实体节点
- 仅保留白名单实体类型（`MATH_ENTITIES`）
- 读取并标准化实体元信息：`entity_id`、`description`、`chunk/source/doc` 等
- ID 字段清洗会过滤空值与空字面量（如 `None/null`），避免污染 `citation_index` 与 traceability 索引

### 3.2 候选召回（Embedding Top-K）

- 按 `entity_type` 分桶
- 每桶内计算 embedding，相似度使用余弦
- embedding 文本仅使用 `entity_name + description`，不再重复拼接 `entity_type`（避免分桶先验被重复注入）
- 每个实体仅取 Top-K 近邻（`MERGE_TYPE_RECALL_TOPK`）
- 得到候选 pair，避免全量 `O(n^2)` 比较

### 3.3 阈值预筛

- `sim < MERGE_EMBED_LOW`：直接 reject
- `sim >= MERGE_EMBED_LOW`：进入 LLM
- 当前策略不做高阈值自动合并（最终都由 LLM 判定）
- Stage2 的 reject 会被严格用于 Stage3 调度过滤：仅 `llm_pending` pair 会进入 LLM，避免无关比较导致的成本膨胀

### 3.4 连通子图 + 分层 LLM 调度

- 以候选 pair 构建阈值图（阈值与 `MERGE_EMBED_LOW` 统一）
- 取连通分量后，按组件做滚动锚点判别
- 大组件按 `MERGE_MAX_COMPONENT_NODES` 拆 chunk（Layer-1）
- 再抽每个 chunk 的桥接节点做跨 chunk 判别（Layer-2）

> 说明：连通子图是“LLM 调度策略”，不是候选召回的唯一做法；目的是减少无效比较和降低调用成本。

### 3.5 LLM 判别、ID 校正与二次重试

- LLM 输入包含 `entity_name + entity_id + description`
- 结果优先按 `entity_id` 解析（`相似实体ID/不相似实体ID`）
- 若缺失 ID 才回退到实体名映射，且仅在“名称唯一映射一个 ID（无重名）”时生效
- 对 `invalid/missing/dup/parse_error` 做 schema 修复并记录 unresolved 节点，不在组内立即 retry
- Stage3 采用两轮策略：
  - `pass1`：全量连通子图判别
  - `pass2`：**仅对 LLM 输出有问题的节点做重试**，触发条件包括：LLM API 调用完全失败（网络/超时）、JSON 解析失败（`parse_error`）、LLM 漏分实体（`missing`）、输出无效 ID（`invalid_id`）、跨组重复（`duplicate`）。pass1 中正常完成的合并/拒绝不会进入 pass2
  - pass2 保留完整子图结构用于分块和排序，但仅为「锚点或候选中至少一方是 unresolved」的 pair 生成 LLM 任务
- 两轮合并策略：`pass1` 已成立的 merge 关系保留；`pass2` 仅补充 pass1 中因错误未能判定的实体，不回滚 `pass1` 已合并结果
- LLM 异常时保守处理：该组候选默认不合并，但标记为 unresolved 以供 pass2 重试

### 3.6 聚类与 canonical 选择

- 将 LLM 判定“相似”的 pair 用并查集聚类
- canonical 优先使用 LLM 给出的簇内类别名（支持 `normalize_name` 模糊匹配回退）；否则按图度与名称规则回退
- 每个合并簇会生成新的稳定实体 ID：`merged_entity_id`（`mrg-ent-` 前缀）
- rebuild 后图节点仍只有 `entity_id` 字段；合并簇的 `entity_id` 会写入对应 `merged_entity_id`
- 输出：
  - `merge_clusters.json`
  - `alias_map.json`

### 3.7 消岐后可追溯 ID 体系（用于引用）

- 保持 LightRAG 原生语义：图节点/边 `source_id` 仍是 `chunk_id`（可能是 `<SEP>` 拼接）
- 额外输出离线追溯索引：
  - `entity_traceability_map.json`
  - `citation_index.json`
- `entity_traceability_map.json` 记录：
  - `final_entity_id`（最终实体主键）
  - `entity_trace_id`（追溯 ID，`trace-ent-` 前缀）
  - `member_names/member_entity_ids`
  - `source_chunk_ids/source_doc_ids`
  - `citation_ids`
- `citation_index.json` 记录 `citation_id -> {chunk_id, doc_id, file_path}`，用于回答时做证据回链

---

## 4. 关系重定向与重建策略（重点）

当执行 `rebuild_only` 或 `merge_rebuild` 时：

- 每条旧边 `(u, v)` 映射为 `(alias(u), alias(v))`
- 重建图容器保持与原图一致（`Graph/DiGraph/MultiGraph/MultiDiGraph`），避免无意改变图类型语义
- 如果映射后是自环（同一节点），**直接丢弃**
- 非自环边按新端点聚合：
  - `weight` 累加
  - `description` 保序去重合并；`keywords/source_id/file_path` 排序去重合并

同时重建：

- `graph_chunk_entity_relation.graphml`
- `vdb_entities.json`
- `vdb_relationships.json`
- `kv_store_full_entities.json`（实体名映射）
- `kv_store_full_relations.json`（关系对映射，去自环后去重；有向图保留双向关系方向）

这保证“实体数减少 + 关系重定向到 canonical”，不会出现“只并实体不改关系”的问题。

---

## 5. 输入输出

### 输入（默认）

- `graph_chunk_entity_relation.graphml`（位于 `WORKING_DIR`）

### 合并结果输出目录（默认）

- `MERGE_OUTPUT_DIR`，默认 `WORKING_DIR/merge_outputs`

### 输出文件

- `stage_pairs_scored.json`：候选 pair 与 embedding 分数
- `llm_decisions.json`：LLM 分组判别结果
- `connected_subgraphs.json`：连通子图信息
- `node_component_map.json`：节点到组件映射
- `merge_clusters.json`：合并簇、canonical、`merged_entity_id`、融合描述
- `alias_map.json`：别名映射
- `entity_traceability_map.json`：最终实体到成员/文档/引用的追溯索引
- `citation_index.json`：引用 ID 到 chunk/doc/file 的反查索引
- `summary.json`：本次 merge 统计
- `rebuild_summary.json`：重建统计（仅 rebuild 模式）
- `kg_change_evaluation.json`：消岐前后图结构评测结果（仅 rebuild 模式）

`summary.json` 额外包含两轮调度指标：
- `llm_pass1_group_count`
- `llm_pass2_group_count`
- `llm_pass2_node_count`

`rebuild_summary.json` 额外包含：
- `kg_change_evaluation`：与 `kg_change_evaluation.json` 相同的评测对象

消岐前后图指标评测（在 `rebuild_only/merge_rebuild` 执行）：
- `Graph Density`（`graph_density`）：图密度，反映边连接紧密程度
- `Average Degree`（`average_degree`）：平均度，等于所有节点度数之和除以节点数
- `Largest Connected Component`（`largest_connected_component`）：最大连通分量节点数（按无向连通性计算）

评测结果同时给出：
- `before`：消岐前指标
- `after`：消岐后指标（含可选孤立点裁剪后）
- `delta`：绝对变化值（`after - before`）
- `delta_ratio`：相对变化比例（`delta / before`，`before=0` 时为 `null`）

---

## 6. 运行方式

```bash
# 默认：仅跑融合，输出 merge_outputs
python /home/beau/lightrag/math_rag/entity_merge_pipeline.py

# 显式仅融合
python /home/beau/lightrag/math_rag/entity_merge_pipeline.py --mode merge_only --working-dir /path/to/work_dir

# 仅重建（要求 merge_outputs 已存在）
python /home/beau/lightrag/math_rag/entity_merge_pipeline.py --mode rebuild_only --working-dir /path/to/work_dir --output-dir /path/to/work_dir/merge_outputs

# 一键：融合 + 原位重建
python /home/beau/lightrag/math_rag/entity_merge_pipeline.py --mode merge_rebuild --working-dir /path/to/work_dir
```

也可以在 Python 中作为库调用（`main()` 接受可选路径参数，不再依赖全局变量）：

```python
from entity_merge_pipeline import main, rebuild_workdir_from_merge_outputs

# 仅融合
await main(working_dir="/path/to/work_dir", output_dir="/path/to/output")

# 融合 + 重建
await main(working_dir="/path/to/work_dir")
await rebuild_workdir_from_merge_outputs(working_dir="/path/to/work_dir", output_dir="/path/to/output")
```

---

## 7. 与 `run_math_lightrag.py` 的集成

`run_math_lightrag.py` 支持：

- `ENTITY_MERGE_METHOD=native_merge`
  - 仅原生流程，不执行本 pipeline
- `ENTITY_MERGE_METHOD=embedding_merge`
  - 构建后执行本 pipeline

可选参数：

- `AUTO_REBUILD_AFTER_MERGE=true|false`（默认 true）
- `MERGE_OUTPUT_DIR=/path/to/work_dir/merge_outputs`

兼容旧开关：`AUTO_ENTITY_MERGE_AFTER_BUILD=true` 会强制使用 `embedding_merge`。

---

## 8. 关键环境变量

### 路径

- `WORKING_DIR`
- `GRAPH_PATH`
- `MERGE_OUTPUT_DIR`
- `MERGE_PIPELINE_MODE`（等价于 CLI 的 `--mode`）

### LLM

- `VLLM_API_BASE`
- `VLLM_API_KEY`
- `VLLM_MODEL_NAME`
- `LLM_MAX_TOKENS`
- `LLM_MAX_ASYNC`

### Embedding（与 `run_math_lightrag.py` 保持一致）

- `EMBEDDING_MODE`：`ollama` 或本地模型路径
- `OLLAMA_HOST`
- `OLLAMA_EMBEDDING_MODEL`
- `LOCAL_EMBEDDING_DEVICE`：`auto/cuda/cpu`
- `MAX_EMBED_TOKENS`
- `LOCAL_EMBEDDING_MAX_LENGTH`
- `EMBEDDING_DIM`
- `USE_CUSTOM_DIMENSIONS`
- `EMBEDDING_BATCH_SIZE`

### 候选与分组

- `MERGE_TYPE_RECALL_TOPK`
- `MERGE_EMBED_LOW`
- `MERGE_LLM_GROUP_SIZE`
- `MERGE_LLM_COMPONENT_WINDOW`
- `MERGE_MAX_COMPONENT_NODES`
- `MERGE_BRIDGE_NODES_PER_CHUNK`

### 描述长度

- `MERGE_LLM_DESC_MAX_CHARS`
- `MERGE_MAX_DESC_CHARS`
- `MERGE_MERGED_DESC_TRUNCATE_BUFFER`

---

## 9. 推荐起始参数

```bash
MERGE_EMBED_LOW=0.84
MERGE_TYPE_RECALL_TOPK=24
MERGE_LLM_GROUP_SIZE=12
MERGE_LLM_COMPONENT_WINDOW=10
MERGE_MAX_COMPONENT_NODES=60
MERGE_BRIDGE_NODES_PER_CHUNK=3
```

调参建议：

- 误并偏多：提高 `MERGE_EMBED_LOW`，减小 `MERGE_LLM_GROUP_SIZE`
- 漏并偏多：降低 `MERGE_EMBED_LOW`，提高 `MERGE_TYPE_RECALL_TOPK`
- LLM 压力大：减小 `MERGE_MAX_COMPONENT_NODES` 与 `MERGE_LLM_COMPONENT_WINDOW`

---

## 10. 注意事项

- `merge_only` 不修改工作目录，只产出结果文件
- `rebuild_only/merge_rebuild` 会直接改写 `work_dir` 内图与向量库，建议先备份
- rebuild 阶段默认会删除孤立节点（`PRUNE_ISOLATED_NODES_AFTER_MERGE=true`）；可用 `--no-prune-isolated-nodes-after-merge` 关闭
- 若 merge 阶段未召回到候选 pair，也会产出空的 `alias_map.json` / `merge_clusters.json` 等结果文件，`merge_rebuild` 可继续执行
- LLM 失败或 schema 不可靠时采用保守策略（先不并入，交给 pass2 再判断），避免误并扩散
- `source_id` 按 LightRAG 原生定义表示 chunk 引用（非 doc_id）；doc 级追溯通过 `kv_store_text_chunks.json` 的 `full_doc_id` 回填

---

## 11. 引用与溯源建议

- 在回答中建议引用 `citation_id`（而不是直接暴露 chunk_id）
- 通过 `citation_index.json` 反查证据定位：`citation_id -> chunk_id -> doc_id/file_path`
- 通过 `entity_traceability_map.json` 可审计一个最终实体来自哪些原始成员与证据分片

