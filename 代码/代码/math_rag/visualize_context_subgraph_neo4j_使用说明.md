# visualize_context_subgraph_neo4j 使用说明

## 快速开始（复制即用）

### 1) 不依赖 Neo4j，直接输出 PNG（推荐）

```bash
python math_rag/visualize_context_subgraph_neo4j.py \
  --query "一个棱长为30厘米的立方体铁块，从8个角各去掉一个棱长10厘米的立方体铁块。然后放入一个底面积为2500平方厘米，原本盛有20厘米水的容器。放入后水位是多少厘米" \
  --mode mix \
  --no-neo4j \
  --output "math_rag/output/xxx.png" \
  --font-path "/home/beau/lightrag/math_rag/NotoSansCJKsc-Regular.otf"
```

### 2) 控制绘图规模（实体/关系数量）

```bash
python math_rag/visualize_context_subgraph_neo4j.py \
  --query "空间几何体体积与容积关系" \
  --mode mix \
  --no-neo4j \
  --output "math_rag/output/limited_graph.png" \
  --font-path "/home/beau/lightrag/math_rag/NotoSansCJKsc-Regular.otf" \
  --max-entities 20 \
  --max-relationships 30
```

### 3) 主模式无结果时自动回退重试

```bash
python math_rag/visualize_context_subgraph_neo4j.py \
  --query "你的问题" \
  --mode mix \
  --fallback-modes "hybrid,global,local" \
  --no-neo4j \
  --output "math_rag/output/fallback_graph.png"
```

---

本文档说明如何使用 `math_rag/visualize_context_subgraph_neo4j.py`：

- 输入：查询文本（`--query`）
- 输入：图谱输出路径（`--output`，HTML）
- 过程：基于 LightRAG `context-only` 结构化召回结果构建子图
- 输出：优先写入 Neo4j 后导出 HTML；Neo4j 不可用时自动降级直接导出 HTML

---

## 1. 脚本能力

脚本会按以下流程执行：

1. 复用 `run_math_lightrag.py` 初始化链路（与查询脚本配置一致）。
2. 通过 `aquery_data` + `only_need_context=True` 获取结构化召回数据：
   - `entities`
   - `relationships`
   - `chunks`
   - `references`
3. 默认尝试将本次查询召回的实体/关系写入 Neo4j（按 `subgraph_id` 隔离）。
4. 若 Neo4j 不可用（例如连接拒绝），自动降级为“直接基于召回结果导出 HTML”。
5. 额外生成一个同名 `.json` 文件记录统计与 references。

---

## 2. 前置条件

### 2.1 已完成图谱构建与查询环境

- 已可正常运行 `query_math_lightrag.py`。
- `math_rag/math_rag.yaml` 中 LLM / Embedding / 检索配置可用。

### 2.2 Neo4j（可选）

默认连接参数：

- URI: `bolt://127.0.0.1:7687`
- 用户名: `neo4j`
- 密码: `12345678`

可通过命令行参数或环境变量覆盖（见下文）。
如果你不想依赖 Neo4j，可使用 `--no-neo4j` 直接导出 HTML。

### 2.3 Python 依赖

如果缺少 neo4j 驱动，请安装：

```bash
pip install neo4j
```

---

## 3. 命令行参数

```bash
python math_rag/visualize_context_subgraph_neo4j.py [参数]
```

| 参数 | 必填 | 默认值 | 说明 |
|---|---|---|---|
| `--query`, `-q` | 是 | 无 | 查询文本 |
| `--output`, `-o` | 是 | 无 | 输出 HTML 路径 |
| `--mode`, `-m` | 否 | `mix` | 检索模式：`local/global/hybrid/naive/mix` |
| `--neo4j-uri` | 否 | `bolt://127.0.0.1:7687` | Neo4j 地址 |
| `--neo4j-user` | 否 | `neo4j` | Neo4j 用户名 |
| `--neo4j-password` | 否 | `12345678` | Neo4j 密码 |
| `--no-neo4j` | 否 | `false` | 不写入 Neo4j，直接基于召回结果导出 HTML |

---

## 4. 运行示例

## 4.1 最小示例

```bash
python math_rag/visualize_context_subgraph_neo4j.py \
  --query "一个棱长为30厘米的立方体铁块，从8个角各去掉一个棱长10厘米的立方体铁块。然后放入一个底面积为2500平方厘米，原本盛有20厘米水的容器。放入后水位是多少厘米" \
  --output "math_rag/output/retrieved_subgraph.html"
```

## 4.2 指定检索模式

```bash
python math_rag/visualize_context_subgraph_neo4j.py \
  --query "棱柱和棱锥体积公式有什么关系" \
  --mode hybrid \
  --output "math_rag/output/volume_subgraph.html"
```

## 4.3 指定 Neo4j 连接参数

```bash
python math_rag/visualize_context_subgraph_neo4j.py \
  --query "空间几何体的体积公式" \
  --output "math_rag/output/geo_subgraph.html" \
  --neo4j-uri "bolt://127.0.0.1:7687" \
  --neo4j-user "neo4j" \
  --neo4j-password "your_password"
```

## 4.4 不依赖 Neo4j 直接出图（推荐兜底）

```bash
python math_rag/visualize_context_subgraph_neo4j.py \
  --query "空间几何体体积与容积关系" \
  --mode mix \
  --no-neo4j \
  --output "math_rag/output/retrieved_subgraph_direct.html"
```

---

## 5. 输出结果说明

假设你指定：

- `--output math_rag/output/retrieved_subgraph.html`

则会得到：

1. `math_rag/output/retrieved_subgraph.html`
   - 可交互图谱页面（拖拽、缩放、悬停显示信息）。
2. `math_rag/output/retrieved_subgraph.json`
   - 记录查询、模式、`subgraph_id`、实体边数量统计、references。

终端会打印：

- `subgraph_id`
- 导出来源 `export_source`（`neo4j` 或 `retrieval-data`）
- Neo4j 写入节点/边数量（降级模式下为 0）
- HTML 和 JSON 输出路径
- 可直接在 Neo4j Browser 执行的查询语句（仅 `export_source=neo4j` 时打印）

---

## 6. 在 Neo4j 中查看该子图

仅当本次导出来源为 `neo4j` 时可用。

脚本会为每次查询生成唯一 `subgraph_id`，可用以下 Cypher 查看：

```cypher
MATCH (n:RetrievedEntity {subgraph_id: '你的subgraph_id'})
      -[r:RETRIEVED_REL {subgraph_id: '你的subgraph_id'}]->
      (m:RetrievedEntity {subgraph_id: '你的subgraph_id'})
RETURN n, r, m
```

说明：

- 节点标签：`RetrievedEntity`
- 关系类型：`RETRIEVED_REL`
- 查询会话节点：`RetrievedSubgraph`

---

## 7. 常见问题排查

### 7.1 `ModuleNotFoundError: No module named 'neo4j'`

安装依赖：

```bash
pip install neo4j
```

### 7.2 连接 Neo4j 失败（认证/端口）

- 检查 Neo4j 是否启动。
- 确认 `--neo4j-uri`、`--neo4j-user`、`--neo4j-password` 正确。
- 若暂时不需要 Neo4j，可直接添加 `--no-neo4j`，脚本会直接导出 HTML 图。

### 7.3 提示“召回没有实体/关系，无法绘制”

- 该查询在当前模式下可能只召回 chunk（尤其 `naive` 模式常见）。
- 尝试改用 `--mode mix` 或 `--mode hybrid`。
- 可先用 `query_math_lightrag.py --context-only` 验证召回结构。

### 7.4 输出 HTML 打开为空图

- 查看同名 `.json` 的 `counts` 字段是否有实体和关系。
- 若 `export_source=neo4j`，可在 Neo4j Browser 用 `subgraph_id` 执行查询确认写入。
- 若 `export_source=retrieval-data`，说明本次是直接由召回结果绘图，不依赖 Neo4j。

---

## 8. 推荐实践

- 优先使用 `mix` 模式，通常可获得较完整实体-关系子图。
- 对同一问题可用不同模式各跑一次，比较子图覆盖差异。
- 将输出 HTML 归档到固定目录，便于回溯召回质量。
