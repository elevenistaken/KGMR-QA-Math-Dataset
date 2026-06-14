# insert_qa_data 使用说明

```bash
cd /home/beau/lightrag/math_rag && EMBEDDING_MODE="/home/beau/train_embedding/merged_qwen3_embedding_sft" EMBEDDING_DIM="1024" OPENSEARCH_QA_INDEX_NAME="math_primary_rag_qa" python insert_qa_data.py --data-path "./filtered_data/primary_merged_markdown_checked.json"
```
数据量
junior_markdown_checked.json：8152
junior_merged_markdown_checked.json：17359
primary_markdown_checked.json：4794
primary_merged_markdown_checked.json：11776
senior_markdown_checked.json：16087
senior_merged_markdown_checked.json：34803

本文档说明如何使用 `math_rag/insert_qa_data.py` 将数学例题问答导入 OpenSearch 的 QA 索引。

---

## 1. 脚本作用

`insert_qa_data.py` 用于把 QA 数据单独导入 QA 索引，供 `naive/mix` 查询模式拼接例题上下文使用。  
它独立于知识图谱构建流程，可单独执行。

---

## 2. 基本调用方式

建议在 `math_rag` 目录执行：

```bash
cd /home/beau/lightrag/math_rag
python insert_qa_data.py --data-path ./filtered_data/junior_markdown_checked.json
```

常用命令：

```bash
# 仅查看 QA 索引状态
python insert_qa_data.py --status

# 导入前先清空 QA 索引
python insert_qa_data.py --data-path ./filtered_data/junior_markdown_checked.json --clear

# 指定 embedding 批大小
python insert_qa_data.py --data-path ./filtered_data/junior_markdown_checked.json --batch-size 20

# 测试检索
python insert_qa_data.py --test-query "如何化简二次根式"
```

---

## 3. 数据文件格式要求

脚本支持两类文件：

- `.json`：一个 JSON 数组（也兼容单个 JSON 对象）
- `.jsonl`：每行一个 JSON 对象

### 3.1 推荐格式（数学例题）

```json
[
  {
    "query": "如何化简二次根式 sqrt{75x^3y^2}",
    "response": "先分解为 25*3*x^2*x*y^2，最后得到 5xy*sqrt{3x}",
    "category": "二次根式"
  }
]
```

### 3.2 兼容格式（标准 QA）

```json
[
  {
    "question": "如何化简二次根式 sqrt{75x^3y^2}",
    "answer": "先分解为 25*3*x^2*x*y^2，最后得到 5xy*sqrt{3x}",
    "category": "二次根式"
  }
]
```

### 3.3 字段映射规则

脚本会自动归一化字段：

- 问题字段优先级：`question` > `query` > `q`
- 答案字段优先级：`answer` > `response` > `a`
- 类别字段优先级：`category` > `subject` > `topic` > `grade`

其中：

- `question/query` 至少要有一个（必填）
- `answer/response` 可为空（建议填写）
- `category` 可选

---

## 4. 如何指定数据文件目录与路径

`--data-path` 支持绝对路径和相对路径。

### 4.1 使用绝对路径

```bash
python insert_qa_data.py --data-path /home/beau/lightrag/math_rag/filtered_data/junior_markdown_checked.json
```

### 4.2 使用相对路径（相对于当前工作目录）

```bash
cd /home/beau/lightrag/math_rag
python insert_qa_data.py --data-path ./filtered_data/junior_markdown_checked.json
```

如果提示“文件不存在”，优先检查：

- 当前终端所在目录（`pwd`）
- `--data-path` 是否写成了错误的相对路径
- 文件后缀是否正确（`.json` / `.jsonl`）

---

## 5. 如何指定插入的 OpenSearch index 名称

QA 索引名不是在 `insert_qa_data.py` 命令行里直接传入，而是来自 `run_math_lightrag.py` 读取的配置（支持环境变量覆盖）。

### 5.1 方式一：修改 `math_rag.yaml`（推荐）

编辑 `math_rag/math_rag.yaml`：

```yaml
modular_naive:
  qa:
    enabled: true
    index_name: "math_junior_rag_qa"
```

然后执行导入命令即可。

### 5.2 方式二：使用环境变量覆盖

```bash
export OPENSEARCH_QA_INDEX_NAME="math_junior_rag_qa"
python insert_qa_data.py --data-path ./filtered_data/junior_markdown_checked.json
```

### 5.3 重要说明：索引名后缀会自动拼接

系统会根据 embedding 标识自动给 index 加后缀（格式类似 `__xxx`），避免不同 embedding 版本互相覆盖。  
例如你设置基础名为 `math_junior_rag_qa`，实际使用的索引可能是：

`math_junior_rag_qa__qwen3_embedding_0_6b_1024`

可通过以下命令确认最终索引名：

```bash
python insert_qa_data.py --status
```

输出中的 `qa_index_name` 即当前实际写入的索引。

### 5.4 如何修改使用的 embedding 模型

`insert_qa_data.py` 使用的 embedding 配置来自 `run_math_lightrag.py`（其来源是 `math_rag.yaml` + 环境变量覆盖）。

可改的核心参数：

- `embedding.mode`：`ollama` 或本地模型路径
- `embedding.ollama_model`：当 `mode=ollama` 时生效
- `embedding.dim`：向量维度

#### 方式一：在 `math_rag.yaml` 修改（推荐）

```yaml
embedding:
  mode: "ollama"
  ollama_model: "qwen3-embedding:4b"
  dim: 1024
```

如果使用本地 embedding 模型：

```yaml
embedding:
  mode: "/home/beau/models/my_embedding_model"
  dim: 1024
```

#### 方式二：用环境变量临时覆盖

```bash
# 使用 ollama embedding
export EMBEDDING_MODE="ollama"
export OLLAMA_EMBEDDING_MODEL="qwen3-embedding:0.6b"
export EMBEDDING_DIM="1024"

python insert_qa_data.py --data-path ./filtered_data/junior_markdown_checked.json
```

或：

```bash
# 使用本地 embedding 模型路径
export EMBEDDING_MODE="/home/beau/models/my_embedding_model"
export EMBEDDING_DIM="1024"

python insert_qa_data.py --data-path ./filtered_data/junior_markdown_checked.json
```

#### 修改 embedding 后的注意事项

- embedding 变更会导致索引后缀变化（`__...`），通常会写入一个“新索引”。
- 建议在新配置下重新导入 QA 数据，避免旧索引和新索引混用。
- 可用 `python insert_qa_data.py --status` 查看当前生效的 `qa_index_name` 与文档数。

---

## 6. 一次完整示例

```bash
cd /home/beau/lightrag/math_rag

# 可选：指定 QA 索引基础名
export OPENSEARCH_QA_INDEX_NAME="math_junior_rag_qa"

# 清空并导入
python insert_qa_data.py \
  --data-path ./filtered_data/junior_markdown_checked.json \
  --clear \
  --batch-size 20

# 查看状态
python insert_qa_data.py --status

# 试查一条
python insert_qa_data.py --test-query "若 sqrt{a-3} + sqrt{2-b} = 0，如何求值？"
```

---

## 7. 常见问题

### Q1：导入后是 0 条记录？

通常是输入数据缺少 `question/query` 字段，或 JSON 结构不合法。  
先抽样检查原文件前几条是否包含 `query` 或 `question`。

### Q2：为什么我配置了 index 名称，最终看到的名字不完全一致？

因为会自动拼接 embedding 后缀（`__...`），这是预期行为。

### Q3：`qa.enabled` 为 `false` 会影响导入吗？

该脚本会直接初始化 QA 索引并导入数据；但在主查询流程中是否启用 QA 召回，仍受 `modular_naive.qa.enabled` 控制。

### Q4：改了 embedding 模型后，为什么检索不到之前导入的数据？

因为 embedding 改动后通常会切到新的带后缀索引。请在新 embedding 配置下重新导入 QA 数据，或切回原 embedding 配置。

