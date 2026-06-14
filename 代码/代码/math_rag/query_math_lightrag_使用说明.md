# query_math_lightrag 使用说明

本文说明如何使用 `query_math_lightrag.py` 进行查询测试（含当前已合并的 Modular Naive 检索链路）。

## 1. 前置条件

- 已完成图谱构建：先执行 `python math_rag/run_math_lightrag.py`
- OpenSearch 服务可用（当你启用 Modular Naive 时）
- LLM / Embedding 配置可用（与 `run_math_lightrag.py` 保持一致）

## 2. 当前查询链路说明（已同步）

- `query_math_lightrag.py` 已同步到新架构：
  - `naive` 模式不再业务层旁路调用 Modular；
  - `naive` 会统一走 `rag.aquery(...)`，并在 LightRAG 内部触发 external naive retriever（即 ModularNaiveRAG）。
- 脚本启动时会执行：
  - `initialize_rag()`
  - `initialize_modular_naive(rag)`（把 Modular 挂载到 LightRAG 的 naive 内部链路）

## 3. 常用命令

### 3.1 交互式查询（默认 hybrid）

```bash
python math_rag/query_math_lightrag.py
```

### 3.2 指定模式交互查询

```bash
python math_rag/query_math_lightrag.py --mode naive
```

可选模式：
- `local`
- `global`
- `hybrid`（推荐）
- `naive`（内部已接 Modular Naive 检索）
- `mix`

### 3.3 单次查询

```bash
python math_rag/query_math_lightrag.py --query "什么是勾股定理？" --mode hybrid
```

### 3.4 仅查看检索上下文（不生成答案）

```bash
python math_rag/query_math_lightrag.py --query "三角函数的周期性" --mode naive --context-only
```

### 3.5 多模式对比

```bash
python math_rag/query_math_lightrag.py --query "解一元二次方程的方法" --compare
```

### 3.6 批量查询

```bash
python math_rag/query_math_lightrag.py --batch queries.txt --mode hybrid
```

`queries.txt` 示例（每行一问，`#` 开头会被忽略）：

```text
# 高中数学问题
什么是函数的定义域？
二次函数顶点坐标怎么求？
```

### 3.7 批量结果输出到 Markdown

```bash
python math_rag/query_math_lightrag.py --batch queries.txt --mode naive --output results.md
```

## 4. 关键参数

- `--query/-q`：单次查询文本
- `--mode/-m`：查询模式（`local/global/hybrid/naive/mix`）
- `--batch/-b`：批量问题文件（每行一个问题）
- `--output/-o`：批量结果输出路径（Markdown）
- `--context-only`：仅输出上下文，不调用回答生成
- `--compare`：对同一问题跑全部模式并比较耗时/结果
- `--trace`：输出内部调用与模型输入输出追踪日志
- `--intent-routing on|off`：是否启用“数学/非数学”路由

## 5. 交互式模式内置指令

启动交互模式后可用：

- `/mode <模式>`：切换模式
- `/context <问题>`：仅看检索上下文
- `/modes`：显示模式说明
- `/trace on|off`：开关追踪日志
- `/help`：帮助
- `/exit`：退出

## 6. 运行结果判定

启动后会打印：

- `naive mode: ModularNaiveRAG (...)`：表示 naive 已接入 Modular
- `naive mode: LightRAG native`：表示未接入成功，回退原生 naive

## 7. 常见问题排查

- 如果报 “批量查询文件不存在”：检查 `--batch` 路径
- 如果 `naive` 结果为空：
  - 检查 OpenSearch 是否启动
  - 先重新执行 `run_math_lightrag.py` 让文档重新索引
- 如果想看详细链路：
  - 加 `--trace`
  - 结合 `--context-only` 看召回上下文是否正常

