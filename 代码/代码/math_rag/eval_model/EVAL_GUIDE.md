# 大模型数学推理能力评测指南

## 一、评测目标

评测大语言模型在 **小学、初中、高中** 三个学段的数学推理能力，覆盖 **单选题、填空题、解答题** 三种题型，从"答对率"和"推理质量"两个层面全面衡量模型表现。

---

## 二、数据集概况

数据集文件：`outputs/sample_dataset.jsonl`。  
当前仓库示例数据约 **4000 道题**（最终以你本地数据文件实际统计为准）：

| 学段 | 单选题 | 填空题 | 解答题 | 合计 |
|------|--------|--------|--------|------|
| 小学 | — | 500 | 500 | 1000 |
| 初中 | 500 | 500 | 500 | 1500 |
| 高中 | 500 | 500 | 500 | 1500 |
| **合计** | **1000** | **1500** | **1500** | **4000** |

每条数据包含以下字段：

| 字段 | 说明 |
|------|------|
| `qid` | 题目唯一标识，格式为 `学段-题型-编号` |
| `stage` | 学段（小学/初中/高中） |
| `type` | 题型（单选题/填空题/解答题） |
| `question` | 题目正文（含 LaTeX 数学公式） |
| `gold_answer` | 标准答案 |
| `gold_analyse` | 解题思路分析 |
| `gold_solve` | 完整标准解答过程 |

---

## 三、评测流程

整体流程分为 **6 个阶段**，依次执行：

```
┌─────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│ 1.数据   │──▶│ 2.提示词  │──▶│ 3.模型   │──▶│ 4.答案   │──▶│ 5.答案   │──▶│ 6.指标   │
│   加载   │   │   构建    │   │   推理   │   │   提取   │   │   判定   │   │   报告   │
└─────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘
                                                                  │
                                                          ┌──────────────┐
                                                          │ 5b.LLM-Judge │ (可选：解答题主评 + 填空题辅助)
                                                          │   推理评分   │
                                                          └──────────────┘
```

### 阶段 1：数据加载

从 JSONL 文件逐行读取题目，解析为结构化的 `Question` 对象。

### 阶段 2：提示词构建

针对 **不同题型** 使用差异化的提示词模板，引导模型以规范格式输出答案：

| 题型 | 提示词策略 | 要求模型输出 |
|------|-----------|-------------|
| **单选题** | 明确告知从选项中选择，要求输出选项字母 | `【答案】D` |
| **填空题** | 要求先解题后给答案，只写答案内容 | `【答案】7` |
| **解答题** | 要求展示完整推理步骤，最后标注答案 | `【答案】a=2, b=3` |

统一使用 `【答案】` 标记，方便后续自动提取。

### 阶段 3：模型推理

通过 OpenAI 兼容 API 并发调用待评测模型，记录：
- 模型原始回答文本
- 输出 Token 数
- 响应延迟（毫秒）

### 阶段 4：答案提取

使用 **多级正则匹配** 从模型输出中提取最终答案：

1. **优先级最高**：匹配 `【答案】...` 标记
2. **次优先级**：匹配 `答案是/答案为/故选` 等中文表述
3. **兜底策略**（按题型）：
   - 单选题：从回答末尾查找独立字母 A/B/C/D
   - 填空题：匹配 `故答案为：...` 等表述

### 阶段 5：答案判定

针对不同题型，采用 **客观规则主判定**：

| 匹配层级 | 策略 | 适用场景 | 示例 |
|---------|------|---------|------|
| **第一层** | 精确文本匹配 | 归一化全角/半角/空白后直接比较 | `"7"` vs `"7"` |
| **第二层** | 数值等价 | 解析数字/分数/百分比后浮点数比较 | `"0.5"` vs `"1/2"` |
| **第三层** | 符号等价 | 轻量 LaTeX 规范化后比较 | `\dfrac{1}{2}` vs `\frac{1}{2}` |

各题型的判定规则：

- **单选题**：仅比较选项字母（A/B/C/D），忽略大小写
- **填空题**：按标准答案结构做多空切分后，逐空判定，得到 `slot_accuracy`
  - 支持序号 `(1)/(2)`、分号、逗号、换行等切分方式
  - 额外输出 `parse_confidence` 反映切分稳定性
- **解答题**：若标准答案含多问结构，按小问逐一比较并支持部分分（只答对一部分则给部分分）；否则同客观规则判定

### 阶段 5b：LLM-Judge 评分（可选）

启用 `--enable-judge` 后，调用另一个 LLM（Judge 模型）进行两类评分：

1. **解答题主评分**：对解题过程进行多维度评分  
2. **填空题辅助评分**：仅对“解析不稳定/部分正确”等疑难样本触发，作为参考信号，不覆盖客观主判定
3. **流式执行**：当单题模型推理完成后，若命中 Judge 条件会立即提交 Judge，无需等待全部推理结束

| 评分维度 | 分值 | 衡量内容 |
|---------|------|---------|
| 答案正确性 | 1-5 | 最终答案是否正确、数值是否准确 |
| 推理完整性 | 1-5 | 解题步骤是否完整、逻辑是否连贯、有无跳步 |
| 表述规范性 | 1-5 | 数学符号使用是否规范、语言表达是否清晰 |
| **子问覆盖率** | 0-1 | Judge 判断模型回答覆盖了多少小问（仅解答题） |
| **子问正确率** | 0-1 | Judge 判断已覆盖小问中正确比例（仅解答题） |
| **综合评分** | 1-5 | 系统按预设权重计算（非 Judge 直接给分） |

Judge 模型会看到题目、标准答案及模型回答（解答题还包含标准解题过程），并按结构化 JSON 输出多维评分。  
实现上优先使用 `response_format={"type":"json_object"}` 请求结构化输出；若网关不支持该参数，会自动回退到普通文本输出再解析。

### 阶段 6：指标聚合与报告生成

汇总所有结果，按多个维度计算指标，输出 JSON + Markdown 双格式报告。

---

## 四、评测指标详解

### 4.1 准确率 (Accuracy)

> **公式**：`准确率 = 答对题数 / 总题数`

| 指标名称 | 适用题型 | 衡量内容 |
|---------|---------|---------|
| **总体准确率** | 全部题型 | 模型在当前数据集所有题目上的整体答对比例，是最核心的评测指标 |
| **学段准确率** | 全部题型 | 模型在小学/初中/高中各学段的答对比例，衡量模型对不同**难度层级**数学知识的掌握程度 |
| **题型准确率** | 全部题型 | 模型在单选/填空/解答各题型的答对比例，衡量模型对不同**作答形式**的适应能力 |
| **交叉准确率** | 全部题型 | 学段×题型的 8 个细分桶各自的答对比例，定位模型在具体场景（如"高中解答题"）下的能力短板 |

**为什么选择这些指标**：
- 学段维度揭示模型在 **知识深度** 上的表现梯度——小学侧重基础运算，初中引入代数几何，高中涉及导数、概率等高级内容
- 题型维度揭示模型在 **认知能力** 上的差异——单选题考察识别能力，填空题考察精确计算，解答题考察完整推理
- 交叉维度帮助精确定位 **具体薄弱环节**

### 4.1.1 填空题槽位准确率 (Fill Slot Accuracy)

> **公式**：`槽位准确率 = 判对空数 / 总空数`

| 指标名称 | 适用题型 | 衡量内容 |
|---------|---------|---------|
| **填空槽位准确率** | 仅填空题 | 多空填空下，逐空匹配后的客观正确比例 |
| **平均解析置信度** | 仅填空题 | 答案切分结构（序号/分号/逗号/换行）解析的稳定性 |

**为什么要新增这个指标**：
- 多空填空存在多种答案分隔方式，只看整题对错过于粗糙
- 槽位级指标能区分“部分正确”和“完全错误”
- 解析置信度可用于筛查需要人工复核或辅助 Judge 的样本

### 4.2 答案提取成功率 (Extract Rate)

> **公式**：`提取成功率 = 成功提取出有效答案的题数 / 总题数`

| 指标名称 | 适用题型 | 衡量内容 |
|---------|---------|---------|
| **答案提取成功率** | 全部题型 | 模型是否能按照指定格式输出答案，反映模型的**指令遵循能力** |

**为什么选择这个指标**：
- 如果模型答对了但无法从输出中提取到答案，该题会被判为错误
- 提取率低意味着模型不善于遵循输出格式要求，这是实际应用中的重要能力维度
- 提取率与准确率的差值可以反映"模型实际能力"与"可利用能力"之间的 gap

### 4.3 推理质量评分 (Reasoning Score)

> **公式**：`综合评分 = Σ(维度分 × 权重)`（系统计算，不直接使用 Judge 自报综合分）

| 指标名称 | 适用题型 | 衡量内容 |
|---------|---------|---------|
| **答案正确性** | 仅解答题 | 最终答案的数值/结果是否正确（1-5分） |
| **推理完整性** | 仅解答题 | 解题步骤是否完整连贯、有无关键步骤缺失（1-5分） |
| **表述规范性** | 仅解答题 | 数学符号使用、语言表达是否清晰规范（1-5分） |
| **综合评分** | 仅解答题 | 系统按权重计算：0.45/0.35/0.20（1-5分） |

**为什么选择这个指标**：
- 准确率只能判断"答案对不对"，无法衡量推理过程的质量
- 数学解答题中，解题过程与最终答案同样重要
- 一道题可能答案正确但过程有漏洞，也可能过程正确但最后计算失误——推理评分能区分这些情况
- 通过分学段比较推理评分，可以观察模型在高难度题目上的"过程崩塌"程度

> 说明：填空题也可能产生辅助 Judge 综合分（`blank_judge_score`），但仅作为参考，不参与主判定。

> 说明：解答题 Judge 使用结构化 JSON 输出多维评分，解析失败时回退到行文本解析。

### 4.3.1 解答题客观部分分（Part Credit）

当解答题包含多个小问时，客观评分会统计：
- `part_coverage`：客观口径下“已作答小问数 / 标准小问总数”
- `part_accuracy`：客观口径下“答对小问数 / 标准小问总数”
- `avg_essay_partial_score`：逐题部分分平均值（0-1）

### 4.4 效率指标

| 指标名称 | 适用题型 | 衡量内容 |
|---------|---------|---------|
| **模型单题平均推理时长** | 全部题型 | 仅评测模型推理阶段的单题平均耗时（不含 Judge），用于衡量主模型吞吐性能 |
| **平均输出 Token 数** | 全部题型 | 模型回答的平均长度，反映模型的**输出效率**——过长可能啰嗦，过短可能推理不充分 |
| **平均响应延迟** | 全部题型 | 单题推理耗时，衡量模型的**推理速度**，是实际部署时的重要考量 |
| **API 错误率** | 全部题型 | API 调用失败的比例，衡量模型服务的**稳定性** |

---

## 五、各题型评测策略总结

| 维度 | 单选题 | 填空题 | 解答题 |
|------|--------|--------|--------|
| **提示词** | 要求输出选项字母 | 要求输出答案内容 | 要求完整推理+最终答案 |
| **答案提取** | 提取 A/B/C/D 字母 | 提取数值/表达式 | 提取最终答案（可含多问） |
| **正确性判定（主）** | 字母精确匹配 | 多空切分后逐空匹配（槽位主评） | 多问拆分后逐项判定 |
| **准确率** | ✅ 计算 | ✅ 计算 | ✅ 计算 |
| **提取成功率** | ✅ 计算 | ✅ 计算 | ✅ 计算 |
| **Judge 评分（辅）** | ❌ 不适用 | ✅ 仅疑难样本辅助 | ✅ 主评分 |
| **输出效率** | ✅ 计算 | ✅ 计算 | ✅ 计算 |

---

## 六、使用方法

### 环境准备

```bash
pip install requests tqdm
```

### 一键启动（RAG测评 + Judge，推荐）

```bash
python eval_pipeline.py \
    --dataset outputs/sample_dataset.jsonl \
    --infer-backend math_lightrag \
    --rag-mode naive \
    --rag-split-by-stage \
    --rag-stage-isolated-process \
    --stage-workers 3 \
    --rag-client-pool-size 4 \
    --no-rag-intent-routing \
    --rag-eval \
    --api-base http://localhost:8000/v1 \
    --api-key token-abcd \
    --model qwen3-4b-instruct \
    --enable-judge \
    --judge-api-base https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --judge-api-key sk-abeb34d948b94a65989f1294e5dd8bad \
    --judge-model qwen3.5-plus \
    --output-dir outputs/eval_results/qwen3-4b-instruct-rag-naive-merged-sft \
    --judge-sample 0 \
    --stats-filter-errors \
    --timeout 180 \
    --max-samples 30 \
    --no-rag-serialize-queries
```

python eval_pipeline.py \
  --dataset outputs/sample_dataset.jsonl \
  --infer-backend math_lightrag \
  --rag-mode mix \
  --rag-split-by-stage \
  --rag-stage-isolated-process \
  --stage-workers 3 \
  --rag-client-pool-size 8 \
  --no-rag-serialize-queries \
  --no-rag-intent-routing \
  --rag-eval \
  --api-base http://localhost:8000/v1 \
  --api-key token-abcd \
  --model qwen3-4b-instruct \
  --enable-judge \
  --judge-api-base https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --judge-api-key sk-abeb34d948b94a65989f1294e5dd8bad \
  --judge-model qwen3.5-plus \
  --output-dir outputs/eval_results/qwen3-4b-instruct-rag-mix-new \
  --concurrency 16 \
  --judge-sample 0 \
  --stats-filter-errors \
  --timeout 300 \
  --max-samples 30


### 基础评测

```bash
python eval_pipeline.py \
    --dataset outputs/sample_dataset.jsonl \
    --api-base https://api.openai.com/v1 \
    --api-key $OPENAI_API_KEY \
    --model gpt-4o \
    --concurrency 8 \
    --output-dir outputs/eval_results
```

### 使用数学 LightRAG 进行评测（终端启动命令）

当你希望评测走 `query_math_lightrag.py` 查询链路时，使用 `--infer-backend math_lightrag`。

#### 方式 A：按学段自动路由分库（默认推荐）

> 适用于小学/初中/高中分别构建了独立库的场景。  
> 脚本会按 `stage` 自动将 `primary/junior/senior` 映射到对应库。  
> 当启用 `--rag-stage-isolated-process` 时，每个学段子进程会注入该学段独立的 `WORKING_DIR / OPENSEARCH_INDEX_NAME / OPENSEARCH_QA_INDEX_NAME`，确保路由到对应学段 RAG 客户端与知识库。

```bash
python eval_pipeline.py \
    --dataset outputs/sample_dataset.jsonl \
    --infer-backend math_lightrag \
    --rag-mode hybrid \
    --rag-split-by-stage \
    --concurrency 8 \
    --output-dir outputs/eval_results_lightrag
```

#### 方式 B：显式指定学段分库模板（与你的 math_rag.yaml 对齐）

```bash
python eval_pipeline.py \
    --dataset outputs/sample_dataset.jsonl \
    --infer-backend math_lightrag \
    --rag-mode hybrid \
    --rag-split-by-stage \
    --rag-stage-working-dir "/home/beau/lightrag/math_rag_final/junior_kg" \
    --rag-stage-doc-index "math_junior_rag_chunks" \
    --rag-stage-qa-index "math_junior_rag_qa__qwen3_embedding_0_6b_1024" \
    --concurrency 8 \
    --output-dir outputs/eval_results_lightrag_stage
```

#### 方式 C：不分学段，所有题共用同一库

```bash
python eval_pipeline.py \
    --dataset outputs/sample_dataset.jsonl \
    --infer-backend math_lightrag \
    --rag-mode hybrid \
    --no-rag-split-by-stage \
    --concurrency 8 \
    --output-dir outputs/eval_results_lightrag_single
```

#### 可选调试参数

- `--rag-eval / --no-rag-eval`：是否启用测评专用输出模板（统一默认值来源：`math_rag.yaml` 的 `query.rag_eval`，环境变量 `RAG_EVAL` 可覆盖）
- `--rag-trace`：输出 LightRAG 内部查询链路日志（调试用，正式评测建议关闭）
- `--rag-intent-routing / --no-rag-intent-routing`：是否启用意图路由
- `--rag-serialize-queries / --no-rag-serialize-queries`：是否串行执行查询（默认开启，更稳）
- `--rag-stage-isolated-process / --no-rag-stage-isolated-process`：按学段分库时是否启用“每学段独立子进程评测”（默认开启，避免多学段 event-loop/lock 冲突）
- `--stage-workers`：学段隔离子进程并行度（默认 `3`，实际并行度不会超过可用学段数）
- `--rag-client-pool-size`：每个评测进程内创建的 RAG 客户端池大小（默认 `1`，用于学段内并行）

#### 并行加速策略（新增）

当前支持两层并行：

1. **学段间并行**：`--rag-split-by-stage --rag-stage-isolated-process --stage-workers N`
2. **学段内并行**：`--rag-client-pool-size M`（每个学段进程内并发使用 M 个 RAG 客户端）

经验上可近似按以下上限估算总客户端数（实际会受学段数、题量、`--concurrency` 限制）：

`总 RAG 客户端上限 ≈ min(学段数, stage-workers) × rag-client-pool-size`

当启用学段隔离子进程时，输出目录下会额外生成学段子目录（如 `stage_primary`、`stage_junior`、`stage_senior`），每个子目录都有独立逐题结果与报告，主目录汇总最终总报告。

推荐起步：

- 稳定优先：`--stage-workers 2 --rag-client-pool-size 1`
- 平衡吞吐：`--stage-workers 3 --rag-client-pool-size 2`
- 压测上限：逐步提高 `rag-client-pool-size`，并观察 OpenSearch/LLM 限流与错误率

### 启用 LLM-Judge 推理评分（评测模型和 Judge 使用同一 API）

```bash
python eval_pipeline.py \
    --dataset outputs/sample_dataset.jsonl \
    --api-base https://api.openai.com/v1 \
    --api-key $OPENAI_API_KEY \
    --model gpt-4o \
    --enable-judge \
    --judge-model gpt-4o \
    --judge-sample 100 \
    --output-dir outputs/eval_results
```

### 启用 LLM-Judge 推理评分（评测模型和 Judge 使用不同 API）

当待评测模型和 Judge 模型来自不同的 API 服务时，可以分别指定各自的 URL 和密钥：


```bash
python eval_pipeline.py \
    --dataset outputs/sample_dataset.jsonl \
    --api-base http://localhost:8000/v1 \
    --api-key token-abcd \
    --model qwen3-4b-instruct \
    --enable-judge \
    --judge-api-base https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --judge-api-key sk-abeb34d948b94a65989f1294e5dd8bad \
    --judge-model qwen3.5-plus \
    --output-dir outputs/eval_results/qwen3-4b-instruct \
    --concurrency 16 \
    --judge-sample 0 \
    --max-samples 10
```

# VLLM_API_BASE = os.getenv("VLLM_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
# VLLM_API_KEY = os.getenv("VLLM_API_KEY", "sk-abeb34d948b94a65989f1294e5dd8bad")
# VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME", "qwen3.5-plus")
`--judge-sample 100` 表示从解答题中抽样 100 道进行主评分（全量评分设为 0）。  
填空题辅助 Judge 不由该参数控制，而是自动针对疑难样本触发（解析置信低、部分正确、fallback 切分等）。
评测脚本会自动过滤模型输出中的 `<think>...</think>` / `<analysis>...</analysis>` 等思维链块，再送入 Judge，减少上下文占用与噪声干扰。

### 小批量调试

```bash
python eval_pipeline.py \
    --dataset outputs/sample_dataset.jsonl \
    --api-base https://api.openai.com/v1 \
    --api-key $OPENAI_API_KEY \
    --model gpt-4o \
    --max-samples 50 \
    --output-dir outputs/eval_debug
```

### 随机抽样评测（固定题量）

```bash
python eval_pipeline.py \
    --dataset outputs/sample_dataset.jsonl \
    --api-base https://api.openai.com/v1 \
    --api-key $OPENAI_API_KEY \
    --model gpt-4o \
    --max-samples 200 \
    --sample-strategy random \
    --sample-seed 20260305 \
    --output-dir outputs/eval_random200
```

### 仅查看数据分布

```bash
python eval_pipeline.py --dry-run
```

### 终端重启后自动续跑（断点恢复）

`eval_pipeline.py` 支持在同一个 `--output-dir` 下自动恢复上次未完成任务，适用于评测过程中终端退出、进程中断后继续执行。

触发续跑需要同时满足以下条件：

1. `--output-dir` 下存在续跑状态文件与进度文件；
2. 上次任务状态为 `running`（未完成）；
3. 本次启动参数签名与上次完全一致（包含模型名、推理参数、Judge 参数、采样参数、数据集路径、题目集合哈希等）。

当全部命中时，脚本会自动恢复已完成题目的推理结果，并继续评测剩余题目；否则会自动开启新任务并重新记录进度。

### 使用其他兼容 API（如 DeepSeek、vLLM、Ollama）

```bash
# DeepSeek
python eval_pipeline.py \
    --api-base https://api.deepseek.com/v1 \
    --api-key $DEEPSEEK_API_KEY \
    --model deepseek-chat

# 本地 vLLM
python eval_pipeline.py \
    --api-base http://localhost:8000/v1 \
    --api-key none \
    --model Qwen/Qwen2.5-72B-Instruct

# Ollama
python eval_pipeline.py \
    --api-base http://localhost:11434/v1 \
    --api-key ollama \
    --model qwen2.5:72b
```

### 全部命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dataset` | `outputs/sample_dataset.jsonl` | 评测数据集路径 |
| `--api-base` | `https://api.openai.com/v1` | API 地址（支持环境变量 `OPENAI_API_BASE`） |
| `--api-key` | — | API 密钥（支持环境变量 `OPENAI_API_KEY`） |
| `--model` | `gpt-4o` | 待评测模型名称 |
| `--infer-backend` | `openai` | 推理后端：`openai` 或 `math_lightrag` |
| `--rag-mode` | `hybrid` | LightRAG 查询模式：`local/global/hybrid/naive/mix` |
| `--rag-eval` | 读取 `math_rag.yaml` 的 `query.rag_eval` | 是否启用 RAG 测评输出模板（环境变量 `RAG_EVAL` 优先） |
| `--rag-client-pool-size` | `1` | 每个评测进程内创建的 RAG 客户端数量（用于学段内并行） |
| `--rag-split-by-stage` | `True` | LightRAG 按学段分库路由（小学/初中/高中） |
| `--rag-stage-isolated-process` | `True` | 学段分库时为每学段启动独立子进程评测，并向子进程注入学段对应库配置，降低异步锁冲突风险且保证路由准确 |
| `--stage-workers` | `3` | 学段隔离子进程并行度（仅在 `--rag-stage-isolated-process` 开启时生效） |
| `--rag-stage-working-dir` | 从 `math_rag.yaml` 自动读取 | 学段路由的 `working_dir` 模板（自动替换为 primary/junior/senior） |
| `--rag-stage-doc-index` | 从 `math_rag.yaml` 自动读取 | 学段路由文档索引模板（自动替换为 primary/junior/senior） |
| `--rag-stage-qa-index` | 从 `math_rag.yaml` 自动读取 | 学段路由 QA 索引模板（自动替换为 primary/junior/senior） |
| `--rag-intent-routing` | `False` | LightRAG 是否启用意图路由 |
| `--rag-trace` | `False` | LightRAG 查询链路追踪日志 |
| `--rag-serialize-queries` | `True` | LightRAG 查询是否串行执行 |
| `--concurrency` | `8` | 并发请求数 |
| `--temperature` | `0.0` | 生成温度（评测建议设为 0） |
| `--max-tokens` | `4096` | 最大输出 Token 数 |
| `--timeout` | `120` | 单次 API 调用超时（秒） |
| `--enable-judge` | `False` | 是否启用 LLM-Judge 推理评分 |
| `--judge-api-base` | 与 `--api-base` 相同 | Judge 模型 API 地址（可与评测模型不同） |
| `--judge-api-key` | 与 `--api-key` 相同 | Judge 模型 API 密钥（可与评测模型不同） |
| `--judge-model` | 与 `--model` 相同 | Judge 模型名称 |
| `--judge-sample` | `100` | 解答题 Judge 抽样数（0=全量） |
| `--judge-max-chars` | `12000` | 传给 Judge 的回答最大字符数（先过滤思维链，再中间截断） |
| `--max-samples` | `0` | 采样题量上限（0=全量） |
| `--sample-strategy` | `head` | `max-samples` 生效时抽样策略：`head`=前N题，`random`=随机N题 |
| `--sample-seed` | `42` | 随机抽样种子（`--sample-strategy random` 时生效） |
| `--output-dir` | `outputs/eval_results` | 输出目录 |
| `--stats-filter-errors` | `False` | 是否在**统计阶段**过滤错误样本（仅影响 `eval_report.*`，不影响 `eval_details.*` 全量写出） |
| `--stats-filter-error-types` | `all` | 统计过滤类型（逗号分隔）：`empty_response,timeout,network,rate_limit,api_error,error_field,extract_fail` |
| `--show-progress` | `True` | 是否显示进度条 |
| `--log-step` | `0` | 每评测 N 道题打印一次阶段指标（0=关闭）；开启后会在 `output-dir` 生成 `eval_step_metrics.jsonl` |
| `--dry-run` | `False` | 仅加载数据打印统计 |

---

## 七、输出文件说明

在 `--output-dir` 目录下，评测会生成结果文件，并在运行过程中维护续跑状态文件：

| 文件 | 格式 | 说明 |
|------|------|------|
| `eval_details.jsonl` | JSONL | 每道题的逐题详情：模型原始回答、提取的答案、是否正确、响应延迟等（始终全量保留） |
| `eval_report.json` | JSON | 结构化指标数据，包含全维度准确率、提取率、Token 统计等；开启统计过滤时会附带 `stats_filter` 元信息 |
| `eval_report.md` | Markdown | 人类可读的评测报告，包含汇总表格和交叉分析；开启统计过滤时会显示过滤口径 |
| `eval_progress_results.jsonl` | JSONL | 续跑进度文件：运行中按题增量写入，保存每道题当前已完成结果 |
| `eval_resume_state.json` | JSON | 续跑状态文件：记录本次模型参数签名、模型名、总进度、任务状态（`running/completed`） |
| `eval_step_metrics.jsonl` | JSONL | 当 `--log-step > 0` 时生成：每次 step/final 记录一次“当前已评测样本”的累计指标快照 |
| `stage_*/eval_details.jsonl` 等 | JSONL/JSON/Markdown | 仅在学段隔离子进程模式下生成：每学段独立产物（`stage_primary/junior/senior`） |

其中：

- `eval_progress_results.jsonl` 用于恢复“已完成到哪一题”；
- `eval_resume_state.json` 用于校验“本次启动参数是否和上次一致、上次是否未完成”。
- `--stats-filter-errors` / `--stats-filter-error-types` **仅影响统计与报告**（`eval_report.json/.md`），不影响 `eval_details.jsonl`、`eval_progress_results.jsonl` 的全量结果落盘。
- 学段隔离子进程模式下，每个 `stage_*` 会先写各自的 `eval_step_metrics.jsonl`，主进程会在根 `output-dir` 汇总一份同名文件（附 `stage_process` 字段）。

当评测正常结束后，`eval_resume_state.json` 的 `status` 会更新为 `completed`，后续同参数再次启动不会误触发续跑。

### eval_details.jsonl 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| `qid` | string | 题目 ID |
| `stage` | string | 学段 |
| `qtype` | string | 题型 |
| `gold_answer` | string | 标准答案 |
| `model_raw_response` | string | 模型原始输出 |
| `model_extracted_answer` | string | 从输出中提取的答案 |
| `is_correct` | bool | 是否判定为正确 |
| `strict_correct` | bool | 是否高确定性判定正确（严格口径） |
| `match_mode` | string | 命中判定策略（如 `choice_letter`、`fill_slots:numbered`） |
| `confidence` | float | 主判定置信度 |
| `slot_total` | int | 填空题总空数（非填空题为 0） |
| `slot_correct` | int | 填空题判对空数（非填空题为 0） |
| `slot_accuracy` | float | 填空题槽位准确率（非填空题为 -1） |
| `parse_confidence` | float | 填空题答案切分置信度（非填空题为 0） |
| `extract_success` | bool | 答案提取是否成功 |
| `response_tokens` | int | 输出 Token 数 |
| `essay_part_total` | int | 解答题标准小问总数（非解答题为 0） |
| `essay_part_answered` | int | 解答题已作答小问数（非解答题为 0） |
| `essay_part_correct` | int | 解答题答对小问数（非解答题为 0） |
| `essay_partial_score` | float | 解答题客观部分分（0-1，非解答题为 -1） |
| `reasoning_score` | float | 推理质量评分（-1 表示未评分） |
| `essay_judge_answer_correctness` | float | 解答题 Judge 维度分：答案正确性（-1 表示未评分） |
| `essay_judge_reasoning_completeness` | float | 解答题 Judge 维度分：推理完整性（-1 表示未评分） |
| `essay_judge_expression_norm` | float | 解答题 Judge 维度分：表述规范性（-1 表示未评分） |
| `essay_judge_subq_coverage` | float | 解答题 Judge 子问覆盖率（0-1，未评分为 -1） |
| `essay_judge_subq_accuracy` | float | 解答题 Judge 子问正确率（0-1，未评分为 -1） |
| `blank_judge_score` | float | 填空题辅助 Judge 综合分（-1 表示未评分） |
| `answer_bleu2` | float | 提取答案与标准答案的 BLEU-2（0-1，辅助指标） |
| `answer_bleu4` | float | 提取答案与标准答案的 BLEU-4（0-1，辅助指标） |
| `answer_rouge_1` | float | 提取答案与标准答案的 ROUGE-1 F1（0-1，辅助指标） |
| `answer_rouge_2` | float | 提取答案与标准答案的 ROUGE-2 F1（0-1，辅助指标） |
| `answer_rouge_l` | float | 提取答案与标准答案的 ROUGE-L F1（0-1，辅助指标） |
| `latency_ms` | float | 响应延迟（毫秒） |
| `error` | string | 错误信息（空表示无错误） |

---

## 八、评测报告示例

Markdown 报告结构如下：

```
# 大模型数学推理能力评测报告

## 1. 总体指标
  总体准确率、答案提取率、错误率、平均 Token、延迟

## 2. 按学段分析
  小学 / 初中 / 高中 各自的准确率、提取率、Token

## 3. 按题型分析
  单选题 / 填空题 / 解答题 各自的准确率、提取率、Token

## 3.1 填空题槽位主指标（如存在填空题）
  槽位准确率（slot_accuracy）、平均解析置信度

## 3.2 填空题辅助 Judge（如启用且有触发）
  平均辅助 Judge 分、样本数

## 3.3 解答题文本相似度（辅助）
  解答题的 BLEU-2、BLEU-4、ROUGE-1、ROUGE-2、ROUGE-L

## 3.4 解答题分问客观评分（部分分）
  解答题分问正确率、分问覆盖率、平均部分分

## 4. 学段 × 题型 交叉分析
  按实际学段×题型组合做精细对比（如：高中-解答题、初中-单选题 ...）

## 5. 解答题推理质量评分（如启用 LLM-Judge）
  各学段解答题的综合评分与多维评分（答案正确性/推理完整性/表述规范性/子问覆盖率/子问正确率）
```
