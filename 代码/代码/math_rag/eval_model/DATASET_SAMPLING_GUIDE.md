# 数学数据集抽样说明

当前流程仅用于**抽样构建评测数据集**，不包含模型评测打分。

脚本：`math_dataset_sampler.py`

## 常用命令

- 每个学段 x 题型桶固定抽样（推荐）：

```bash
python math_dataset_sampler.py \
  --balance-by stage_type \
  --per-stage 500 \
  --compile-check \
  --workers 16 \
  --output outputs/sample_dataset.jsonl
```

- 总量抽样（跨桶均分）：

```bash
python math_dataset_sampler.py \
  --balance-by stage_type \
  --total 5000 \
  --workers 8 \
  --seed 42 \
  --output outputs/sample_dataset_total.jsonl
```

## 数学编译过滤

开启 `--compile-check` 后：

- `per-stage` 模式：编译失败即丢弃，继续在同桶补抽，直到达到 `per-stage` 或桶耗尽。
- `total` 模式：先全量过滤，再做总量采样分配。

示例：

```bash
python math_dataset_sampler.py \
  --balance-by stage_type \
  --per-stage 1000 \
  --compile-check \
  --workers 8 \
  --max-formula-errors 20 \
  --output outputs/sample_dataset_checked.jsonl
```

## 关键词过滤

如果题目或答案文本命中黑名单关键词，则该样本会被直接丢弃，不进入结果集。

- 默认黑名单已内置在 `math_dataset_sampler.py` 顶部常量 `DEFAULT_BAN_KEYWORDS`，每次运行自动生效。

- 命令行传关键词（逗号分隔）：

```bash
python math_dataset_sampler.py \
  --balance-by stage_type \
  --per-stage 1000 \
  --ban-keywords "答案见图,无解,略" \
  --output outputs/sample_dataset_filtered.jsonl
```

- 文件传关键词（每行一个，可用 `#` 注释）：

```bash
python math_dataset_sampler.py \
  --balance-by stage_type \
  --per-stage 1000 \
  --ban-keywords-file keywords.txt \
  --output outputs/sample_dataset_filtered.jsonl
```

## 选项题质量过滤（默认启用）

- 若题干出现选项结构，且存在“选项内容为空”或“选项不连续（如 A C）”，会自动丢弃该样本。
- 该规则无需额外参数，默认生效。

## 输出文件

- 样本文件：`--output` 指定的 JSONL
- 报告文件：默认与样本同名 `.report.json`，可用 `--report-json` 显式指定

报告会包含：

- 抽样参数与题型分布
- 各桶 `available / target / sampled`
- 关键词过滤统计 `checked / kept / dropped`
- 选项题质量过滤统计 `checked / kept / dropped`
- 编译过滤统计 `checked / kept / dropped`

## 并发参数

- `--workers`：编译检查并发线程数（默认自动值）
- 建议范围：`4~16`，视机器 CPU/IO 情况调整
