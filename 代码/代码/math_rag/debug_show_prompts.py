#!/usr/bin/env python3
"""
调试脚本：模拟 LightRAG extract_entities 的模板填充过程，
打印出实际发送给 LLM 的完整 System Prompt 和 User Prompt。

无需启动 vLLM / Ollama，纯本地模拟。
"""

from math_prompt import MATH_PROMPTS, MATH_ENTITIES

# ==============================================================================
# 模拟 LightRAG extract_entities 中的模板填充逻辑
# 参考: LightRAG-main/lightrag/operate.py -> extract_entities()
# ==============================================================================

# 这是待插入的测试文本（与 example_math_lightrag.py 中相同）
MATH_SAMPLE_TEXT = """\
3.1 等差数列

从第二项起，每一项与它的前一项的差都等于同一个常数的数列，叫做等差数列。
这个常数称为公差，通常用字母 d 表示。

一般地，如果数列 {a_n} 满足 a_n - a_{n-1} = d（n≥2），则称该数列为等差数列。
其通项公式为 a_n = a_1 + (n-1)d，前 n 项和可以表示为 S_n = n(a_1+a_n)/2 或
S_n = na_1 + n(n-1)d/2。

3.2 勾股定理

在直角三角形中，两直角边的平方和等于斜边的平方。
若直角三角形的两直角边长为 a、b，斜边长为 c，则 a² + b² = c²。
勾股定理是欧几里得几何的重要定理，广泛应用于测量和计算。"""

PROMPTS = MATH_PROMPTS
entity_types = MATH_ENTITIES

# ==============================================================================
# 第1步：与 operate.py 中完全相同的逻辑
# ==============================================================================

# 1a. 拼接示例（examples）
examples_raw = "\n".join(PROMPTS["entity_extraction_examples"])

example_context_base = dict(
    tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
    completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
    entity_types=", ".join(entity_types),      # 注意：逗号+空格
    language="English",                         # 默认值
)

# 格式化示例中的 {tuple_delimiter} {completion_delimiter}
examples_formatted = examples_raw.format(**example_context_base)

# 1b. 构建 context_base（用于格式化 system/user prompt）
context_base = dict(
    tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
    completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
    entity_types=",".join(entity_types),        # 注意：仅逗号，无空格
    examples=examples_formatted,
    language="English",
)

# ==============================================================================
# 第2步：格式化 System Prompt
# ==============================================================================

entity_extraction_system_prompt = PROMPTS[
    "entity_extraction_system_prompt"
].format(**context_base)

# ==============================================================================
# 第3步：格式化 User Prompt（用待处理文本替换 {input_text}）
# ==============================================================================

entity_extraction_user_prompt = PROMPTS[
    "entity_extraction_user_prompt"
].format(**{**context_base, "input_text": MATH_SAMPLE_TEXT})

# ==============================================================================
# 第4步：格式化 Continue Extraction Prompt（补充抽取 / gleaning）
# ==============================================================================

entity_continue_extraction_user_prompt = PROMPTS[
    "entity_continue_extraction_user_prompt"
].format(**{**context_base, "input_text": MATH_SAMPLE_TEXT})


# ==============================================================================
# 输出
# ==============================================================================

SEP = "=" * 80

print(SEP)
print("步骤 1 / 3：LLM 调用 —— 初次实体/关系抽取")
print(SEP)

print()
print("┌─────────────────────────────────────────┐")
print("│  System Prompt（系统提示词）              │")
print("│  角色：对 LLM 的整体指令                  │")
print("└─────────────────────────────────────────┘")
print()
print(entity_extraction_system_prompt)

print()
print("┌─────────────────────────────────────────┐")
print("│  User Prompt（用户提示词）                │")
print("│  包含待处理的输入文本                     │")
print("└─────────────────────────────────────────┘")
print()
print(entity_extraction_user_prompt)

print()
print("┌─────────────────────────────────────────┐")
print("│  模型输出（LLM Response）                 │")
print("│  ⬇ vLLM qwen3 会返回类似以下格式 ⬇      │")
print("└─────────────────────────────────────────┘")
print()
print("（此处为模型实际输出，格式示例如下）")
print()
print("entity<|#|>等差数列<|#|>数学概念<|#|>从第二项起每一项与它的前一项的差都等于同一个常数的数列...")
print("entity<|#|>公差<|#|>数学概念<|#|>等差数列中每一项与它的前一项的差称为公差...")
print("entity<|#|>等差数列通项公式<|#|>数学公式<|#|>$a_n = a_1 + (n-1)d$...")
print("entity<|#|>等差数列求和公式<|#|>数学公式<|#|>$S_n = n(a_1+a_n)/2$ 或 $S_n = na_1 + n(n-1)d/2$...")
print("entity<|#|>勾股定理<|#|>数学定理<|#|>在直角三角形中两直角边平方和等于斜边平方...")
print("entity<|#|>直角三角形<|#|>数学对象<|#|>一个角为直角的三角形...")
print("entity<|#|>数列<|#|>数学概念<|#|>按一定顺序排列的一列数...")
print("relation<|#|>等差数列通项公式<|#|>等差数列<|#|>表达形式,计算工具<|#|>用于计算等差数列任意一项")
print("relation<|#|>等差数列求和公式<|#|>等差数列<|#|>计算工具,求和关系<|#|>用于计算前n项和")
print("relation<|#|>勾股定理<|#|>直角三角形<|#|>适用对象,几何性质<|#|>描述直角三角形边长关系")
print("relation<|#|>公差<|#|>等差数列<|#|>定义要素,核心参数<|#|>公差是等差数列的核心参数")
print("<|完成|>")

print()
print(SEP)
print("步骤 2 / 3：LLM 调用 —— 补充抽取（gleaning）")
print("             仅当 entity_extract_max_gleaning > 0 时执行")
print(SEP)

print()
print("┌─────────────────────────────────────────┐")
print("│  System Prompt：与步骤 1 完全相同         │")
print("│  History：步骤 1 的 User+Assistant 对话   │")
print("└─────────────────────────────────────────┘")
print()
print("┌─────────────────────────────────────────┐")
print("│  Continue User Prompt（补充抽取提示词）   │")
print("└─────────────────────────────────────────┘")
print()
print(entity_continue_extraction_user_prompt)

print()
print("┌─────────────────────────────────────────┐")
print("│  模型输出（补充抽取结果）                 │")
print("└─────────────────────────────────────────┘")
print()
print("（模型返回遗漏的实体/关系，或 <|完成|> 表示无遗漏）")
print()

print()
print(SEP)
print("步骤 3 / 3：实体/关系描述摘要（summarize_entity_descriptions）")
print("             对重复出现的同名实体/关系进行描述合并")
print(SEP)
print()
print("（仅当同一实体被多个 chunk 重复抽取时才触发此步骤。")
print("  本示例文本较短，只产生 1 个 chunk，通常不会触发摘要。）")
print()

# ==============================================================================
# 统计
# ==============================================================================
print(SEP)
print("附加信息：Token 估算（1 中文字 ≈ 1.5 token）")
print(SEP)
print()

sys_len = len(entity_extraction_system_prompt)
usr_len = len(entity_extraction_user_prompt)

print(f"System Prompt 字符数: {sys_len}")
print(f"User Prompt 字符数:   {usr_len}")
print(f"合计字符数:           {sys_len + usr_len}")
print(f"粗略 token 估算:      ~{int((sys_len + usr_len) * 0.7)} tokens")
print()
