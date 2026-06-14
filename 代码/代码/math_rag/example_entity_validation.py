#!/usr/bin/env python3
"""
实体类型使用示例

演示 MATH_PROMPTS 和 MATH_ENTITIES 的使用方式
"""

print("="*70)
print("数学教育 RAG - 实体类型使用示例")
print("="*70)
print()

# ==============================================================================
# 示例 1：使用统一的 MATH_ENTITIES
# ==============================================================================
print("【示例 1】使用统一的 MATH_ENTITIES（13种实体类型）")
print("-"*70)

from math_prompt import MATH_PROMPTS, MATH_ENTITIES

print("✓ 成功！")
print(f"  实体类型数量: {len(MATH_ENTITIES)}")
print(f"  实体类型: {MATH_ENTITIES}")
print(f"  提示词键数量: {len(MATH_PROMPTS)}")
print()

# ==============================================================================
# 示例 2：使用自定义实体类型
# ==============================================================================
print("【示例 2】使用自定义实体类型")
print("-"*70)

try:
    custom_types = ["数学概念", "定理", "公式"]
    # 直接使用 MATH_PROMPTS（实体类型说明已内置，实际使用时 entity_types 由 addon_params 传入）
    base_prompts = MATH_PROMPTS

    print("✓ 成功！使用自定义实体类型")
    print(f"  自定义实体类型: {custom_types}")
    print(f"  说明：自定义实体类型需在 LightRAG 初始化时通过 addon_params 传入")
    print()
except Exception as e:
    print(f"✗ 失败：{e}")
    print()

# ==============================================================================
# 示例 3：完整的 LightRAG 初始化示例
# ==============================================================================
print("【示例 3】完整的 LightRAG 初始化（伪代码）")
print("-"*70)

print("""
# 方式 1：使用统一的 MATH_ENTITIES（推荐）
from math_prompt import MATH_PROMPTS, MATH_ENTITIES
from lightrag import LightRAG, prompt

prompt.PROMPTS.update(MATH_PROMPTS)

rag = LightRAG(
    working_dir="./math_kg",
    addon_params={"entity_types": MATH_ENTITIES}
)

---

# 方式 2：使用自定义实体类型
from math_prompt import MATH_PROMPTS
from lightrag import LightRAG, prompt

custom_types = ["概念", "定理", "公式"]
prompt.PROMPTS.update(MATH_PROMPTS)

rag = LightRAG(
    working_dir="./custom_kg",
    addon_params={"entity_types": custom_types}
)
""")

# ==============================================================================
# 总结
# ==============================================================================
print("="*70)
print("总结")
print("="*70)
print()
print("✓ 实体类型说明已内置在 entity_extraction_system_prompt 中")
print("✓ 直接使用 MATH_PROMPTS 即可，无需额外函数调用")
print("✓ 支持 MATH_ENTITIES 或自定义实体类型")
print()
