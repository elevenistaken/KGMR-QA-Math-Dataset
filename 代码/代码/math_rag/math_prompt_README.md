# 数学领域知识图谱提示词 (math_prompt.py)

## 📌 快速开始

```python
from lightrag import LightRAG
from lightrag import prompt
from math_prompt import MATH_PROMPTS

# 1. 定义实体类型（根据场景选择）
实体类型 = ["数学概念", "定理", "公式", "数学方法", "数学家", "数学分支"]

# 2. 初始化 LightRAG
rag = LightRAG(
    working_dir="./math_kg",
    addon_params={
        "entity_types": 实体类型,  # 从外部传入
    }
)

# 3. 替换为数学提示词
prompt.PROMPTS.update(MATH_PROMPTS)

# 4. 使用
rag.insert("微积分是研究函数的变化...")
result = rag.query("什么是微积分？")
```

## 🎯 核心特点

### 1. **实体类型外部化**
- ❌ 不在 prompt 中硬编码实体类型
- ✅ 通过 `addon_params` 从外部传入
- ✅ 支持根据场景动态调整

### 2. **场景适配**
不同教育阶段使用不同的实体类型：

| 场景 | 推荐实体类型 |
|------|------------|
| **小学数学** | `["数", "运算", "图形", "单位", "应用场景"]` |
| **初中数学** | `["数学概念", "公式", "定理", "几何图形", "数学方法", "数学符号"]` |
| **高中数学** | `["函数", "方程", "不等式", "数列", "几何", "概率", "统计", "算法"]` |
| **高等数学** | `["数学概念", "定理", "公式", "数学方法", "数学家", "数学分支", "数学对象", "数学性质", "数学运算", "应用领域"]` |
| **通用数学** | `["概念", "定理", "公式", "方法", "应用"]` |

### 3. **语言简化**
- 提示词本身是中文 → 自动输出中文
- 无需反复声明"输出语言为中文"
- 减少冗余，提升效率

### 4. **关系自由度**
- 关系类型不需要预定义
- 通过 `relationship_keywords` 自由描述
- 适应数学知识的复杂性

## 📂 文件说明

| 文件 | 说明 |
|------|------|
| `math_prompt.py` | 数学领域提示词（主文件） |
| `math_prompt_使用示例.py` | 完整的使用示例代码 |
| `math_prompt_说明文档.md` | 详细的设计说明和原理 |
| `math_prompt_README.md` | 本文件，快速参考 |

## 🚀 使用示例

### 示例1：小学数学

```python
小学_实体类型 = ["数", "运算", "图形", "单位", "应用场景"]

rag = LightRAG(
    working_dir="./小学数学_kg",
    addon_params={"entity_types": 小学_实体类型}
)
prompt.PROMPTS.update(MATH_PROMPTS)

rag.insert("小明有3个苹果，小红给了他2个苹果，现在小明有5个苹果。这是加法运算：3 + 2 = 5。")
```

### 示例2：高等数学

```python
高等_实体类型 = ["数学概念", "定理", "公式", "数学方法", "数学家", "数学分支"]

rag = LightRAG(
    working_dir="./高等数学_kg",
    addon_params={"entity_types": 高等_实体类型}
)
prompt.PROMPTS.update(MATH_PROMPTS)

rag.insert("微积分由牛顿和莱布尼茨在17世纪独立发展。导数描述函数的瞬时变化率。")
```

## ⚠️ 注意事项

### 1. 实体类型必须外部传入
```python
# ❌ 错误：不要在 prompt 中硬编码
# ✅ 正确：通过 addon_params 传入
rag = LightRAG(
    addon_params={"entity_types": ["概念", "定理", "公式"]}
)
```

### 2. 不同场景用不同目录
```python
# ❌ 错误：同一目录切换实体类型
rag = LightRAG(working_dir="./kg", addon_params={"entity_types": 类型A})
# 不要这样做：rag.addon_params["entity_types"] = 类型B

# ✅ 正确：不同目录
rag_小学 = LightRAG(working_dir="./小学_kg", addon_params={"entity_types": 类型A})
rag_初中 = LightRAG(working_dir="./初中_kg", addon_params={"entity_types": 类型B})
```

### 3. 在插入数据前替换提示词
```python
# 正确的顺序
prompt.PROMPTS.update(MATH_PROMPTS)  # 1. 先替换
rag.insert(文本)                      # 2. 再插入
```

### 4. 不需要指定语言
```python
# ❌ 不需要
addon_params={"entity_types": [...], "language": "Chinese"}

# ✅ 只需要实体类型
addon_params={"entity_types": [...]}
```

## 📖 详细文档

- 查看 `math_prompt_使用示例.py` 了解完整的代码示例
- 查看 `math_prompt_说明文档.md` 了解设计原理和详细说明

## 🔄 版本历史

### v2.0 (2026-02-03) - 重大更新
- ✅ 移除硬编码的实体类型，改为外部传入
- ✅ 简化语言相关说明，利用中文 prompt 的自然优势
- ✅ 添加多场景使用示例（小学/初中/高中/大学）
- ✅ 更新文档，强调正确的使用方式

### v1.0 (2026-02-03) - 初始版本
- 创建数学领域提示词
- 定义数学实体和关系类型
- 提供 Few-shot 示例

## 💡 设计理念

1. **灵活性优先**：实体类型根据场景动态配置，而非固定在 prompt 中
2. **简洁高效**：去除冗余说明，充分利用中文 prompt 的自然优势
3. **遵循架构**：符合 LightRAG 的 `{entity_types}` 占位符设计模式
4. **场景适配**：同一套 prompt 适配多种数学教育阶段

## 📧 反馈与贡献

如有问题或建议，欢迎反馈！

---

**版本**: v2.0  
**更新时间**: 2026-02-03  
**适用系统**: LightRAG
