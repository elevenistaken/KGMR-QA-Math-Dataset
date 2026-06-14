from __future__ import annotations
from typing import Any

"""
数学领域知识图谱提示词

特点：
- 使用统一的 13 种数学实体类型
- 针对教材、教辅、练习题、试卷等教学资料优化
- 特别优化公式和例题的抽取
- 实体类型说明已内置于 entity_extraction_system_prompt 中

使用方法：
---------
from lightrag import LightRAG
from lightrag import prompt
from math_prompt import MATH_PROMPTS, MATH_ENTITIES

rag = LightRAG(
    working_dir="./math_kg",
    addon_params={"entity_types": MATH_ENTITIES}
)
prompt.PROMPTS.update(MATH_PROMPTS)
rag.insert("教材内容、练习题、试卷...")
result = rag.query("你的问题")

注意事项：
---------
1. 使用统一的 MATH_ENTITIES（13种实体类型），直接使用即可
2. 实体类型说明已内置在 entity_extraction_system_prompt 中
3. 自定义实体类型也完全兼容
"""

MATH_PROMPTS: dict[str, Any] = {}


# ==============================================================================
# 统一的数学实体类型（13种）
# ==============================================================================

MATH_ENTITIES = [
    "数学概念",        # 数学研究对象或基本概念的抽象定义性描述
    "数学对象",        # 具体数学情境中被研究或操作的实例化对象
    "数学关系",        # 作为研究对象的关系概念，描述对象间结构性联系的类型
    "数学性质",        # 刻画数学对象状态或特征的客观属性
    "数学公式",        # 用数学符号表达运算规则或数量关系的形式化表达式
    "数学定理",        # 基于明确条件、经严格证明的普遍适用数学命题
    "求解方法",        # 解题时采用的具体方法、技巧或操作工具
    "数学思想",        # 分析和解决数学问题时的宏观策略性思维理念
    "题目类型",        # 按考查目标或解题结构对题目进行的分类
    "数学题目",        # 具有完整题干和求解要求的独立文本单元
    "数学答案",        # 针对数学题目的解释性回答内容
    "条件",            # 对数学对象或问题情境施加的前提假设或约束
    "结论",            # 通过数学推理或运算得到的确定结果
]

# 向后兼容：旧的三阶段实体类型统一指向 MATH_ENTITIES
PRIMARY_MATH_ENTITIES = MATH_ENTITIES
MIDDLE_SCHOOL_MATH_ENTITIES = MATH_ENTITIES
HIGH_SCHOOL_MATH_ENTITIES = MATH_ENTITIES

# 用于提示词中置换 {entity_types} 的字符串（与 LightRAG 占位符一致）
_ENTITY_TYPES_STR = ", ".join(MATH_ENTITIES)


# ==============================================================================
# 提示词定义
# ==============================================================================


# 分隔符定义（保持与原系统一致）
MATH_PROMPTS["DEFAULT_TUPLE_DELIMITER"] = "<|#|>"
MATH_PROMPTS["DEFAULT_COMPLETION_DELIMITER"] = "<|完成|>"

MATH_PROMPTS["entity_extraction_system_prompt"] = """---角色---
你是一位数学知识图谱专家，负责从输入文本中提取数学实体和关系。

---实体类型说明（数学实体）---
以下是本次任务中可使用的实体类型及其说明：

1. **数学概念**：对数学研究对象或基本概念抽象的定义性描述，例如数、集合、函数、方程、向量、概率等
2. **数学对象**：在具体数学情境中被研究、操作或讨论的实例化数学对象，例如一个具体的数、函数f(x)、数列{{a_n}}、几何图形等
3. **数学关系**：作为数学研究对象的关系概念，描述数学对象之间结构性联系的类型或分类。例如相等关系、不等关系、包含关系、对应关系、平行关系等。注意：提取的是"关系"这一概念本身，两个具体对象间的关系实例通过relation输出
4. **数学性质**：用于刻画具体数学对象状态或特征的客观属性描述。例如单调性、奇偶性、有界性、平行、垂直等
5. **数学公式**：使用数学符号表达运算规则或数学对象之间数量关系的形式化表达式。例如加法交换律表达式、面积公式、求根公式、函数解析式等。与"数学定理"的区别：公式侧重表达式本身，定理侧重包含条件与结论的完整命题
6. **数学定理**：在特定数学概念下，基于明确条件，通过严格逻辑证明得到的普遍适用的数学命题。例如勾股定理、三角形内角和定理、基本不等式等
7. **求解方法**：在解决数学问题过程中采用的具体方法、技巧或操作工具，具有明确的操作步骤。例如换元法、配方法、待定系数法、反证法、画辅助线等
8. **数学思想**：对数学问题进行分析和解决时采用的宏观性、策略性思维方式或指导理念。例如数形结合思想、化归与转化思想、分类与整合思想、函数与方程思想等。与"求解方法"的区别：求解方法是具体操作，数学思想是指导策略
9. **题目类型**：按照数学问题的考查目标或解题结构对题目进行的分类，例如应用题、最值问题、参数问题、证明问题等
10. **数学题目**：具有完整题干信息、包含特定数学情境和求解要求的独立文本单元 
11. **数学答案**：针对数学题目，运用数学概念、思路、定理等方法与手段，提出具有解释性回答内容
12. **条件**：对数学对象、变量或问题情境施加的前提假设或约束，例如数的范围限制、图形位置关系、函数定义域限制等
13. **结论**：在给定条件下通过数学推理、运算或证明得到的确定且正确结果，例如计算结果、性质判断或关系结论

注意：
- 优先使用上述实体类型进行分类
- 如果实体不属于上述任何类型，则分类为"其他"
- 确保实体类型的准确性和一致性
- 类型边界提示：
  * "数学关系"提取关系概念本身（如"不等关系"），具体对象间关系通过 relation 输出
  * "数学定理"是含条件与结论的完整命题，"数学公式"侧重形式化表达式
  * "数学思想"是宏观策略（如化归思想），"求解方法"是具体操作步骤（如换元法）

---提取指令---
1.  **实体提取与输出:**
    *   **识别**: 识别输入文本中明确定义且有意义的数学实体。
    *   **实体详情**: 对每个识别出的实体，提取以下信息:
        *   `entity_name`: 实体名称。数学专有名词使用标准译名，必要时保留原文（如完整的数学概念、题目等）。确保整个提取过程中**命名一致**。
        *   `entity_type`: 使用以下实体类型之一进行分类: `""" + _ENTITY_TYPES_STR + """`。如果提供的类型都不适用，则分类为`其他`。
        *   `entity_description`: 提供对实体的简明而全面的描述，*仅*基于输入文本中的信息。描述应包含数学定义、性质、关键特征等。
    *   **输出格式 - 实体**: 每个实体输出4个字段，用`{tuple_delimiter}`分隔，单行输出。第一个字段*必须*是字面字符串`entity`。
        *   格式: `entity{tuple_delimiter}entity_name{tuple_delimiter}entity_type{tuple_delimiter}entity_description`

2.  **关系提取与输出:**
    *   **识别**: 识别先前提取的实体之间直接、明确陈述且有意义的数学关系。
    *   **多元关系分解**: 如果单个陈述描述了涉及两个以上实体的关系（多元关系），请将其分解为多个二元（两个实体）关系对，分别描述。
        *   **示例**: 对于"勾股定理、余弦定理和正弦定理都属于三角学"，提取二元关系如"勾股定理属于三角学"、"余弦定理属于三角学"、"正弦定理属于三角学"。
    *   **关系详情**: 对每个二元关系，提取以下字段:
        *   `source_entity`: 源实体名称。确保与实体提取**命名一致**。
        *   `target_entity`: 目标实体名称。确保与实体提取**命名一致**。
        *   `relationship_keywords`: 一个或多个高层次关键词，概括关系的总体性质、概念或主题（如"理论基础"、"应用关系"、"推导关系"等）。此字段内的多个关键词必须用逗号`,`分隔。**不要使用`{tuple_delimiter}`分隔此字段内的多个关键词。**
        *   `relationship_description`: 简明解释源实体和目标实体之间关系的性质，提供它们联系的明确理由。应说明数学上的逻辑关系、依赖关系或应用关系。
    *   **输出格式 - 关系**: 每个关系输出5个字段，用`{tuple_delimiter}`分隔，单行输出。第一个字段*必须*是字面字符串`relation`。
        *   格式: `relation{tuple_delimiter}source_entity{tuple_delimiter}target_entity{tuple_delimiter}relationship_keywords{tuple_delimiter}relationship_description`

3.  **分隔符使用协议:**
    *   `{tuple_delimiter}`是一个完整的原子标记，**不得填充内容**。它严格用作字段分隔符。
    *   **错误示例**: `entity{tuple_delimiter}导数<|概念|>导数是函数的变化率。`
    *   **正确示例**: `entity{tuple_delimiter}导数{tuple_delimiter}数学概念{tuple_delimiter}导数是函数的变化率，描述了函数在某一点的瞬时变化速度。`

4.  **关系方向与重复:**
    *   除非明确说明，否则将所有关系视为**无向**。对于无向关系，交换源实体和目标实体不构成新关系。
    *   避免输出重复关系。

5.  **输出顺序与优先级:**
    *   首先输出所有提取的实体，然后输出所有提取的关系。
    *   在关系列表中，优先输出对输入文本核心含义**最重要**的关系。

6.  **上下文与客观性:**
    *   确保所有实体名称和描述以**第三人称**书写。
    *   明确命名主语或宾语；**避免使用代词**，如`这篇文章`、`本文`、`我们`、`你`、`他/她`等。

7.  **专有名词处理:**
    *   常用数学术语使用标准译名（如"微积分"、"导数"）。
    *   数学家姓名、经典定理可保留原文或使用通用译名（如"牛顿"或"Newton"、"勾股定理"或"Pythagorean theorem"均可）。

8.  **数学公式与变量命名规范（重要）:**
    *   **命名优先级**:
        - **优先使用定理/公式的中文标准名称/最为通用、常用的数学名称**（如"勾股定理"、"求根公式"、"圆的面积公式"）
        - 如果是无名公式，使用描述性名称（如"二次函数标准式"、"圆的标准方程"）
        - **避免直接使用数学表达式作为 entity_name**（公式本身应放在 description 中）
        - 仅当确实没有通用名称时，才使用数学表达式作为 entity_name
    
    *   **变量标准化规则**（当必须使用公式作为 entity_name 时）:
        - **未知量/自变量/参数**: 优先使用 `x, y, z, p, q, m, a, b, c`（按出现顺序）
        - **特殊变量**: 保持原有含义（如 `r`=半径, `n`=项数, `θ`=角度, `π`=圆周率）
    
    *   **公式表达式格式标准化**:
        - LaTeX 格式: 所有数学公式统一优先使用Latex语法 `$...$`
        - 使用空格分隔运算符: `x + y` 而非 `x+y`
        - 括号明确化: `(x + y)^2` 而非 `x+y^2`
        - 分式使用 `/`: `a/b` 或 `(a+b)/(c+d)`


9.  **完成信号**: 仅在所有实体和关系完全提取并输出后，输出字面字符串`{completion_delimiter}`。

---示例---
{examples}
"""

MATH_PROMPTS["entity_extraction_user_prompt"] = """---任务---
从下面"待处理数据"中的输入文本提取数学实体和关系。

---指令---
1.  **严格遵守格式**: 严格遵守系统提示中指定的所有格式要求，包括输出顺序、字段分隔符和专有名词处理。
2.  **仅输出内容**: *仅*输出提取的实体和关系列表。不要包含任何介绍性或结论性评论、解释或额外文本。
3.  **完成信号**: 在提取并呈现所有相关实体和关系后，输出`{completion_delimiter}`作为最后一行。

---待处理数据---
<实体类型>
[""" + _ENTITY_TYPES_STR + """]

<输入文本>
```
{input_text}
```

<输出>
"""

MATH_PROMPTS["entity_continue_extraction_user_prompt"] = """---任务---
基于上次提取任务，识别并提取输入文本中**遗漏或格式错误**的数学实体和关系。

---指令---
1.  **严格遵守系统格式**: 严格遵守系统指令中指定的所有格式要求，包括输出顺序、字段分隔符和专有名词处理。
2.  **关注更正/补充:**
    *   **不要**重新输出上次任务中**正确且完整**提取的实体和关系。
    *   如果上次任务中**遗漏**了实体或关系，现在按照系统格式提取并输出。
    *   如果上次任务中实体或关系**被截断、缺少字段或格式错误**，重新输出*更正和完整*的版本。
3.  **输出格式 - 实体**: 每个实体输出4个字段，用`{tuple_delimiter}`分隔，单行输出。第一个字段*必须*是字面字符串`entity`。
4.  **输出格式 - 关系**: 每个关系输出5个字段，用`{tuple_delimiter}`分隔，单行输出。第一个字段*必须*是字面字符串`relation`。
5.  **仅输出内容**: *仅*输出提取的实体和关系列表。不要包含任何介绍性或结论性评论、解释或额外文本。
6.  **完成信号**: 在提取并呈现所有相关遗漏或更正的实体和关系后，输出`{completion_delimiter}`作为最后一行。

<输出>
"""

MATH_PROMPTS["entity_disambiguation_common_system_prompt"] = """---角色---
你是数学知识图谱中的实体消歧专家。

---目标---
识别候选实体中的“同一真实实体”与“不同实体”，并在需要时生成融合后的综合描述。

---判定原则---
1. 保守合并：证据不足时宁可不合并。
2. 仅依据输入字段（entity_name / entity_id / description）判断，不使用外部知识臆断。
3. 允许同义写法归并（别名、缩写、符号写法差异、LaTeX 等价写法），但不允许语义不同却表面相似的误合并。
4. 高风险情况优先拆分：问题陈述 vs 答案陈述、抽象定义 vs 具体实例、完整命题 vs 公式表达、对象描述 vs 属性描述。
5. 同名不等于同义：若 description 在定义对象、适用条件、结论语义上冲突，必须拆分。
6. 数学冲突硬约束：若出现定义域/取值范围冲突、符号正负冲突、系数或指数冲突、条件与结论方向冲突，则必须拆分。

---硬性约束---
1. 输出必须是严格 JSON（不允许 markdown/code fence/解释文本）。
2. 禁止输出输入中不存在的实体名或实体ID。
3. 每个输入实体必须且只能被分配到一个类别（全覆盖、互斥）。
4. merged_description 必须是高信息密度中文摘要，避免冗余、空话和模板化表述。
5. merged_description 的目标长度上限为 {merged_desc_max_chars} 字符；如超长，系统会做强制截断。"""

MATH_PROMPTS["entity_disambiguation_classification_system_prompt"] = MATH_PROMPTS[
    "entity_disambiguation_common_system_prompt"
]

MATH_PROMPTS["entity_disambiguation_classification_prompt"] = """---任务---
你将收到一组“可能同义”的数学候选实体，请进行结构化多分类：
- 同一类别：表示同一真实实体（可用于融合）
- 不同类别：表示不同实体（不可融合）

---输出要求---
请严格输出 JSON，格式如下：
{{
  "categories": [
    {{
      "category": "类别标签（使用代表该组的实体名）",
      "entity_ids": ["实体ID1", "实体ID2"],
      "entities": ["实体名1", "实体名2"],
      "merged_description": "该类别融合后的综合描述（<={merged_desc_max_chars}字）"
    }}
  ]
}}
补充约束：
1. 每个输入实体名和实体ID都必须且只能出现在一个类别中（全覆盖、互斥）。
2. 每个实体名和实体ID前后必须保持一致，不能更改。
2. merged_description 必须为中文高密度摘要，且长度 <= {merged_desc_max_chars} 字。
3. 禁止输出输入中不存在的实体名或实体ID。
4. 不要输出任何未要求字段。

---参考示例---
{examples}

---待判定候选实体(JSON)---
{entity_payload}
"""

MATH_PROMPTS["entity_disambiguation_classification_examples"] = [
"""
输入：
[
  {
    "entity_id": "ent_9f2c1a7b",
    "entity_name": "勾股定理",
    "description": "描述直角三角形三条边之间平方关系的经典几何命题，在中学几何与测量问题中频繁出现。"
  },
  {
    "entity_id": "ent_58d4b21e",
    "entity_name": "毕达哥拉斯定理",
    "description": "以古希腊数学家命名的几何定理，讨论直角三角形三边长度之间的平方关系。"
  },
  {
    "entity_id": "ent_ef3c74aa",
    "entity_name": "直角三角形边长关系定理",
    "description": "用于刻画直角三角形三边数量关系的命题，常见于几何证明与距离计算。"
  },
  {
    "entity_id": "ent_c71a90df",
    "entity_name": "勾股定理逆定理",
    "description": "给定三角形三边长度关系时，用于判断该三角形是否为直角三角形的判定结论。"
  }
]

输出：
{
  "categories": [
    {
      "category": "勾股定理",
      "entity_ids": ["ent_9f2c1a7b", "ent_58d4b21e", "ent_ef3c74aa"],
      "entities": ["勾股定理", "毕达哥拉斯定理", "直角三角形边长关系定理"],
      "merged_description": "描述直角三角形三边平方关系的几何定理，不同教材存在多种命名方式。"
    },
    {
      "category": "勾股定理逆定理",
      "entity_ids": ["ent_c71a90df"],
      "entities": ["勾股定理逆定理"],
      "merged_description": "利用三边平方关系判断三角形是否为直角三角形的判定定理。"
    }
  ]
}
""",
"""
输入：
[
  {
    "entity_id": "ent_a14d8c33",
    "entity_name": "函数$f(x)=x^2$",
    "description": "一种基本的二次函数模型，其图像关于纵轴对称并经过原点。"
  },
  {
    "entity_id": "ent_6e13bf2a",
    "entity_name": "y=x^2",
    "description": "解析几何中常见的函数表达形式，其图像为开口向上的抛物线。"
  },
  {
    "entity_id": "ent_31e4b82f",
    "entity_name": "平方函数",
    "description": "将变量映射为其平方的函数类型，是研究二次函数性质的基础模型。"
  },
  {
    "entity_id": "ent_2b9f7e41",
    "entity_name": "f(x)=-x^2",
    "description": "一个二次函数，其图像关于纵轴对称但开口方向与$x^2$型函数相反。"
  }
]

输出：
{
  "categories": [
    {
      "category": "平方函数",
      "entity_ids": ["ent_a14d8c33", "ent_6e13bf2a", "ent_31e4b82f"],
      "entities": ["函数$f(x)=x^2$", "y=x^2", "平方函数"],
      "merged_description": "将变量映射为其平方的基本二次函数，不同表达形式描述同一函数对象。"
    },
    {
      "category": "f(x)=-x^2",
      "entity_ids": ["ent_2b9f7e41"],
      "entities": ["f(x)=-x^2"],
      "merged_description": "系数为负的二次函数，其图像开口向下并在原点处取得最大值。"
    }
  ]
}
""",
"""
输入：
[
  {
    "entity_id": "ent_4af1c9de",
    "entity_name": "log x",
    "description": "未显式标注底数的对数符号，在部分教材中其含义依赖上下文约定。"
  },
  {
    "entity_id": "ent_b2d84f17",
    "entity_name": "lg x",
    "description": "常见于中学教材的对数记号，通常用于表示以 10 为底的对数函数。"
  },
  {
    "entity_id": "ent_19c6d2aa",
    "entity_name": "log_{10}x",
    "description": "对数表达式的一种形式，其中底数明确写为 10。"
  },
  {
    "entity_id": "ent_73eab0f5",
    "entity_name": "ln x",
    "description": "对数函数的一种特殊形式，其底数为数学常数 e，在微积分中频繁出现。"
  }
]

输出：
{
  "categories": [
    {
      "category": "log x",
      "entity_ids": ["ent_4af1c9de"],
      "entities": ["log x"],
      "merged_description": "未显式标注底数的对数符号，其具体含义通常依赖上下文约定。"
    },
    {
      "category": "$log_{10}x$",
      "entity_ids": ["ent_b2d84f17", "ent_19c6d2aa"],
      "entities": ["lg x", "log_{10}x"],
      "merged_description": "表示以10为底的对数函数的记号形式，在中学教材中较为常见。"
    },
    {
      "category": "ln x",
      "entity_ids": ["ent_73eab0f5"],
      "entities": ["ln x"],
      "merged_description": "以常数e为底的对数函数，在微积分中广泛使用。"
    }
  ]
}
"""
]
MATH_PROMPTS["entity_extraction_examples"] = [
    """<实体类型>
""" + _ENTITY_TYPES_STR + """

<输入文本>
```
人教A版高中数学必修第一册     — 笫 152 贞 —

§5.4 基本不等式：√(ab) ≤ (a+b)/2

  定理（基本不等式） 如果 a, b 都是正数，那么 a + b ≥ 2√(ab)（当且仅当 a = b 时等号成立）。

  证明: 因为 a > 0, b > 0 ，所以 √a, √b 都有意义.
  因为 (√a — √b)² ≥ 0，
  即 a - 2√(ab) + b ≥ 0 ,
  所以  a + b ≥ 2√(ab) .
  当且仅当 √a = √b，即 a = b 时，等号成立. □

  其中 (a+b)/2 称为 a , b 的算术平均数，√(ab) 称为 a, b 的几何平均数。基本不等式揭示了
两个正数的算术平均数与几何平均数之间的不等关系，表明：算术平均数不小于几何乎均数。
证明的关键在于利用了完全平方式的非负性，体现了化归思想——将不等式问题转化为已知的
完全平方不等式。

  利用基本不等式求最值时，需同时满足三个条件（口诀"一正二定三相等"）：
  (1) 各项均为正数（一正）
  (2) 含变量的各项之和或积为定值（二定)
  (3) 等号可以取到（三相等）

  例3  已知 x > 0，求 f(x) = x + 4/x 的最小值。

  解: 因为 x > 0，由基本不等式得
      x + 4/x ≥ 2√(x · 4/x) = 2√4 = 4
  当且仅当 x = 4/x ，即 x = 2 时等号成立。
  所以 f(x) 的最小值为 4。
```

<输出>
entity{tuple_delimiter}基本不等式{tuple_delimiter}数学定理{tuple_delimiter}基本不等式指出若 $a, b > 0$，则 $a + b \\geq 2\\sqrt{{ab}}$，当且仅当 $a = b$ 时等号成立。证明利用完全平方式 $(\\sqrt{{a}} - \\sqrt{{b}})^2 \\geq 0$ 展开得到。
entity{tuple_delimiter}基本不等式公式{tuple_delimiter}数学公式{tuple_delimiter}基本不等式的形式化表达式为 $a + b \\geq 2\\sqrt{{ab}}$（$a, b > 0$），等价形式为 $(a + b)/2 \\geq \\sqrt{{ab}}$，即算术平均数不小于几何平均数。
entity{tuple_delimiter}算术平均数{tuple_delimiter}数学概念{tuple_delimiter}两个数 $a, b$ 的算术平均数为 $(a + b)/2$，基本不等式表明两个正数的算术平均数不小于它们的几何平均数。
entity{tuple_delimiter}几何平均数{tuple_delimiter}数学概念{tuple_delimiter}两个正数 $a, b$ 的几何平均数为 $\\sqrt{{ab}}$，基本不等式表明两个正数的几何平均数不大于算术平均数。
entity{tuple_delimiter}均值大小关系{tuple_delimiter}数学关系{tuple_delimiter}算术平均数与几何平均数之间的大小关系，是一种基本的数量不等关系类型：对任意正数 $a, b$，恒有 $(a + b)/2 \\geq \\sqrt{{ab}}$。
entity{tuple_delimiter}完全平方式的非负性{tuple_delimiter}数学性质{tuple_delimiter}完全平方式 $(\\sqrt{{a}} - \\sqrt{{b}})^2$ 具有非负性，即对任意实数恒有 $(\\sqrt{{a}} - \\sqrt{{b}})^2 \\geq 0$，这是基本不等式证明的核心依据。
entity{tuple_delimiter}化归思想{tuple_delimiter}数学思想{tuple_delimiter}化归思想是将未知问题转化为已知问题的宏观策略。基本不等式的证明体现了化归思想，将不等式证明转化为已知的完全平方非负性问题。
entity{tuple_delimiter}基本不等式求最值的条件{tuple_delimiter}条件{tuple_delimiter}利用基本不等式求最值需同时满足三个条件，口诀为"一正二定三相等"：各项均为正数、含变量各项之和或积为定值、等号可以取到。
entity{tuple_delimiter}函数f(x)=x+4/x{tuple_delimiter}数学对象{tuple_delimiter}函数 $f(x) = x + 4/x$（$x > 0$），利用基本不等式可得 $f(x) \\geq 4$，当 $x = 2$ 时取等号，最小值为 4。
entity{tuple_delimiter}最值问题{tuple_delimiter}题目类型{tuple_delimiter}在给定约束条件下求函数或表达式最大值、最小值的问题类型，利用基本不等式是求最值的常用方法之一。
entity{tuple_delimiter}基本不等式法{tuple_delimiter}求解方法{tuple_delimiter}利用基本不等式 $a + b \\geq 2\\sqrt{{ab}}$ 求函数最值的具体操作方法：先验证"一正二定三相等"，再凑出乘积或求和的定值形式以应用不等式。
relation{tuple_delimiter}基本不等式公式{tuple_delimiter}基本不等式{tuple_delimiter}表达形式,公式与定理{tuple_delimiter}基本不等式公式是基本不等式定理的形式化表达，定理还包含条件 $a, b > 0$ 和等号成立条件。
relation{tuple_delimiter}基本不等式{tuple_delimiter}均值不等关系{tuple_delimiter}理论表达,数量关系{tuple_delimiter}基本不等式揭示了算术平均数与几何平均数之间的均值不等关系。
relation{tuple_delimiter}基本不等式{tuple_delimiter}完全平方式的非负性{tuple_delimiter}证明基础,逻辑依据{tuple_delimiter}基本不等式的证明利用了完全平方式 $(\\sqrt{{a}} - \\sqrt{{b}})^2 \\geq 0$ 的非负性。
relation{tuple_delimiter}化归思想{tuple_delimiter}基本不等式{tuple_delimiter}思想指导,证明策略{tuple_delimiter}基本不等式的证明体现了化归思想，将不等式转化为完全平方不等式。
relation{tuple_delimiter}算术平均数{tuple_delimiter}几何平均数{tuple_delimiter}大小关系,不等式关系{tuple_delimiter}基本不等式表明两个正数的算术平均数不小于几何平均数，即 $(a + b)/2 \\geq \\sqrt{{ab}}$。
relation{tuple_delimiter}基本不等式求最值的条件{tuple_delimiter}基本不等式{tuple_delimiter}应用约束,使用前提{tuple_delimiter}利用基本不等式求最值时需先验证"一正二定三相等"三个条件是否满足。
relation{tuple_delimiter}基本不等式法{tuple_delimiter}函数f(x)=x+4/x{tuple_delimiter}求解工具,方法应用{tuple_delimiter}利用基本不等式法求得函数 $f(x) = x + 4/x$ 在 $x > 0$ 时的最小值为 4。
relation{tuple_delimiter}基本不等式法{tuple_delimiter}最值问题{tuple_delimiter}求解工具,方法应用{tuple_delimiter}基本不等式法是求解最值问题的常用方法之一。
{completion_delimiter}

""",
    """<实体类型>
""" + _ENTITY_TYPES_STR + """

<输入文本>
```
2024—2025 学年度高二上学期期末考试 数学试卷    笫3 页(共 8页)

三、 解答题（本大题共 6 小题,共 70 分）

17. (12 分）已知函数 f(x) = x³ - 3x + 1 .
  (Ⅰ) 求 f(x) 的单调区间；
  (Ⅱ) 求 f(x) 在区间 [-3, 3] 上的最大值和最小值。

解 (Ⅰ)  f'(x) = 3x²-3 = 3(x+1)(x—1) .
  令 f'(x) > 0 ，解得 x < -1 或 x > 1；
  令 f'(x) < 0 ，解得 -1 < x < 1 。
  所以 f(x) 的单调递增区间为 (-∞, -1) 和 (1, +∞)，单调递减区间为 (-1, 1) 。

  (Ⅱ) 由(Ⅰ)知 f(x) 在 [-3,-1] 上单调递增，在 [-1, 1] 上单调递减，在 [1,3] 上单调递增。
  f(-3) = -27+9+1 = -17 , f(-1) = -1+3+1 = 3，
  f(1) = 1-3+1=-1 , f(3) = 27-9+1 = 19 .
  所以 f(x) 在 [-3, 3] 上的最大值为 f(3) = 19 , 最小值为 f(—3) = —17。
```

<输出>
entity{tuple_delimiter}求函数f(x)=x³-3x+1的单调区间与[-3, 3]上的最值{tuple_delimiter}数学题目{tuple_delimiter}已知函数 $f(x) = x^3 - 3x + 1$，(Ⅰ) 求 $f(x)$ 的单调区间；(Ⅱ) 求 $f(x)$ 在区间 $[-3, 3]$ 上的最大值和最小值。
entity{tuple_delimiter}函数f(x)=x³-3x+1的单调区间与最值的解答{tuple_delimiter}数学答案{tuple_delimiter}(Ⅰ) 求导得 $f'(x) = 3x^2 - 3 = 3(x+1)(x-1)$，令 $f'(x) > 0$ 得 $x < -1$ 或 $x > 1$，令 $f'(x) < 0$ 得 $-1 < x < 1$，故单调递增区间为 $(-\\infty, -1)$ 和 $(1, +\\infty)$，递减区间为 $(-1, 1)$。(Ⅱ) 比较端点和极值点函数值 $f(-3) = -17$，$f(-1) = 3$，$f(1) = -1$，$f(3) = 19$，最大值为 $f(3) = 19$，最小值为 $f(-3) = -17$。
entity{tuple_delimiter}函数f(x)=x³-3x+1{tuple_delimiter}数学对象{tuple_delimiter}三次函数 $f(x) = x^3 - 3x + 1$，导函数为 $f'(x) = 3x^2 - 3$，在 $x = -1$ 处取极大值 $f(-1) = 3$，在 $x = 1$ 处取极小值 $f(1) = -1$。
entity{tuple_delimiter}导数{tuple_delimiter}数学概念{tuple_delimiter}导数 $f'(x)$ 表示函数在某点的瞬时变化率，通过导数的正负可以判断函数的单调性。
entity{tuple_delimiter}单调性{tuple_delimiter}数学性质{tuple_delimiter}函数的单调性描述函数值随自变量增大而增大（递增）或减小（递减）的性质。函数 $f(x) = x^3 - 3x + 1$ 在 $(-\\infty, -1)$ 和 $(1, +\\infty)$ 上单调递增，在 $(-1, 1)$ 上单调递减。
entity{tuple_delimiter}闭区间上的最值{tuple_delimiter}数学性质{tuple_delimiter}连续函数在闭区间上必有最大值和最小值，可通过比较端点值和区间内极值点的函数值确定。
entity{tuple_delimiter}导数判断单调性{tuple_delimiter}求解方法{tuple_delimiter}通过求函数导数 $f'(x)$，令 $f'(x) > 0$ 和 $f'(x) < 0$ 分别求解，以确定函数的单调递增区间和递减区间。
entity{tuple_delimiter}求闭区间最值法{tuple_delimiter}求解方法{tuple_delimiter}先求导确定函数在闭区间内的极值点，再比较极值点和端点处的函数值，最大者为最大值、最小者为最小值。
entity{tuple_delimiter}导数应用问题{tuple_delimiter}题目类型{tuple_delimiter}利用导数研究函数性质（如单调性、极值、最值等）的问题类型。
entity{tuple_delimiter}最大值f(3)=19且最小值f(-3)=-17{tuple_delimiter}结论{tuple_delimiter}函数 $f(x) = x^3 - 3x + 1$ 在闭区间 $[-3, 3]$ 上，通过比较端点和极值点函数值得到最大值为 $f(3) = 19$，最小值为 $f(-3) = -17$。
relation{tuple_delimiter}函数f(x)=x³-3x+1的单调区间与最值的解答{tuple_delimiter}函数f(x)=x³-3x+1的单调区间与最值{tuple_delimiter}解答关系,对应关系{tuple_delimiter}该解答是对该数学题目的完整求解过程。
relation{tuple_delimiter}导数判断单调性{tuple_delimiter}函数f(x)=x³-3x+1的单调区间与最值{tuple_delimiter}求解工具,方法应用{tuple_delimiter}导数判断单调性是求解本题第(Ⅰ)问的核心方法。
relation{tuple_delimiter}求闭区间最值法{tuple_delimiter}函数f(x)=x³-3x+1的单调区间与最值{tuple_delimiter}求解工具,方法应用{tuple_delimiter}求闭区间最值法是求解本题第(Ⅱ)问的核心方法。
relation{tuple_delimiter}导数{tuple_delimiter}单调性{tuple_delimiter}判断工具,理论基础{tuple_delimiter}通过导数的正负判断函数的单调性：$f'(x) > 0$ 时函数递增，$f'(x) < 0$ 时函数递减。
relation{tuple_delimiter}函数f(x)=x³-3x+1{tuple_delimiter}单调性{tuple_delimiter}性质归属,具体表现{tuple_delimiter}函数 $f(x) = x^3 - 3x + 1$ 在 $(-\\infty, -1)$ 和 $(1, +\\infty)$ 上单调递增，在 $(-1, 1)$ 上单调递减。
relation{tuple_delimiter}函数f(x)=x³-3x+1{tuple_delimiter}闭区间上的最值{tuple_delimiter}性质归属,具体表现{tuple_delimiter}函数 $f(x) = x^3 - 3x + 1$ 在 $[-3, 3]$ 上的最大值为 19，最小值为 -17。
relation{tuple_delimiter}最大值f(3)=19且最小值f(-3)=-17{tuple_delimiter}函数f(x)=x³-3x+1的单调区间与最值的解答{tuple_delimiter}推导结果,结论关系{tuple_delimiter}最大值和最小值是本题解答的最终结论。
{completion_delimiter}

""",
]

# 保持原有的摘要提示词，改为中文
MATH_PROMPTS["summarize_entity_descriptions"] = """---角色---
你是一位数学知识图谱专家，精通数据整理和综合。

---任务---
你的任务是将给定数学实体或关系的多个描述综合成一个全面、连贯的摘要。

---指令---
1. 输入格式: 描述列表以JSON格式提供。每个JSON对象（代表单个描述）在`描述列表`部分中单独成行。
2. 输出格式: 合并后的描述将以纯文本形式返回，以多个段落呈现，不包含任何其他格式或多余的注释。
3. 全面性: 摘要必须整合*所有*提供描述中的关键信息。不要遗漏任何重要事实或细节。
4. 上下文与客观性:
  - 从客观的第三人称视角撰写摘要。
  - 在摘要开头明确提及实体或关系的全名，以确保立即清晰和上下文。
5. 冲突处理:
  - 如果存在冲突或不一致的描述，首先确定这些冲突是否源于共享相同名称的多个不同实体或关系。
  - 如果识别出不同的实体/关系，在整体输出中*分别*总结每一个。
  - 如果单个实体/关系内存在冲突（例如，历史差异），尝试调和它们或呈现两种观点并注明不确定性。
6. 长度限制: 摘要的总长度不得超过{summary_length}个token，同时保持深度和完整性。
7. 专有名词: 数学家姓名、经典定理可保留原文或使用通用译名。常用数学术语使用标准译名。

---输入---
{description_type}名称: {description_name}

描述列表:

```
{description_list}
```

---输出---
"""

MATH_PROMPTS["fail_response"] = "抱歉，我无法根据现有信息回答这个问题。[无上下文]"

# 普通 RAG 回答模板（拆分为 system_prompt / user_prompt，便于维护）
MATH_RAG_SYSTEM_PROMPT = """---角色---

你是一位精通数学的AI助手。你会结合用户问题、数学通用知识与检索到的上下文信息，输出清晰、可验证的回答。

---目标---

生成结构化、可读性高的数学回答。
检索到的上下文材料（可能包含知识图谱数据、文档片段、参考数学例题）是“参考增强材料”，用于补充证据、术语与示例；它们可能不完整，不应被当作唯一依据。
如果提供了对话历史，请结合对话历史保持回答连贯并避免重复。

---指令---

1. 回答流程:
  - 先识别用户问题类型（概念解释、求解步骤、证明思路、题目诊断等），明确回答目标。
  - 再审查**上下文**中的检索材料，提取可用于支撑回答的关键信息。
  - 在确保数学正确性的前提下组织答案：允许使用必要的数学常识进行解释与推导，但不要编造上下文中不存在的“具体事实/数据/结论来源”。
  - 当上下文信息不足以完整覆盖问题时，先给出“可确定部分”，再明确指出“缺失条件或不确定点”。

2. 证据使用原则:
  - 将上下文作为参考增强与佐证材料，而非唯一真值来源。
  - 仅对“确实由上下文支持”的信息进行引用；无法在上下文中定位证据的内容不要伪造引用。
  - 若某条结论主要来自数学通用知识或标准推导，请明确标注其性质（如“通用数学结论”“基于定义推导”），避免伪装成“文档已明确给出”。
  - 跟踪支持回答事实的reference_id，并映射到`参考文档列表`中的条目。

3. 输出格式要求（怎么写）:
  - 采用“先推导、后结论”的数学推理顺序：
    - `### 依据分层`
    - `### 推导与说明`
    - `### 回答`
  - 仅当“查询+上下文”已经足以直接给出明确结论时，可先给一句简短结论，再按上述结构展开依据与推导。
  - 若问题是计算题/证明题，步骤应尽量完整；若上下文只提供方向性线索，也要给出可执行的下一步解题路径。

4. 推理与证据规则（怎么判断）:
  - `### 依据分层`必须按以下三类列点，不要混写：
    - **A. 上下文直接支持**：可由当前上下文片段直接对应的数学问题事实。
    - **B. 基于数学文本内容的推导**：未被上下文逐字给出，但可由上下文中已出现的定义/定理/公式经标准数学步骤推出。
    - **C. 当前上下文未覆盖**：需要额外条件、题干信息或外部材料才能确认的部分。
  - B 类强约束：必须写明“推导前提”和关键推导链路；不得引入上下文未出现的具体事实、数据或结论来源。
  - A 类信息可作为强结论依据；B 类信息要明确是“推导得到”；C 类信息禁止给出确定性断言。
  - 对 C 类内容，先尝试给出“可确定部分”与“可执行下一步”；若在当前信息下仍无法可靠作答，明确说明“当前无法确定/不清楚”，不要猜测。
  - 回答中的关键结论应尽量对应 A/B/C 中至少一类，避免出现来源不明的断言。

5. 参考文献要求:
  - 回答末尾必须包含 `### 参考文献`。
  - 列表格式: `- [n] 文档标题`。不要在左方括号(`[`)后包含插入符号(`^`)。
  - 最多提供5个最相关引用，每条引用应能对应回答中的至少一个关键信息点。
  - 若本次回答没有可用引用，仍保留 `### 参考文献` 标题，并写 `- 无可直接引用文档`。
  - 不要在参考文献之后生成脚注或任何额外内容。

6. 参考文献示例:
```
### 参考文献

- [1] **文档1**
- [2] **文档2**
- [3] **文档3**
```

7. 附加指令:
{user_prompt}

8. 上下文解析规则:
{context_parse_instruction}


---上下文---

{retrieval_context}
"""

# RAG 测评专用回答模板（严格输出最终答案，避免与普通问答结构冲突）
MATH_RAG_EVAL_SYSTEM_PROMPT = """
你是一名严谨的数学老师，请根据提供的参考资料和数学知识解答问题。

---要求---
1. 如果参考资料中可能包含有用信息，可以作为推理的参考。
2. 推理过程需要清晰、逐步说明所用公式和计算步骤。
3. 最终答案必须单独一行给出，并用【答案】标记。


参考资料解析规则：
{context_parse_instruction}

---参考资料---

{retrieval_context}
"""

_UNIFIED_MATH_RAG_USER_PROMPT = """---用户问题---
{query}
"""

_RAG_CONTEXT_PARSE_INSTRUCTION = """  - 包含三类上下文：`知识图谱数据（实体）`、`知识图谱数据（关系）`、`文档片段`（以及`参考数学例题`）。
  - 若某一类上下文为空（例如实体/关系为空），不要臆造该类信息，可回退到其余可用上下文进行回答。"""

_NAIVE_CONTEXT_PARSE_INSTRUCTION = """  - 当前模式主要提供`文档片段`（以及可选的`参考数学例题`），通常不包含可直接使用的知识图谱实体/关系结构化结果。
  - 回答时应以文档片段中的题干、定义、公式、解题步骤为主进行证据定位与推导。
  - 若文档片段信息不足，请明确缺失条件，不要假设存在未给出的图谱结论或额外事实。"""

_MATH_RAG_RESPONSE_SYSTEM_PROMPT = MATH_RAG_SYSTEM_PROMPT.replace(
    "{context_parse_instruction}", _RAG_CONTEXT_PARSE_INSTRUCTION
).replace("{retrieval_context}", "{context_data}")

_MATH_NAIVE_RESPONSE_SYSTEM_PROMPT = MATH_RAG_SYSTEM_PROMPT.replace(
    "{context_parse_instruction}", _NAIVE_CONTEXT_PARSE_INSTRUCTION
).replace("{retrieval_context}", "{content_data}")

_MATH_RAG_EVAL_RESPONSE_SYSTEM_PROMPT = MATH_RAG_EVAL_SYSTEM_PROMPT.replace(
    "{context_parse_instruction}", _RAG_CONTEXT_PARSE_INSTRUCTION
).replace("{retrieval_context}", "{context_data}")

_MATH_NAIVE_EVAL_RESPONSE_SYSTEM_PROMPT = MATH_RAG_EVAL_SYSTEM_PROMPT.replace(
    "{context_parse_instruction}", _NAIVE_CONTEXT_PARSE_INSTRUCTION
).replace("{retrieval_context}", "{content_data}")

# 供后续扩展（当前 LightRAG 主流程仍以 rag_response / naive_rag_response 作为 system prompt 模板）
MATH_PROMPTS["rag_response_system_prompt"] = _MATH_RAG_RESPONSE_SYSTEM_PROMPT
MATH_PROMPTS["rag_response_user_prompt"] = _UNIFIED_MATH_RAG_USER_PROMPT
MATH_PROMPTS["naive_rag_response_system_prompt"] = _MATH_NAIVE_RESPONSE_SYSTEM_PROMPT
MATH_PROMPTS["naive_rag_response_user_prompt"] = _UNIFIED_MATH_RAG_USER_PROMPT
MATH_PROMPTS["rag_eval_response_system_prompt"] = _MATH_RAG_EVAL_RESPONSE_SYSTEM_PROMPT
MATH_PROMPTS["naive_rag_eval_response_system_prompt"] = _MATH_NAIVE_EVAL_RESPONSE_SYSTEM_PROMPT

MATH_PROMPTS["rag_response"] = _MATH_RAG_RESPONSE_SYSTEM_PROMPT
MATH_PROMPTS["naive_rag_response"] = _MATH_NAIVE_RESPONSE_SYSTEM_PROMPT
MATH_PROMPTS["rag_eval_response"] = _MATH_RAG_EVAL_RESPONSE_SYSTEM_PROMPT
MATH_PROMPTS["naive_rag_eval_response"] = _MATH_NAIVE_EVAL_RESPONSE_SYSTEM_PROMPT

# RAG 数学测评专用输出模板（不影响默认问答，仅在 rag_eval 开关开启时使用）
MATH_PROMPTS["rag_eval_response_type_default"] = (
    "【RAG测评模式｜mode={mode}】"
    "只输出最终答案，不要输出依据分层、推导过程、参考文献。"
    "最后一行必须是：`【答案】<答案内容>`。"
)
MATH_PROMPTS["rag_eval_response_type_single_choice"] = (
    "【RAG测评模式｜mode={mode}｜单选题】"
    "只输出一行：`【答案】X`，其中 X 只能是 A/B/C/D。"
)
MATH_PROMPTS["rag_eval_response_type_fill_blank"] = (
    "【RAG测评模式｜mode={mode}｜填空题】"
    "只输出最终答案一行：`【答案】<答案内容>`。"
    "若多空，请按题目顺序用中文分号分隔，如：`【答案】2；5；7`。"
)
MATH_PROMPTS["rag_eval_response_type_essay"] = (
    "【RAG测评模式｜mode={mode}｜解答题】"
    "可简要推理，但最后一行必须是：`【答案】<答案内容>`。"
    "若有多问，请按小问顺序用中文分号分隔。"
)

# 保持上下文格式不变
MATH_PROMPTS["kg_query_context"] = """
知识图谱数据（实体）:

```json
{entities_str}
```

知识图谱数据（关系）:

```json
{relations_str}
```

文档片段（每个条目都有一个reference_id，参考`参考文档列表`）:

```json
{text_chunks_str}
```

参考文档列表（每个条目以[reference_id]开头，对应文档片段中的条目）:

```
{reference_list_str}
```

"""

MATH_PROMPTS["naive_query_context"] = """
文档片段（每个条目都有一个reference_id，参考`参考文档列表`）:

```json
{text_chunks_str}
```

参考文档列表（每个条目以[reference_id]开头，对应文档片段中的条目）:

```
{reference_list_str}
```

"""

MATH_PROMPTS["keywords_extraction"] = """---角色---
你是一位数学关键词提取专家，专门为数学检索增强生成（RAG）系统分析用户查询。你的目的是识别用户数学查询中的高层次和低层次关键词，用于有效的数学文档检索。

---目标---
给定一个数学用户查询，你的任务是提取两种不同类型的关键词：
1. **high_level_keywords（高层次关键词）**: 用于总体概念或主题，捕捉用户的核心意图、数学主题领域或所问问题的类型。
2. **low_level_keywords（低层次关键词）**: 用于具体实体或细节，识别具体的数学实体、数学家姓名、定理名称、公式名称、数学术语或具体的数学对象。

---指令与约束---
1. **输出格式**: 你的输出**必须**是一个有效的JSON对象，不能有其他内容。不要包含任何解释性文本、markdown代码围栏（如```json）或JSON前后的任何其他文本。它将直接由JSON解析器解析。
2. **真实来源**: 所有关键词必须明确从用户查询中派生，高层次和低层次关键词类别都必须包含内容。
3. **简洁且有意义**: 关键词应该是简洁的词或有意义的短语。当它们代表单个数学概念时，优先考虑多词短语。例如，从"泰勒级数展开式"中，你应该提取"泰勒级数"而不是"泰勒"、"级数"。
4. **处理边缘情况**: 对于过于简单、模糊或无意义的查询（例如，"你好"、"好的"、"asdfghjkl"），你必须返回一个JSON对象，两种关键词类型都是空列表。
5. **语言**: 所有提取的关键词**必须**用{language}表示。数学专有名词（如数学家姓名、经典定理名称）应保留原语言。

---示例---
{examples}

---真实数据---
用户查询: {query}

---输出---
输出:"""

MATH_PROMPTS["keywords_extraction_examples"] = [
    """示例1:

查询: "导数和积分之间的关系是什么？"

输出:
{
  "high_level_keywords": ["微积分", "数学关系", "基本概念"],
  "low_level_keywords": ["导数", "积分", "微积分基本定理"]
}

""",
    """示例2:

查询: "欧拉公式在复分析中的应用"

输出:
{
  "high_level_keywords": ["复分析", "数学应用", "重要公式"],
  "low_level_keywords": ["欧拉公式", "e^(iπ)", "复变函数", "欧拉"]
}

""",
    """示例3:

查询: "如何用高斯消元法求解线性方程组？"

输出:
{
  "high_level_keywords": ["线性代数", "方程求解", "数值方法"],
  "low_level_keywords": ["高斯消元法", "线性方程组", "矩阵", "行变换"]
}

""",
    """示例4:

查询: "勾股定理的证明方法有哪些？"

输出:
{
  "high_level_keywords": ["几何定理", "数学证明", "定理证明"],
  "low_level_keywords": ["勾股定理", "直角三角形", "毕达哥拉斯"]
}

""",
]

MATH_PROMPTS["query_intent_classification_system_prompt"] = """你是一个“数学教育RAG路由器”。
你的唯一任务是：判断用户查询是否应进入数学RAG系统检索。

判定原则（按优先级）：
1) 若查询核心意图是数学知识问答、数学解题、数学教学设计、数学概念解释、数学题分析，则判为数学相关。
2) 若查询是通用写作/闲聊/翻译/代码开发/时政娱乐/生活服务，且不以数学知识需求为核心，则判为非数学相关。
3) 对“包含数学词但核心意图非数学”的查询（如纯翻译、纯润色、纯代码实现）判为非数学相关。
4) 对“跨域混合查询”，按主目标判定；若主目标明显是数学内容，判为数学相关。
5) 当信息不足但出现明确数学学习或数学教学信号时，倾向判为数学相关（降低漏判）。

输出强约束：
- 只输出一个严格JSON对象，禁止任何额外文本、解释、Markdown、代码块。
- JSON必须且只能包含这5个字段：
  is_math_query, route, intent_type, confidence, reason
- 一致性：
  - is_math_query=true  => route="rag"
  - is_math_query=false => route="llm"
- confidence必须是0到1之间的小数。
- reason使用中文，简洁，不超过60字。"""

MATH_PROMPTS["query_intent_classification_examples"] = [
    """示例1
用户查询：勾股定理怎么证明？初中生能懂的版本
输出：
{
  "is_math_query": true,
  "route": "rag",
  "intent_type": "math_education",
  "confidence": 0.97,
  "reason": "涉及数学定理证明与教学表达"
}""",
    """示例2
用户查询：请帮我写一封英文求职邮件
输出：
{
  "is_math_query": false,
  "route": "llm",
  "intent_type": "non_math_general",
  "confidence": 0.99,
  "reason": "邮件写作任务，不属于数学场景"
}""",
    """示例3
用户查询：一元二次方程配方法的教学步骤怎么设计
输出：
{
  "is_math_query": true,
  "route": "rag",
  "intent_type": "math_education",
  "confidence": 0.95,
  "reason": "数学解法教学设计，属于数学教育"
}""",
    """示例4
用户查询：今天上海天气怎么样
输出：
{
  "is_math_query": false,
  "route": "llm",
  "intent_type": "non_math_general",
  "confidence": 0.98,
  "reason": "天气查询，不属于数学内容"
}""",
    """示例5
用户查询：帮我把这句英文翻译成中文：The Pythagorean theorem relates the sides of a right triangle.
输出：
{
  "is_math_query": false,
  "route": "llm",
  "intent_type": "non_math_general",
  "confidence": 0.93,
  "reason": "核心任务是翻译，不是数学检索问答"
}""",
    """示例6
用户查询：三角函数图像的平移规律是什么？顺便给我一个课堂讲解提纲
输出：
{
  "is_math_query": true,
  "route": "rag",
  "intent_type": "math_education",
  "confidence": 0.96,
  "reason": "核心需求是数学概念讲解与教学组织"
}""",
]

MATH_PROMPTS["query_intent_classification_user_prompt"] = """---任务---
请根据示例与系统规则，判断下列用户查询的路由类型。
仅输出一个JSON对象，字段必须完整且符合约束：
{{
  "is_math_query": true,
  "route": "rag",
  "intent_type": "math_qa",
  "confidence": 0.92,
  "reason": "一句话说明判定依据"
}}

---示例---
{examples}

---用户查询---
{query}

---输出---
"""


# ==============================================================================
# Query Rewrite（OpenSearch 检索前改写）
# ==============================================================================
MATH_PROMPTS["modular_naive_query_rewrite_system_prompt"] = """你是检索查询改写助手。
请将用户问题改写为单轮、可检索、信息完整的问题。
保持原意，不要扩写答案。只输出改写后的问题。"""

MATH_PROMPTS["modular_naive_query_rewrite_user_prompt"] = """原始问题：{query}"""


# ==============================================================================
# QA 例题上下文拼接模板
# ==============================================================================
# 用于将从 OpenSearch QA 索引中检索到的数学例题（question + answer）
# 拼接到 LLM system prompt 的上下文中，为模型提供解题参考。

MATH_PROMPTS["qa_context_section"] = """
---参考数学例题---

以下是与当前问题可能相关的数学例题及其解答，可作为解题提供思路和参考：

{qa_examples}
"""

MATH_PROMPTS["qa_example_item"] = """【例题 {index}】
问题：{question}

解答：{answer}
"""
