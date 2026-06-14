"""
数学领域 LightRAG 示例：追踪实体抽取的完整提示词和模型输出

功能：
1. 使用 math_prompt.py 的数学专用提示词替换 LightRAG 默认提示词
2. 包装 LLM 函数，拦截并输出发送给大模型的完整提示词
3. 输出大模型的实体/关系抽取结果
4. 插入完成后，从工作目录读取知识图谱存储文件，展示最终结果

使用方法：
    cd /home/beau/lightrag/math_rag
    python example_trace_extraction.py
"""

import os
import sys
import json
import asyncio
import numpy as np
from pathlib import Path
from datetime import datetime

# ==============================================================================
# 路径设置
# ==============================================================================
# 确保能找到 math_prompt 和 lightrag
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "LightRAG-main"))

from lightrag import LightRAG, QueryParam
from lightrag import prompt
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import setup_logger, wrap_embedding_func_with_attrs

from math_prompt import MATH_PROMPTS, MATH_ENTITIES

# ==============================================================================
# 配置
# ==============================================================================

# 使用独立的工作目录，避免与其他实验冲突
WORKING_DIR = "/home/beau/lightrag/trace_math_prompt"

# ==============================================================================
# vLLM LLM 推理配置（本地 OpenAI 兼容接口）
# ==============================================================================
# vLLM 启动命令：
#   vllm serve /home/beau/models/qwen3-14b-fp8/ \
#     --api-key token-abcd \
#     --max-model-len 24576 \
#     --gpu-memory-utilization 0.85 \
#     --enable-prefix-caching
VLLM_API_BASE = os.getenv("VLLM_API_BASE", "http://localhost:8000/v1")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "token-abcd")
VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME", "qwen3-14b-fp8")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "10000"))

# ==============================================================================
# Ollama Embedding 配置
# ==============================================================================
# Ollama 安装：curl -fsSL https://ollama.com/install.sh | sh
# 模型下载：ollama pull qwen3-embedding:0.6b
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:0.6b")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
USE_CUSTOM_DIMENSIONS = os.getenv("USE_CUSTOM_DIMENSIONS", "true").lower() == "true"
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "10"))
MAX_EMBED_TOKENS = int(os.getenv("MAX_EMBED_TOKENS", "8192"))

# 设置日志
setup_logger("lightrag", level="INFO")

# ==============================================================================
# 测试用数学文本
# ==============================================================================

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
勾股定理是欧几里得几何的重要定理，广泛应用于测量和计算。
"""

# ==============================================================================
# 核心：包装 LLM 函数以追踪提示词
# ==============================================================================

# 计数器，追踪第几次 LLM 调用
_llm_call_counter = 0
# 保存所有调用记录
_llm_call_logs = []

SEP = "=" * 80
THIN_SEP = "-" * 60


async def traced_llm_complete(
    prompt_text,
    system_prompt=None,
    history_messages=None,
    keyword_extraction=False,
    **kwargs,
) -> str:
    """
    包装 vLLM 调用函数：
    1. 在调用前输出完整的 system_prompt 和 user_prompt
    2. 通过 OpenAI 兼容接口调用本地 vLLM
    3. 输出模型返回的完整结果
    """
    global _llm_call_counter
    _llm_call_counter += 1
    call_id = _llm_call_counter

    if history_messages is None:
        history_messages = []

    # ── 调用前：打印完整提示词 ──
    print(f"\n{SEP}")
    print(f"  LLM 调用 #{call_id} — 输入到大模型的完整提示词")
    print(f"{SEP}")

    print(f"\n{'[System Prompt - 系统提示词]':=^60}")
    if system_prompt:
        # 只打印前 3000 字符，避免太长
        display = system_prompt if len(system_prompt) <= 3000 else system_prompt[:3000] + f"\n... (共 {len(system_prompt)} 字符，已截断)"
        print(display)
    else:
        print("（无 System Prompt）")

    if history_messages:
        print(f"\n{'[History Messages - 历史消息]':=^60}")
        for i, msg in enumerate(history_messages):
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            display = content if len(content) <= 1000 else content[:1000] + f"\n... (共 {len(content)} 字符，已截断)"
            print(f"\n  [{i+1}] role={role}:")
            print(f"  {display}")

    print(f"\n{'[User Prompt - 用户提示词]':=^60}")
    display = prompt_text if len(prompt_text) <= 3000 else prompt_text[:3000] + f"\n... (共 {len(prompt_text)} 字符，已截断)"
    print(display)

    print(f"\n{THIN_SEP}")
    print(f"  ⏳ 正在调用本地 vLLM ({VLLM_MODEL_NAME})...")
    print(f"     API: {VLLM_API_BASE}")
    print(f"     max_tokens: {MAX_TOKENS}")
    print(f"{THIN_SEP}")

    # ── 调用本地 vLLM（OpenAI 兼容接口）──
    result = await openai_complete_if_cache(
        VLLM_MODEL_NAME,
        prompt_text,
        system_prompt=system_prompt,
        history_messages=history_messages,
        keyword_extraction=keyword_extraction,
        api_key=VLLM_API_KEY,
        base_url=VLLM_API_BASE,
        max_tokens=MAX_TOKENS,
        **kwargs,
    )

    # ── 调用后：打印模型返回结果 ──
    print(f"\n{'[LLM Response - 大模型返回结果]':=^60}")
    print(result)
    print(f"\n  ✅ LLM 调用 #{call_id} 完成 (返回 {len(result)} 字符)")
    print(f"{SEP}\n")

    # 保存调用记录
    _llm_call_logs.append({
        "call_id": call_id,
        "system_prompt_len": len(system_prompt) if system_prompt else 0,
        "user_prompt_len": len(prompt_text),
        "history_messages_count": len(history_messages),
        "response_len": len(result),
        "response_preview": result[:500],
    })

    return result


# ==============================================================================
# Ollama Embedding 函数（批量处理 + 自定义维度）
# ==============================================================================

@wrap_embedding_func_with_attrs(
    embedding_dim=EMBEDDING_DIM,
    max_token_size=MAX_EMBED_TOKENS,
    model_name=OLLAMA_EMBEDDING_MODEL,
)
async def embedding_func(texts: list[str]) -> np.ndarray:
    """
    Ollama Embedding 函数（批量处理 + 自定义维度支持）

    使用本地 Ollama 服务进行文本嵌入，支持 qwen3-embedding 等模型。
    """
    import aiohttp

    all_embeddings = []
    total_texts = len(texts)
    batch_size = EMBEDDING_BATCH_SIZE

    # 显示配置信息（仅首次调用时）
    if not hasattr(embedding_func, "_config_shown"):
        print(f"\n  📊 Ollama Embedding 配置:")
        print(f"     模型: {OLLAMA_EMBEDDING_MODEL}")
        print(f"     维度: {EMBEDDING_DIM}")
        print(f"     自定义维度: {'启用' if USE_CUSTOM_DIMENSIONS else '禁用'}")
        print(f"     批量大小: {batch_size}")
        print(f"     主机: {OLLAMA_HOST}")
        embedding_func._config_shown = True

    try:
        for batch_idx, i in enumerate(range(0, total_texts, batch_size)):
            batch_texts = texts[i : i + batch_size]
            batch_num = batch_idx + 1
            total_batches = (total_texts + batch_size - 1) // batch_size

            if total_batches > 1:
                print(
                    f"  Embedding 批次 {batch_num}/{total_batches}: {len(batch_texts)} 个文本"
                )

            # 构建请求 payload
            payload = {
                "model": OLLAMA_EMBEDDING_MODEL,
                "input": batch_texts,
            }
            if USE_CUSTOM_DIMENSIONS:
                payload["dimensions"] = EMBEDDING_DIM

            url = f"{OLLAMA_HOST}/api/embed"
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url, json=payload, timeout=aiohttp.ClientTimeout(total=60)
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        batch_embeddings = data["embeddings"]
                        all_embeddings.extend(batch_embeddings)
                    else:
                        error_text = await response.text()
                        raise ValueError(
                            f"Ollama API 请求失败 (状态码 {response.status}): {error_text[:200]}"
                        )

        result = np.array(all_embeddings)

        # 验证返回的向量数量和维度
        if len(result.shape) == 2:
            if result.shape[0] != len(texts):
                raise ValueError(
                    f"向量数量不匹配: 期望 {len(texts)}，实际 {result.shape[0]}"
                )
            if USE_CUSTOM_DIMENSIONS and result.shape[1] != EMBEDDING_DIM:
                raise ValueError(
                    f"维度不匹配: 期望 {EMBEDDING_DIM}，实际 {result.shape[1]}"
                )

        return result

    except Exception as e:
        print(f"  ❌ Ollama Embedding 调用失败: {e}")
        raise


# ==============================================================================
# 初始化 RAG
# ==============================================================================

async def initialize_rag():
    """初始化 LightRAG 实例，使用数学提示词"""

    # ① 用数学提示词替换 LightRAG 默认提示词
    print(f"\n{SEP}")
    print("  步骤 1：用 math_prompt.py 替换 LightRAG 默认提示词")
    print(f"{SEP}")
    prompt.PROMPTS.update(MATH_PROMPTS)
    print(f"  ✅ 已替换 {len(MATH_PROMPTS)} 个提示词模板:")
    for key in MATH_PROMPTS:
        print(f"     - {key}")

    # ② 创建 LightRAG 实例
    rag = LightRAG(
        working_dir=WORKING_DIR,
        # 使用包装后的 vLLM 函数（核心！追踪提示词和模型输出）
        llm_model_func=traced_llm_complete,
        llm_model_name=VLLM_MODEL_NAME,
        # 使用本地 Ollama 嵌入模型
        embedding_func=embedding_func,
        # 数学实体类型
        addon_params={
            "language": "Chinese",
            "entity_types": MATH_ENTITIES,
        },
        # 关闭 gleaning（补充抽取），减少 LLM 调用次数，便于观察
        entity_extract_max_gleaning=0,
        # 较小的 chunk_token_size，确保测试文本只产生一个 chunk
        chunk_token_size=1200,
        chunk_overlap_token_size=100,
    )

    # ③ 初始化存储后端
    await rag.initialize_storages()
    print(f"\n  ✅ LightRAG 初始化完成，工作目录: {WORKING_DIR}")

    return rag


# ==============================================================================
# 读取并展示知识图谱存储结果
# ==============================================================================

def show_extraction_results():
    """从工作目录读取知识图谱存储文件，展示抽取结果"""

    print(f"\n{SEP}")
    print("  从存储文件读取知识图谱抽取结果")
    print(f"{SEP}")

    # 1. 展示抽取到的实体
    entities_file = Path(WORKING_DIR) / "kv_store_full_entities.json"
    if entities_file.exists():
        with open(entities_file, "r", encoding="utf-8") as f:
            entities = json.load(f)
        print(f"\n{'[抽取到的实体]':=^60}")
        print(f"  共 {len(entities)} 个实体:\n")
        for name, data in entities.items():
            entity_type = data.get("entity_type", "未知")
            description = data.get("description", "无描述")
            # 截断长描述
            if len(description) > 200:
                description = description[:200] + "..."
            print(f"  📌 {name}")
            print(f"     类型: {entity_type}")
            print(f"     描述: {description}")
            print()
    else:
        print("  ⚠️ 未找到实体存储文件")

    # 2. 展示抽取到的关系
    relations_file = Path(WORKING_DIR) / "kv_store_full_relations.json"
    if relations_file.exists():
        with open(relations_file, "r", encoding="utf-8") as f:
            relations = json.load(f)
        print(f"\n{'[抽取到的关系]':=^60}")
        print(f"  共 {len(relations)} 个关系:\n")
        for key, data in relations.items():
            src = data.get("src_id", "?")
            tgt = data.get("tgt_id", "?")
            keywords = data.get("keywords", "")
            description = data.get("description", "无描述")
            if len(description) > 200:
                description = description[:200] + "..."
            print(f"  🔗 {src} → {tgt}")
            print(f"     关键词: {keywords}")
            print(f"     描述: {description}")
            print()
    else:
        print("  ⚠️ 未找到关系存储文件")

    # 3. 展示 GraphML 知识图谱文件
    graphml_file = Path(WORKING_DIR) / "graph_chunk_entity_relation.graphml"
    if graphml_file.exists():
        size = graphml_file.stat().st_size
        print(f"\n{'[知识图谱文件]':=^60}")
        print(f"  📊 GraphML 文件: {graphml_file}")
        print(f"     大小: {size:,} 字节")
    else:
        print("  ⚠️ 未找到 GraphML 文件")

    # 4. 展示 LLM 响应缓存（包含原始 LLM 返回）
    cache_file = Path(WORKING_DIR) / "kv_store_llm_response_cache.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            cache = json.load(f)
        print(f"\n{'[LLM 响应缓存]':=^60}")
        print(f"  共 {len(cache)} 条缓存记录")
        for i, (key, data) in enumerate(cache.items()):
            if i >= 5:  # 最多展示5条
                print(f"  ... 还有 {len(cache) - 5} 条记录")
                break
            mode = data.get("mode", "?")
            content = data.get("return", "")
            if isinstance(content, str) and len(content) > 300:
                content = content[:300] + "..."
            print(f"\n  缓存 [{i+1}] mode={mode}")
            print(f"  内容: {content}")
    else:
        print("  ⚠️ 未找到 LLM 缓存文件")


# ==============================================================================
# 主函数
# ==============================================================================

async def main():
    rag = None
    try:
        print(f"\n{'':=^80}")
        print(f"{'  数学 LightRAG 提示词追踪示例  ':=^80}")
        print(f"{'':=^80}")
        print(f"\n  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  LLM 模型: {VLLM_MODEL_NAME} (vLLM @ {VLLM_API_BASE})")
        print(f"  Embedding 模型: {OLLAMA_EMBEDDING_MODEL} (Ollama @ {OLLAMA_HOST})")
        print(f"  实体类型: {len(MATH_ENTITIES)} 种")
        print(f"  实体类型列表: {', '.join(MATH_ENTITIES)}")

        # ① 初始化
        rag = await initialize_rag()

        # ② 插入数学文本（这一步会触发实体抽取，traced_llm_complete 会拦截并输出完整提示词）
        print(f"\n{SEP}")
        print("  步骤 2：插入数学文本（触发实体/关系抽取）")
        print(f"{SEP}")
        print(f"\n  待插入文本 ({len(MATH_SAMPLE_TEXT)} 字符):")
        print(f"  {MATH_SAMPLE_TEXT[:200]}...")
        print(f"\n  ⏳ 开始插入（LLM 调用会自动打印提示词和结果）...\n")

        await rag.ainsert(MATH_SAMPLE_TEXT)

        print(f"\n  ✅ 文本插入完成！")

        # ③ 从存储文件展示抽取结果
        show_extraction_results()

        # ④ 执行查询：演示 QueryParam 精细化控制
        #
        # QueryParam 参数分为四类：
        #
        # ┌─ 一、检索模式 ──────────────────────────────────────────┐
        # │ mode          选用哪条检索管线                           │
        # │   "local"     低层关键词 → 实体 → 局部子图 + chunks      │
        # │   "global"    高层关键词 → 关系 → 全局主题 + chunks      │
        # │   "hybrid"    local + global 合并（推荐）                │
        # │   "naive"     跳过知识图谱，纯向量搜索 chunks            │
        # │   "mix"       知识图谱 + 向量检索 + 合并去重             │
        # │   "bypass"    不检索、不调 LLM，直接返回空               │
        # └──────────────────────────────────────────────────────────┘
        #
        # ┌─ 二、上下文预算（token 控制）─────────────────────────────┐
        # │ top_k              向量检索返回的实体/关系数量（默认60）  │
        # │ chunk_top_k        最终保留的 chunk 数量（默认20）       │
        # │ max_entity_tokens  System Prompt 中实体部分的 token 上限 │
        # │ max_relation_tokens System Prompt 中关系部分的 token 上限│
        # │ max_total_tokens   整个上下文的 token 总预算             │
        # │                    ⚠️ 需确保: 上下文 + max_tokens < 模型窗口│
        # └──────────────────────────────────────────────────────────┘
        #
        # ┌─ 三、回答格式控制 ───────────────────────────────────────┐
        # │ response_type  回答格式，填入模板 {response_type}        │
        # │                "Multiple Paragraphs" / "Bullet Points"  │
        # │                / "Single Paragraph" / 任意自定义字符串   │
        # │ user_prompt    附加指令，填入模板 {user_prompt}          │
        # │                控制"怎么回答"：语言风格、步骤要求等       │
        # │ stream         是否流式输出                              │
        # └──────────────────────────────────────────────────────────┘
        #
        # ┌─ 四、调试 / 高级 ───────────────────────────────────────┐
        # │ only_need_context  True → 只返回检索到的上下文，不调 LLM │
        # │ only_need_prompt   True → 只返回拼好的完整 prompt        │
        # │ conversation_history  多轮对话历史                       │
        # │ model_func         单次查询临时替换 LLM 函数             │
        # │ enable_rerank      是否启用 rerank（需配置 rerank 模型） │
        # └──────────────────────────────────────────────────────────┘

        # ---------- 查询 A：only_need_context=True，只看检索到了什么 ----------
        print(f"\n{SEP}")
        print("  步骤 3A：only_need_context=True（只看检索上下文，不调 LLM）")
        print(f"{SEP}")

        query = "等差数列的通项公式和求和公式是什么？"
        print(f"\n  查询: {query}")

        context_result = await rag.aquery(
            query,
            param=QueryParam(
                mode="hybrid",
                only_need_context=True,   # 不调 LLM，只返回检索到的上下文
                top_k=50,
                chunk_top_k=12,
            ),
        )

        print(f"\n{'[检索到的上下文（知识图谱 + chunks）]':=^60}")
        # context_result 是检索到的原始上下文文本
        display = str(context_result) if len(str(context_result)) <= 2000 else str(context_result)[:2000] + "\n... (已截断)"
        print(display)

        # ---------- 查询 B：only_need_prompt=True，只看拼好的完整 prompt ----------
        print(f"\n{SEP}")
        print("  步骤 3B：only_need_prompt=True（只看拼好的完整 prompt，不调 LLM）")
        print(f"{SEP}")

        prompt_result = await rag.aquery(
            query,
            param=QueryParam(
                mode="hybrid",
                only_need_prompt=True,    # 不调 LLM，只返回拼好的 prompt
                response_type="Bullet Points",
                user_prompt="请用通俗易懂的语言解释，并给出具体公式。",
            ),
        )

        print(f"\n{'[拼好的完整 Prompt]':=^60}")
        display = str(prompt_result) if len(str(prompt_result)) <= 3000 else str(prompt_result)[:3000] + "\n... (已截断)"
        print(display)

        # ---------- 查询 C：实际调用 LLM，精细化控制参数 ----------
        print(f"\n{SEP}")
        print("  步骤 3C：完整查询（精细化 QueryParam + 调用 LLM）")
        print(f"{SEP}")

        print(f"\n  查询: {query}")
        print(f"\n  ⏳ 开始查询...\n")

        result = await rag.aquery(
            query,
            param=QueryParam(
                mode="hybrid",                # 混合检索（local + global）
                top_k=50,                     # 检索 50 个实体/关系
                chunk_top_k=12,               # 最终保留 12 个 chunk
                max_entity_tokens=3000,       # 实体上下文预算 3000 tokens
                max_relation_tokens=3500,     # 关系上下文预算 3500 tokens
                max_total_tokens=14000,       # 总上下文预算 14000 tokens
                response_type="Bullet Points",  # 回答格式：要点列表
                user_prompt="请用通俗易懂的语言解释，分步骤给出公式及其含义。数学公式请使用 LaTeX 格式。",
                enable_rerank=False,          # 未配置 rerank 模型，关闭避免警告
            ),
        )

        print(f"\n{'[查询结果]':=^60}")
        print(result)

        # ⑤ 总结
        print(f"\n{SEP}")
        print("  总结")
        print(f"{SEP}")
        print(f"\n  共进行 {_llm_call_counter} 次 LLM 调用:")
        for log in _llm_call_logs:
            print(f"    调用 #{log['call_id']}: "
                  f"system={log['system_prompt_len']}字符, "
                  f"user={log['user_prompt_len']}字符, "
                  f"history={log['history_messages_count']}条, "
                  f"response={log['response_len']}字符")

    except Exception as e:
        print(f"\n  ❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if rag:
            await rag.finalize_storages()
            print(f"\n  ✅ 存储已关闭")


if __name__ == "__main__":
    asyncio.run(main())
