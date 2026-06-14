"""
数学领域 LightRAG 查询测试脚本

功能：
- 基于已构建的数学知识图谱进行查询测试
- 支持 5 种查询模式（local, global, hybrid, naive, mix）
- 支持交互式查询和批量查询
- 支持仅返回上下文（调试模式）
- 支持自定义 QueryParam 参数

前置条件：
    需要先运行 run_math_lightrag.py 完成知识图谱构建

使用方法：
    # 交互式查询（默认 hybrid 模式）
    python query_math_lightrag.py

    # 指定查询模式
    python query_math_lightrag.py --mode global

    # 单次查询
    python query_math_lightrag.py --query "什么是勾股定理？"

    # 批量查询（从文件读取）
    python query_math_lightrag.py --batch queries.txt

    # 仅返回检索上下文（调试用）
    python query_math_lightrag.py --query "二次函数" --context-only
"""

import os
import sys
import asyncio
import argparse
import time
import json
import re
from pathlib import Path
import yaml

_lightrag_local = str(Path(__file__).resolve().parents[1] / "LightRAG-main")
if _lightrag_local not in sys.path:
    sys.path.insert(0, _lightrag_local)

from lightrag import LightRAG, QueryParam
from math_prompt import MATH_PROMPTS

# 复用构建脚本中的初始化函数和配置
from run_math_lightrag import (
    initialize_rag,
    initialize_modular_naive,
    release_local_embedding_resources,
    llm_model_func,
    llm_model_func_with_profile,
    # 查询相关配置
    TOP_K,
    CHUNK_TOP_K,
    MAX_ENTITY_TOKENS,
    MAX_RELATION_TOKENS,
    MAX_TOTAL_TOKENS,
    # Modular Naive RAG 配置
    MODULAR_NAIVE_ENABLED,
    MODULAR_QUERY_HOOK_ENABLED,
    EMBEDDING_MODE,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIM,
    EMBEDDING_WORKSPACE,
    WORKING_DIR,
    OPENSEARCH_INDEX_NAME,
    # 意图识别专用 LLM
    INTENT_LLM_MODEL_NAME,
    INTENT_LLM_API_KEY,
    INTENT_LLM_API_BASE,
    INTENT_MAX_TOKENS,
    INTENT_TEMPERATURE,
    # RAG 最终回答专用 LLM
    RAG_ANSWER_LLM_MODEL_NAME,
    RAG_ANSWER_LLM_API_KEY,
    RAG_ANSWER_LLM_API_BASE,
    RAG_ANSWER_MAX_TOKENS,
    RAG_ANSWER_TEMPERATURE,
)


# ==============================================================================
# 查询模式说明
# ==============================================================================

QUERY_MODE_HELP = {
    "local": "本地模式 - 聚焦于实体及其直接关系的上下文信息",
    "global": "全局模式 - 利用关系和高层次知识进行回答",
    "hybrid": "混合模式 - 结合 local + global 的检索结果（推荐）",
    "naive": "朴素模式 - 仅基于文本块向量检索，不使用知识图谱",
    "mix": "综合模式 - 整合知识图谱 + 向量检索的全部能力",
}

TRACE_SEP = "=" * 80
TRACE_THIN_SEP = "-" * 60
_trace_llm_call_counter = 0
_trace_llm_call_logs = []


async def _intent_model_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list | None = None,
    keyword_extraction: bool = False,
    **kwargs,
) -> str:
    """意图识别阶段专用 LLM 配置。"""
    return await llm_model_func_with_profile(
        prompt,
        model_name=INTENT_LLM_MODEL_NAME,
        api_key=INTENT_LLM_API_KEY,
        base_url=INTENT_LLM_API_BASE,
        max_tokens=INTENT_MAX_TOKENS,
        default_temperature=INTENT_TEMPERATURE,
        system_prompt=system_prompt,
        history_messages=history_messages,
        keyword_extraction=keyword_extraction,
        **kwargs,
    )


async def _rag_query_model_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list | None = None,
    keyword_extraction: bool = False,
    **kwargs,
) -> str:
    """
    查询链路专用模型函数：
    - keyword_extraction=True：继续使用 rag 内默认模型（避免影响检索关键词提取）
    - keyword_extraction=False：使用 RAG 最终回答专用模型参数
    """
    if keyword_extraction:
        return await llm_model_func(
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            keyword_extraction=keyword_extraction,
            **kwargs,
        )
    return await llm_model_func_with_profile(
        prompt,
        model_name=RAG_ANSWER_LLM_MODEL_NAME,
        api_key=RAG_ANSWER_LLM_API_KEY,
        base_url=RAG_ANSWER_LLM_API_BASE,
        max_tokens=RAG_ANSWER_MAX_TOKENS,
        default_temperature=RAG_ANSWER_TEMPERATURE,
        system_prompt=system_prompt,
        history_messages=history_messages,
        keyword_extraction=keyword_extraction,
        **kwargs,
    )


def _preview_text(text: str, limit: int | None = None) -> str:
    """返回完整文本（保留函数名用于兼容现有调用）。"""
    _ = limit
    return str(text)


def _extract_json_block(text: str) -> str | None:
    """从文本中提取最外层 JSON 对象字符串。"""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return text[start : end + 1]


def _remove_think_tags(text: str) -> str:
    """移除 <think>...</think>，保留最终答案主体。"""
    if not text:
        return text
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_think_content(text: str) -> str:
    """提取 think 内容（若存在）。"""
    if not text:
        return ""
    match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    return match.group(1).strip() if match else ""


def _clone_query_param(base: QueryParam, **updates) -> QueryParam:
    """复制 QueryParam 并按需覆盖字段。"""
    data = vars(base).copy()
    data.update(updates)
    return QueryParam(**data)


def _default_intent_decision(reason: str = "默认按数学查询处理") -> dict:
    """返回兜底意图识别结果。"""
    return {
        "is_math_query": True,
        "route": "rag",
        "intent_type": "math_qa",
        "confidence": 0.5,
        "reason": reason,
    }


def _resolve_rag_eval_default() -> str:
    """
    统一 rag_eval 默认值优先级：
    环境变量 RAG_EVAL > math_rag.yaml(query.rag_eval) > off
    """
    env_val = os.getenv("RAG_EVAL")
    if env_val is not None:
        return "on" if str(env_val).strip().lower() in {"1", "true", "on", "yes"} else "off"

    cfg_path = Path(__file__).resolve().parent / "math_rag.yaml"
    if not cfg_path.exists():
        return "off"
    try:
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        query_cfg = cfg.get("query", {}) if isinstance(cfg, dict) else {}
        return "on" if bool(query_cfg.get("rag_eval", False)) else "off"
    except Exception:
        return "off"


def _resolve_rag_eval_response_type(mode: str, eval_qtype: str | None = None) -> str:
    """根据题型和模式选择测评专用 response_type。"""
    qtype = (eval_qtype or "").strip()
    if qtype == "单选题":
        key = "rag_eval_response_type_single_choice"
    elif qtype == "填空题":
        key = "rag_eval_response_type_fill_blank"
    elif qtype == "解答题":
        key = "rag_eval_response_type_essay"
    else:
        key = "rag_eval_response_type_default"
    template = MATH_PROMPTS.get(key) or MATH_PROMPTS.get("rag_eval_response_type_default") or "Multiple Paragraphs"
    try:
        return str(template).format(mode=mode)
    except Exception:
        return str(template)


def _resolve_rag_eval_system_prompt(mode: str) -> str | None:
    """根据模式选择测评专用 system prompt。"""
    mode_norm = (mode or "").strip().lower()
    if mode_norm == "naive":
        return (
            MATH_PROMPTS.get("naive_rag_eval_response_system_prompt")
            or MATH_PROMPTS.get("rag_eval_response_system_prompt")
            or MATH_PROMPTS.get("naive_rag_response_system_prompt")
            or MATH_PROMPTS.get("naive_rag_response")
        )
    return (
        MATH_PROMPTS.get("rag_eval_response_system_prompt")
        or MATH_PROMPTS.get("rag_response_system_prompt")
        or MATH_PROMPTS.get("rag_response")
    )


def _count_lightrag_text_chunks(rag: LightRAG) -> int:
    """统计当前 workspace 下 LightRAG text_chunks 条目数。"""
    text_chunks_store = getattr(rag, "text_chunks", None)
    if text_chunks_store is None:
        return 0
    raw = getattr(text_chunks_store, "_data", None)
    if raw and hasattr(raw, "__len__"):
        try:
            return int(len(raw))
        except Exception:
            pass
    json_path = getattr(text_chunks_store, "_file_name", None)
    if json_path and os.path.isfile(json_path):
        try:
            from lightrag.utils import load_json

            data = load_json(json_path) or {}
            return int(len(data))
        except Exception:
            return 0
    return 0


def _probe_embedding_hit_for_query(rag: LightRAG, modular_naive) -> dict:
    """
    查询阶段只读命中检查（不触发重建）：
    - LightRAG workspace 的 text_chunks 是否存在
    - Modular OpenSearch 索引是否有文档（若启用）
    """
    lightrag_chunk_count = _count_lightrag_text_chunks(rag)
    lightrag_hit = lightrag_chunk_count > 0

    modular_doc_count = -1
    modular_hit = True
    if modular_naive is not None:
        try:
            status = modular_naive.get_status()
            modular_doc_count = int(status.get("doc_count", 0))
            modular_hit = modular_doc_count > 0
        except Exception:
            modular_hit = False

    return {
        "embedding_hit": lightrag_hit and modular_hit,
        "lightrag_chunk_count": lightrag_chunk_count,
        "modular_doc_count": modular_doc_count,
    }


def _normalize_intent_decision(raw_text: str) -> dict:
    """将模型输出规范化为稳定的结构化意图判断。"""
    cleaned = _remove_think_tags(raw_text or "").strip()
    json_block = _extract_json_block(cleaned)
    if not json_block:
        return _default_intent_decision("意图识别解析失败，回退到RAG")

    try:
        parsed = json.loads(json_block)
    except json.JSONDecodeError:
        return _default_intent_decision("意图识别JSON非法，回退到RAG")

    is_math_query = bool(parsed.get("is_math_query", True))
    route = str(parsed.get("route", "")).strip().lower()
    if route not in {"rag", "llm"}:
        route = "rag" if is_math_query else "llm"

    # 一致性修正
    if is_math_query and route != "rag":
        route = "rag"
    if (not is_math_query) and route != "llm":
        route = "llm"

    intent_type = str(parsed.get("intent_type", "")).strip() or (
        "math_qa" if is_math_query else "non_math_general"
    )
    reason = str(parsed.get("reason", "")).strip() or (
        "命中数学相关意图" if is_math_query else "未命中数学相关意图"
    )

    try:
        confidence = float(parsed.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))

    return {
        "is_math_query": is_math_query,
        "route": route,
        "intent_type": intent_type,
        "confidence": confidence,
        "reason": reason,
    }


async def detect_query_intent(rag: LightRAG, query: str) -> dict:
    """
    查询意图识别：
    - 数学相关 => route=rag
    - 非数学相关 => route=llm
    """
    system_prompt = MATH_PROMPTS.get("query_intent_classification_system_prompt", "")
    user_template = MATH_PROMPTS.get("query_intent_classification_user_prompt", "")
    examples = MATH_PROMPTS.get("query_intent_classification_examples", [])
    if not system_prompt or not user_template:
        return _default_intent_decision("缺少意图识别提示词配置，回退到RAG")

    examples_text = "\n\n".join(str(x) for x in examples) if examples else "（无示例）"
    prompt = user_template.format(query=query, examples=examples_text)

    try:
        raw = await _intent_model_func(
            prompt,
            system_prompt=system_prompt,
            history_messages=[],
        )
    except Exception as e:
        return _default_intent_decision(f"意图识别调用异常: {e}")

    decision = _normalize_intent_decision(raw)
    decision["raw_output"] = raw
    return decision


def enable_llm_trace(rag: LightRAG):
    """
    给当前 RAG 实例挂载 LLM 追踪包装器：
    - 打印最终 System/User/History 输入
    - 打印模型原始返回
    - 关键词提取阶段尝试解析 JSON
    """
    if getattr(rag, "_llm_trace_enabled", False):
        return

    original_model_func = rag.llm_model_func
    rag._raw_llm_model_func = original_model_func

    async def traced_model_func(
        prompt,
        system_prompt=None,
        history_messages=None,
        keyword_extraction=False,
        **kwargs,
    ) -> str:
        global _trace_llm_call_counter
        _trace_llm_call_counter += 1
        call_id = _trace_llm_call_counter

        if history_messages is None:
            history_messages = []

        call_type = "关键词提取" if keyword_extraction else "回答生成"

        print(f"\n{TRACE_SEP}")
        print(f"  [Trace] LLM 调用 #{call_id} - {call_type}")
        print(f"{TRACE_SEP}")

        print(f"\n{'[System Prompt]':=^60}")
        print(_preview_text(system_prompt) if system_prompt else "（无 System Prompt）")

        if history_messages:
            print(f"\n{'[History Messages]':=^60}")
            for idx, msg in enumerate(history_messages, 1):
                role = msg.get("role", "unknown")
                content = msg.get("content", "")
                print(f"\n[{idx}] role={role}")
                print(_preview_text(content))

        print(f"\n{'[User Prompt]':=^60}")
        print(_preview_text(prompt))

        print(f"\n{TRACE_THIN_SEP}")
        print("  ⏳ 正在调用 LLM ...")
        print(f"{TRACE_THIN_SEP}")

        response = await original_model_func(
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            keyword_extraction=keyword_extraction,
            **kwargs,
        )

        print(f"\n{'[Raw LLM Response]':=^60}")
        print(_preview_text(response))

        if keyword_extraction and isinstance(response, str):
            cleaned = _remove_think_tags(response)
            json_block = _extract_json_block(cleaned)
            if json_block:
                try:
                    parsed = json.loads(json_block)
                    hl = parsed.get("high_level_keywords", [])
                    ll = parsed.get("low_level_keywords", [])
                    print(f"\n{'[Parsed Keywords]':=^60}")
                    print(f"high_level_keywords ({len(hl)}): {hl}")
                    print(f"low_level_keywords  ({len(ll)}): {ll}")
                except json.JSONDecodeError:
                    print("\n[Parsed Keywords] JSON 解析失败，保留原始输出供排查。")

        _trace_llm_call_logs.append(
            {
                "call_id": call_id,
                "call_type": call_type,
                "system_prompt_len": len(system_prompt) if system_prompt else 0,
                "user_prompt_len": len(prompt) if prompt else 0,
                "history_count": len(history_messages),
                "response_len": len(response) if isinstance(response, str) else -1,
            }
        )
        print(f"\n  ✅ LLM 调用 #{call_id} 完成")
        print(f"{TRACE_SEP}\n")
        return response

    rag.llm_model_func = traced_model_func
    rag._llm_trace_enabled = True


async def print_internal_trace(
    rag: LightRAG,
    query: str,
    param: QueryParam,
    system_prompt: str | None = None,
):
    """
    打印 LightRAG 查询链路中的中间结果：
    1) aquery_data 的结构化检索统计
    2) 结构化数据中的上下文片段预览（避免重复触发 only_need_context）
    3) 结构化数据中的参考文档信息
    4) 最终拼接给 LLM 的完整提示词（only_need_prompt）

    说明：
    旧实现会额外调用 only_need_context / only_need_prompt，导致同一查询在 trace
    模式下重复走多次检索链路。当前实现保留 only_need_prompt（用于完整提示词排查），
    去掉 only_need_context 的重复调用，平衡可观测性与开销。
    """
    raw_model_func = getattr(rag, "_raw_llm_model_func", rag.llm_model_func)

    print(f"\n{TRACE_SEP}")
    print("  [Trace] 查询链路中间结果")
    print(f"{TRACE_SEP}")
    print(f"query={query}")
    print(
        "param="
        f"mode={param.mode}, top_k={param.top_k}, chunk_top_k={param.chunk_top_k}, "
        f"max_entity_tokens={param.max_entity_tokens}, max_relation_tokens={param.max_relation_tokens}, "
        f"max_total_tokens={param.max_total_tokens}, response_type={param.response_type}"
    )

    data_param = _clone_query_param(
        param,
        only_need_context=True,
        only_need_prompt=False,
        stream=False,
        model_func=raw_model_func,
    )
    data_result = await rag.aquery_data(query, param=data_param)
    status = data_result.get("status", "unknown")
    data = data_result.get("data", {}) if isinstance(data_result, dict) else {}
    metadata = data_result.get("metadata", {}) if isinstance(data_result, dict) else {}
    entities = data.get("entities", []) if isinstance(data, dict) else []
    relations = data.get("relationships", []) if isinstance(data, dict) else []
    chunks = data.get("chunks", []) if isinstance(data, dict) else []
    keywords = metadata.get("keywords", {}) if isinstance(metadata, dict) else {}

    print(f"\n{'[aquery_data 结构化结果]':=^60}")
    print(f"status: {status}")
    print(f"entities: {len(entities)}, relationships: {len(relations)}, chunks: {len(chunks)}")
    print(f"keywords.high_level: {keywords.get('high_level', [])}")
    print(f"keywords.low_level : {keywords.get('low_level', [])}")
    preview_chunks = chunks[:2]
    print(f"\n{'[上下文片段预览(来自aquery_data)]':=^60}")
    if preview_chunks:
        for idx, c in enumerate(preview_chunks, 1):
            content = ""
            if isinstance(c, dict):
                content = str(c.get("content", "") or "")
            elif c is not None:
                content = str(c)
            print(f"\n[chunk {idx}]")
            print(_preview_text(content))
    else:
        print("（无可预览文档片段）")

    refs = data.get("references", []) if isinstance(data, dict) else []
    print(f"\n{'[参考文档列表(来自aquery_data)]':=^60}")
    if refs:
        for r in refs[:5]:
            if isinstance(r, dict):
                rid = r.get("reference_id", "?")
                fpath = r.get("file_path", "unknown_source")
                print(f"[{rid}] {fpath}")
            else:
                print(str(r))
    else:
        print("（无参考文档）")

    prompt_param = _clone_query_param(
        param,
        only_need_context=False,
        only_need_prompt=True,
        stream=False,
        model_func=raw_model_func,
    )
    prompt_result = await rag.aquery(
        query,
        param=prompt_param,
        system_prompt=system_prompt,
    )
    print(f"\n{'[only_need_prompt 最终 Prompt 预览]':=^60}")
    print(_preview_text(str(prompt_result)))
    print(f"{TRACE_SEP}\n")


# ==============================================================================
# 单次查询
# ==============================================================================

async def run_query(
    rag: LightRAG,
    query: str,
    mode: str = "hybrid",
    only_need_context: bool = False,
    response_type: str = "Multiple Paragraphs",
    top_k: int | None = None,
    chunk_top_k: int | None = None,
    max_entity_tokens: int | None = None,
    max_relation_tokens: int | None = None,
    max_total_tokens: int | None = None,
    trace: bool = False,
    modular_naive=None,
    enable_intent_routing: bool = True,
    rag_eval: bool = False,
    eval_qtype: str | None = None,
) -> tuple[str, float, dict]:
    """
    执行单次查询

    参数：
        rag: LightRAG 实例
        query: 查询问题
        mode: 查询模式 (local/global/hybrid/naive/mix)
        only_need_context: 仅返回检索上下文（不生成回答）
        response_type: 响应格式
        top_k: 检索数量（None 使用默认值）
        chunk_top_k: Chunk 检索数量（None 使用默认值）
        max_entity_tokens: 实体上下文 token 上限（None 使用默认值）
        max_relation_tokens: 关系上下文 token 上限（None 使用默认值）
        max_total_tokens: 总上下文 token 上限（None 使用默认值）
        modular_naive: ModularNaiveRAG 实例（用于初始化 LightRAG naive 内部 hook）

    返回：
        查询结果字符串
    """
    if enable_intent_routing:
        intent_decision = await detect_query_intent(rag, query)
    else:
        intent_decision = _default_intent_decision("路由开关关闭，默认进入数学RAG")
        intent_decision["routing_enabled"] = False
    route = intent_decision.get("route", "rag")

    # 非数学查询：直接走 LLM 回答，不进入 RAG 检索链路
    if route == "llm":
        start_time = time.time()
        direct_system_prompt = (
            "你是一个通用中文助手。"
            "该问题不属于数学知识图谱问答范围，请直接、清晰回答用户问题。"
        )
        if only_need_context:
            result = "该问题被判定为非数学查询，已跳过RAG检索上下文构建。"
        else:
            result = await _rag_query_model_func(
                query,
                system_prompt=direct_system_prompt,
                history_messages=[],
            )
        elapsed = time.time() - start_time
        return result, elapsed, intent_decision

    # 所有数学 RAG 模式（包含 naive）统一走 LightRAG aquery
    effective_response_type = (
        _resolve_rag_eval_response_type(mode, eval_qtype=eval_qtype)
        if rag_eval else response_type
    )
    effective_system_prompt = _resolve_rag_eval_system_prompt(mode) if rag_eval else None
    param = QueryParam(
        mode=mode,
        only_need_context=only_need_context,
        response_type=effective_response_type,
        top_k=top_k or TOP_K,
        chunk_top_k=chunk_top_k or CHUNK_TOP_K,
        max_entity_tokens=max_entity_tokens or MAX_ENTITY_TOKENS,
        max_relation_tokens=max_relation_tokens or MAX_RELATION_TOKENS,
        max_total_tokens=max_total_tokens or MAX_TOTAL_TOKENS,
        model_func=_rag_query_model_func,
    )

    if trace:
        await print_internal_trace(
            rag,
            query,
            param,
            system_prompt=effective_system_prompt,
        )

    start_time = time.time()
    result = await rag.aquery(
        query,
        param=param,
        system_prompt=effective_system_prompt,
    )
    elapsed = time.time() - start_time

    return result, elapsed, intent_decision


# ==============================================================================
# 格式化输出
# ==============================================================================

def print_query_result(
    query: str,
    result: str,
    elapsed: float,
    mode: str,
    only_need_context: bool = False,
    index: int | None = None,
    intent_decision: dict | None = None,
):
    """格式化打印查询结果"""
    prefix = f"查询 {index}" if index is not None else "查询"
    print(f"\n{'='*70}")
    print(f"【{prefix}】模式: {mode} ({QUERY_MODE_HELP.get(mode, '')})")
    print(f"{'='*70}")
    print(f"\n📝 问题: {query}")
    print(f"⏱️  耗时: {elapsed:.2f} 秒")
    if intent_decision:
        route = intent_decision.get("route", "rag")
        print(
            "🧭 意图识别: "
            f"is_math_query={intent_decision.get('is_math_query')} | "
            f"route={route} | "
            f"intent_type={intent_decision.get('intent_type')} | "
            f"confidence={intent_decision.get('confidence'):.2f}"
        )
        print(f"🧾 判定理由: {intent_decision.get('reason', '')}")

    if only_need_context:
        print(f"\n📋 检索上下文:")
        print(f"{'-'*50}")
        print(result)
    else:
        think_content = _extract_think_content(result)
        cleaned_answer = _remove_think_tags(result)

        if think_content:
            print(f"\n🧠 思维链（模型原始 think）:")
            print(f"{'-'*50}")
            print(_preview_text(think_content))

        print(f"\n💬 回答（清洗 think 标签后）:")
        print(f"{'-'*50}")
        print(cleaned_answer or result)

    print(f"\n{'='*70}\n")


# ==============================================================================
# 交互式查询
# ==============================================================================

async def interactive_query(
    rag: LightRAG,
    default_mode: str = "hybrid",
    trace: bool = False,
    modular_naive=None,
    enable_intent_routing: bool = True,
    rag_eval: bool = False,
):
    """
    交互式查询模式

    参数：
        rag: LightRAG 实例
        default_mode: 默认查询模式
        modular_naive: ModularNaiveRAG 实例（可选）
    """
    current_mode = default_mode

    print(f"\n{'='*70}")
    print(f"数学知识图谱 - 交互式查询")
    print(f"{'='*70}")
    print(f"\n当前模式: {current_mode} ({QUERY_MODE_HELP.get(current_mode, '')})")
    print(f"追踪模式: {'开启' if trace else '关闭'}")
    print(f"路由判断: {'开启' if enable_intent_routing else '关闭（默认进入数学RAG）'}")
    print(f"RAG测评模式: {'开启' if rag_eval else '关闭'}")
    print(f"\n可用命令:")
    print(f"  /mode <模式>     - 切换查询模式 (local/global/hybrid/naive/mix)")
    print(f"  /context <问题>  - 仅返回检索上下文（调试用）")
    print(f"  /trace [on|off]  - 开关内部链路追踪日志")
    print(f"  /modes           - 显示所有可用模式说明")
    print(f"  /help            - 显示帮助信息")
    print(f"  /quit            - 退出")
    print(f"\n直接输入问题即可查询。\n")

    query_count = 0

    while True:
        try:
            user_input = input("🔍 请输入问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 再见！")
            break

        if not user_input:
            continue

        # 处理命令
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()

            if cmd == "/quit" or cmd == "/exit" or cmd == "/q":
                print("\n👋 再见！")
                break

            elif cmd == "/mode":
                if len(parts) > 1:
                    new_mode = parts[1].strip().lower()
                    if new_mode in QUERY_MODE_HELP:
                        current_mode = new_mode
                        print(f"✓ 已切换到: {current_mode} ({QUERY_MODE_HELP[current_mode]})\n")
                    else:
                        print(f"❌ 无效模式: {new_mode}")
                        print(f"   可用模式: {', '.join(QUERY_MODE_HELP.keys())}\n")
                else:
                    print(f"当前模式: {current_mode}")
                    print(f"用法: /mode <模式名>\n")

            elif cmd == "/context":
                if len(parts) > 1:
                    query = parts[1].strip()
                    query_count += 1
                    print(f"\n⏳ 正在检索上下文...")
                    result, elapsed, intent_decision = await run_query(
                        rag, query, mode=current_mode, only_need_context=True,
                        trace=trace, modular_naive=modular_naive,
                        enable_intent_routing=enable_intent_routing,
                        rag_eval=rag_eval,
                    )
                    print_query_result(
                        query, result, elapsed, current_mode,
                        only_need_context=True, index=query_count, intent_decision=intent_decision
                    )
                else:
                    print("用法: /context <问题>\n")

            elif cmd == "/modes":
                print(f"\n📚 可用查询模式:")
                for mode, desc in QUERY_MODE_HELP.items():
                    marker = " ← 当前" if mode == current_mode else ""
                    print(f"  - {mode:8s}: {desc}{marker}")
                print()

            elif cmd == "/trace":
                if len(parts) > 1:
                    value = parts[1].strip().lower()
                    if value in {"on", "true", "1"}:
                        trace = True
                    elif value in {"off", "false", "0"}:
                        trace = False
                    else:
                        print("用法: /trace [on|off]\n")
                        continue
                else:
                    trace = not trace
                print(f"✓ 追踪模式已{'开启' if trace else '关闭'}\n")

            elif cmd == "/help":
                print(f"\n📖 帮助信息:")
                print(f"  /mode <模式>     - 切换查询模式")
                print(f"  /context <问题>  - 仅返回检索上下文")
                print(f"  /trace [on|off]  - 开关追踪日志")
                print(f"  /modes           - 显示所有可用模式")
                print(f"  /quit            - 退出")
                print(f"\n  直接输入问题即可使用当前模式查询。\n")

            else:
                print(f"❌ 未知命令: {cmd}，输入 /help 查看帮助\n")

            continue

        # 执行查询
        query_count += 1
        print(f"\n⏳ 正在查询（{current_mode} 模式）...")
        result, elapsed, intent_decision = await run_query(
            rag, user_input, mode=current_mode, trace=trace,
            modular_naive=modular_naive,
            enable_intent_routing=enable_intent_routing,
            rag_eval=rag_eval,
        )
        print_query_result(
            user_input, result, elapsed, current_mode,
            index=query_count, intent_decision=intent_decision
        )


# ==============================================================================
# 批量查询
# ==============================================================================

async def batch_query(
    rag: LightRAG,
    queries: list[str],
    mode: str = "hybrid",
    only_need_context: bool = False,
    output_file: str | None = None,
    trace: bool = False,
    modular_naive=None,
    enable_intent_routing: bool = True,
    rag_eval: bool = False,
):
    """
    批量执行查询

    参数：
        rag: LightRAG 实例
        queries: 查询问题列表
        mode: 查询模式
        only_need_context: 仅返回检索上下文
        output_file: 输出文件路径（None 则不保存文件）
    """
    print(f"\n{'='*70}")
    print(f"批量查询 - 共 {len(queries)} 个问题")
    print(f"查询模式: {mode} ({QUERY_MODE_HELP.get(mode, '')})")
    print(f"路由判断: {'开启' if enable_intent_routing else '关闭（默认进入数学RAG）'}")
    print(f"RAG测评模式: {'开启' if rag_eval else '关闭'}")
    print(f"{'='*70}\n")

    results = []
    total_time = 0

    for i, query in enumerate(queries, 1):
        print(f"⏳ [{i}/{len(queries)}] 正在查询...")
        result, elapsed, intent_decision = await run_query(
            rag, query, mode=mode, only_need_context=only_need_context,
            trace=trace, modular_naive=modular_naive,
            enable_intent_routing=enable_intent_routing,
            rag_eval=rag_eval,
        )
        total_time += elapsed
        results.append((query, result, elapsed, intent_decision))
        print_query_result(
            query, result, elapsed, mode,
            only_need_context=only_need_context, index=i, intent_decision=intent_decision
        )

    # 打印统计
    print(f"\n{'='*70}")
    print(f"📊 批量查询统计")
    print(f"{'='*70}")
    print(f"  - 查询数量: {len(queries)}")
    print(f"  - 总耗时: {total_time:.2f} 秒")
    print(f"  - 平均耗时: {total_time / len(queries):.2f} 秒/查询")
    print(f"{'='*70}\n")

    # 保存结果到文件
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(f"# 批量查询结果\n")
            f.write(f"# 查询模式: {mode}\n")
            f.write(f"# 查询数量: {len(queries)}\n")
            f.write(f"# 总耗时: {total_time:.2f} 秒\n\n")

            for i, (query, result, elapsed, intent_decision) in enumerate(results, 1):
                f.write(f"{'='*70}\n")
                f.write(f"## 查询 {i} [{elapsed:.2f}s]\n\n")
                f.write(f"**问题**: {query}\n\n")
                f.write(
                    f"**意图识别**: "
                    f"`is_math_query={intent_decision.get('is_math_query')}` "
                    f"`route={intent_decision.get('route')}` "
                    f"`intent_type={intent_decision.get('intent_type')}` "
                    f"`confidence={intent_decision.get('confidence'):.2f}`\n\n"
                )
                f.write(f"**判定理由**: {intent_decision.get('reason', '')}\n\n")
                if only_need_context:
                    f.write(f"**检索上下文**:\n\n{result}\n\n")
                else:
                    f.write(f"**回答**:\n\n{result}\n\n")

        print(f"✓ 结果已保存到: {output_file}")

    return results


# ==============================================================================
# 多模式对比查询
# ==============================================================================

async def compare_modes(
    rag: LightRAG,
    query: str,
    modes: list[str] | None = None,
    trace: bool = False,
    modular_naive=None,
    enable_intent_routing: bool = True,
    rag_eval: bool = False,
):
    """
    使用多种模式查询同一问题，对比结果

    参数：
        rag: LightRAG 实例
        query: 查询问题
        modes: 要对比的模式列表（None 则使用全部模式）
    """
    if modes is None:
        modes = ["local", "global", "hybrid", "naive", "mix"]

    print(f"\n{'='*70}")
    print(f"多模式对比查询")
    print(f"{'='*70}")
    print(f"📝 问题: {query}\n")

    results = []
    for mode in modes:
        print(f"⏳ 正在执行 {mode} 模式查询...")
        result, elapsed, intent_decision = await run_query(
            rag, query, mode=mode, trace=trace, modular_naive=modular_naive,
            enable_intent_routing=enable_intent_routing,
            rag_eval=rag_eval,
        )
        results.append((mode, result, elapsed, intent_decision))
        print(f"  ✓ {mode} 模式完成 ({elapsed:.2f}s)")

    # 打印对比结果
    for mode, result, elapsed, intent_decision in results:
        print(f"\n{'='*70}")
        print(f"【{mode}】{QUERY_MODE_HELP.get(mode, '')} | 耗时: {elapsed:.2f}s")
        print(f"{'='*70}")
        print(
            f"意图识别: is_math_query={intent_decision.get('is_math_query')} | "
            f"route={intent_decision.get('route')} | "
            f"intent_type={intent_decision.get('intent_type')} | "
            f"confidence={intent_decision.get('confidence'):.2f}"
        )
        print(result)

    # 打印耗时对比
    print(f"\n{'='*70}")
    print(f"⏱️  耗时对比:")
    for mode, _, elapsed, _ in results:
        bar = "█" * int(elapsed * 5)
        print(f"  {mode:8s}: {elapsed:6.2f}s {bar}")
    print(f"{'='*70}\n")


# ==============================================================================
# 主函数
# ==============================================================================

async def main():
    """主函数：解析命令行参数并执行查询"""
    parser = argparse.ArgumentParser(
        description="数学知识图谱查询测试工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例：
  # 交互式查询
  python query_math_lightrag.py

  # 指定模式的交互式查询
  python query_math_lightrag.py --mode global

  # 单次查询
  python query_math_lightrag.py --query "什么是勾股定理？"

  # 指定模式的单次查询
  python query_math_lightrag.py --query "二次函数的性质" --mode local

  # 多模式对比
  python query_math_lightrag.py --query "解一元二次方程" --compare

  # 仅返回检索上下文
  python query_math_lightrag.py --query "三角函数" --context-only

  # 批量查询（从文件读取，每行一个问题）
  python query_math_lightrag.py --batch queries.txt --mode hybrid

  # 批量查询并保存结果
  python query_math_lightrag.py --batch queries.txt --output results.md
        """,
    )

    parser.add_argument(
        "--query", "-q", type=str, default=None,
        help="单次查询的问题",
    )
    parser.add_argument(
        "--mode", "-m", type=str, default="hybrid",
        choices=["local", "global", "hybrid", "naive", "mix"],
        help="查询模式（默认: hybrid）",
    )
    parser.add_argument(
        "--batch", "-b", type=str, default=None,
        help="批量查询文件路径（每行一个问题）",
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="批量查询结果输出文件路径",
    )
    parser.add_argument(
        "--context-only", action="store_true",
        help="仅返回检索上下文（不生成回答，用于调试）",
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="使用所有模式查询同一问题并对比结果",
    )
    parser.add_argument(
        "--trace", action="store_true",
        help="输出 LightRAG 内部调用中间结果与 LLM 输入/输出日志",
    )
    parser.add_argument(
        "--intent-routing", type=str, default=os.getenv("INTENT_ROUTING", "on"),
        choices=["on", "off"],
        help="是否启用查询意图路由判断（默认: on；off 时默认进入数学RAG）",
    )
    parser.add_argument(
        "--rag-eval", type=str, default=_resolve_rag_eval_default(),
        choices=["on", "off"],
        help="是否启用RAG测评模式（on时使用math_prompt中的测评输出模板）",
    )

    args = parser.parse_args()
    enable_intent_routing = args.intent_routing.lower() == "on"
    rag_eval = args.rag_eval.lower() == "on"

    # 初始化 LightRAG + ModularNaiveRAG
    rag = None
    modular_naive = None
    try:
        rag = await initialize_rag()
        modular_naive = await initialize_modular_naive(rag)
        if args.trace:
            enable_llm_trace(rag)

        hit_probe = _probe_embedding_hit_for_query(rag, modular_naive)
        if hit_probe["embedding_hit"]:
            print(
                "\n✅ 查询命中当前 embedding 数据库："
                f" workspace={EMBEDDING_WORKSPACE}, "
                f"lightrag_chunks={hit_probe['lightrag_chunk_count']}, "
                f"modular_docs={hit_probe['modular_doc_count']}"
            )
        else:
            print(
                "\n⚠️ 当前 embedding 未命中完整查询库（仅告警，不自动重建）："
                f" mode={EMBEDDING_MODE}, model={EMBEDDING_MODEL_NAME}, dim={EMBEDDING_DIM}"
            )
            print(
                f"   workspace={EMBEDDING_WORKSPACE}, working_dir={WORKING_DIR}, "
                f"os_doc_index={OPENSEARCH_INDEX_NAME}"
            )
            print(
                f"   lightrag_chunks={hit_probe['lightrag_chunk_count']}, "
                f"modular_docs={hit_probe['modular_doc_count']}"
            )
            print(
                "   如需为该 embedding 构建数据，请先运行 "
                "`python run_math_lightrag.py` 并按提示确认重建。"
            )

        if modular_naive and MODULAR_QUERY_HOOK_ENABLED:
            naive_tag = f"ModularNaiveRAG ({modular_naive.retrieval_mode})"
        else:
            naive_tag = "LightRAG native"
        print(f"\n  naive mode: {naive_tag}")
        if MODULAR_NAIVE_ENABLED and MODULAR_QUERY_HOOK_ENABLED:
            print("  mode backend:")
            print("    - local/global/hybrid     -> LightRAG native")
            print("    - mix                     -> KG(native) + vector(Modular 优先)")
            print("    - naive                   -> ModularNaiveRAG")
        else:
            print("  mode backend: all modes -> LightRAG native")
        print(
            f"  intent routing: "
            f"{'on (意图判定后路由)' if enable_intent_routing else 'off (默认进入数学RAG)'}"
        )
        print(f"  rag eval mode: {'on (测评输出模板)' if rag_eval else 'off (正常问答)'}")

        if args.compare and args.query:
            # 多模式对比
            await compare_modes(
                rag, args.query, trace=args.trace, modular_naive=modular_naive,
                enable_intent_routing=enable_intent_routing,
                rag_eval=rag_eval,
            )

        elif args.query:
            # 单次查询
            result, elapsed, intent_decision = await run_query(
                rag, args.query,
                mode=args.mode,
                only_need_context=args.context_only,
                trace=args.trace,
                modular_naive=modular_naive,
                enable_intent_routing=enable_intent_routing,
                rag_eval=rag_eval,
            )
            print_query_result(
                args.query, result, elapsed, args.mode,
                only_need_context=args.context_only,
                intent_decision=intent_decision,
            )

        elif args.batch:
            # 批量查询
            if not os.path.exists(args.batch):
                print(f"❌ 批量查询文件不存在: {args.batch}")
                sys.exit(1)

            with open(args.batch, "r", encoding="utf-8") as f:
                queries = [line.strip() for line in f if line.strip() and not line.startswith("#")]

            if not queries:
                print(f"❌ 批量查询文件为空或无有效问题: {args.batch}")
                sys.exit(1)

            await batch_query(
                rag, queries,
                mode=args.mode,
                only_need_context=args.context_only,
                output_file=args.output,
                trace=args.trace,
                modular_naive=modular_naive,
                enable_intent_routing=enable_intent_routing,
                rag_eval=rag_eval,
            )

        else:
            # 交互式查询
            await interactive_query(
                rag, default_mode=args.mode, trace=args.trace,
                modular_naive=modular_naive,
                enable_intent_routing=enable_intent_routing,
                rag_eval=rag_eval,
            )

    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()

    finally:
        if modular_naive is not None:
            try:
                modular_naive.os_service.client.close()
                print("\n✓ ModularNaiveRAG OpenSearch 连接已关闭")
            except Exception as e:
                print(f"\n[warn] ModularNaiveRAG 清理失败: {e}")
        if rag:
            print("正在清理 LightRAG 资源...")
            await rag.finalize_storages()
            print("✓ LightRAG 资源清理完成")
        release_local_embedding_resources(verbose=True)


# ==============================================================================
# 入口
# ==============================================================================

if __name__ == "__main__":
    asyncio.run(main())
