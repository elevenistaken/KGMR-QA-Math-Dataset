#!/usr/bin/env python3
"""
大模型数学推理能力评测流水线。

支持特性：
  - 三种题型差异化提示词：单选题 / 填空题 / 解答题
  - 多种答案判定策略：精确匹配、数值等价、符号等价
  - 可选 LLM-judge 对解答题推理质量评分
  - OpenAI 兼容 API（支持并发推理）
  - 多维度评测指标 & JSON/Markdown 双格式报告

用法示例：
  python eval_pipeline.py \
      --dataset outputs/sample_dataset.jsonl \
      --api-base https://api.openai.com/v1 \
      --api-key $OPENAI_API_KEY \
      --model gpt-4o \
      --concurrency 8 \
      --output-dir outputs/eval_results
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import dataclass, field, asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    import requests  # type: ignore[import-untyped]
except ImportError:
    requests = None  # type: ignore[assignment]

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:
    yaml = None  # type: ignore[assignment]

TQDM_AVAILABLE = True
try:
    from tqdm.auto import tqdm  # type: ignore[import-untyped]
except ImportError:
    TQDM_AVAILABLE = False

    def tqdm(iterable=None, *_a, **_kw):  # type: ignore[misc]
        return iterable

_REQUESTS_TLS = threading.local()
DEBUG_LOG_PATH = Path("/home/beau/lightrag/.cursor/debug.log")


def _debug_log(
    hypothesis_id: str,
    location: str,
    message: str,
    data: Optional[Dict[str, Any]] = None,
    run_id: str = "pre-fix",
) -> None:
    try:
        payload = {
            "id": f"log_{int(time.time() * 1000)}_{threading.get_ident()}",
            "timestamp": int(time.time() * 1000),
            "runId": run_id,
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data or {},
        }
        with DEBUG_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass


# ── 数据结构 ──────────────────────────────────────────────────────────

@dataclass
class Question:
    qid: str
    stage: str
    qtype: str
    question: str
    gold_answer: str
    gold_analyse: str
    gold_solve: str


@dataclass
class EvalResult:
    qid: str
    stage: str
    qtype: str
    question: str
    gold_answer: str
    model_raw_response: str = ""
    model_extracted_answer: str = ""
    is_correct: bool = False
    strict_correct: bool = False
    match_mode: str = ""
    confidence: float = 0.0
    slot_total: int = 0
    slot_correct: int = 0
    slot_accuracy: float = -1.0
    parse_confidence: float = 0.0
    extract_success: bool = False
    response_tokens: int = 0
    essay_part_total: int = 0
    essay_part_answered: int = 0
    essay_part_correct: int = 0
    essay_partial_score: float = -1.0
    reasoning_score: float = -1.0  # -1 表示未评分
    essay_judge_answer_correctness: float = -1.0
    essay_judge_reasoning_completeness: float = -1.0
    essay_judge_expression_norm: float = -1.0
    essay_judge_subq_coverage: float = -1.0
    essay_judge_subq_accuracy: float = -1.0
    blank_judge_score: float = -1.0  # 填空题辅助 Judge 分（1-5）
    blank_judge_score_norm: float = -1.0  # 填空题辅助 Judge 分（0-1）
    fill_rule_score: float = -1.0  # 填空题规则分（0-1）
    fill_final_score: float = -1.0  # 填空题最终分（0-1，规则优先+Judge兜底）
    answer_bleu2: float = -1.0  # 兼容旧字段（已由 BLEU-4 取代展示）
    answer_bleu4: float = -1.0  # 提取答案与标准答案的 BLEU-4（0-1）
    answer_rouge_1: float = -1.0  # 提取答案与标准答案的 ROUGE-1 F1（0-1）
    answer_rouge_2: float = -1.0  # 提取答案与标准答案的 ROUGE-2 F1（0-1）
    answer_rouge_l: float = -1.0  # 提取答案与标准答案的 ROUGE-L F1（0-1）
    error: str = ""
    latency_ms: float = 0.0


# ── 提示词 ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "你是一个数学解题助手。请仔细阅读题目并给出解答。"
    "请在最后用【答案】标记你的最终答案。"
)

PROMPT_TEMPLATES: Dict[str, str] = {
    "单选题": (
        "请解答下面的单选题，从给出的选项中选择一个正确答案。\n"
        "要求：先给出解题过程，最后一行用 【答案】X 标注你的选项字母（如 A、B、C、D）。\n\n"
        "{question}"
    ),
    "填空题": (
        "请解答下面的填空题。\n"
        "要求：先给出解题过程，最后一行用 【答案】... 标注你的最终答案（只写答案内容）。\n\n"
        "{question}"
    ),
    "解答题": (
        "请解答下面的数学题，给出完整的解题过程。\n"
        "要求：先写出详细的解题步骤，最后用 【答案】... 标注最终答案（如有多问，用分号分隔各小题答案）。\n\n"
        "{question}"
    ),
}

JUDGE_PROMPT_TEMPLATE = (
    "你是一位数学阅卷专家，请根据标准答案对模型回答进行评分。\n\n"
    "【题目】\n{question}\n\n"
    "【标准答案】\n{gold_answer}\n\n"
    "【标准解题过程】\n{gold_solve}\n\n"
    "【模型回答】\n{model_response}\n\n"
    "请从以下维度评分（1-5 分，允许 0.5 分步进）：\n"
    "1. **答案正确性**：最终答案是否正确\n"
    "2. **推理完整性**：解题步骤是否完整、逻辑连贯\n"
    "3. **表述规范性**：数学符号使用是否规范、表达清晰\n"
    "若题目包含多个小问，请按小问逐一核对。若只回答了部分小问，"
    "答案正确性需要均匀按点给分。\n"
    "必须只输出一个 JSON 对象，不要输出其他内容，格式如下：\n"
    "{{\n"
    "  \"答案正确性\": 1-5,\n"
    "  \"推理完整性\": 1-5,\n"
    "  \"表述规范性\": 1-5,\n"
    "  \"子问覆盖率\": 0-1,\n"
    "  \"子问正确率\": 0-1,\n"
    "  \"评语\": \"简要评语\"\n"
    "}}"
)

ESSAY_JUDGE_WEIGHTS: Dict[str, float] = {
    "答案正确性": 0.45,
    "推理完整性": 0.35,
    "表述规范性": 0.20,
}


# ── 文本清洗（思维链过滤 / Judge 压缩）───────────────────────────────

HIDDEN_REASONING_TAGS = (
    "think",
    "analysis",
    "reasoning",
    "scratchpad",
    "reflection",
)


def strip_hidden_reasoning_blocks(text: str) -> str:
    """
    移除常见思维链标签块，避免污染答案提取与 Judge 输入。
    示例：<think>...</think>、<analysis>...</analysis>
    """
    out = text
    for tag in HIDDEN_REASONING_TAGS:
        # 支持属性、大小写、多行内容
        pat = re.compile(rf"<{tag}\b[^>]*>[\s\S]*?</{tag}>", flags=re.IGNORECASE)
        out = pat.sub("", out)
    return out


def truncate_middle(text: str, max_chars: int) -> str:
    """
    中间截断：保留开头和结尾，优先保留最终答案所在尾部内容。
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = int(max_chars * 0.4)
    tail = max_chars - head - 19
    if tail < 0:
        tail = 0
    return text[:head] + "\n...[TRUNCATED]...\n" + text[-tail:]


def _strip_rag_structured_sections(text: str) -> str:
    """
    清洗 RAG 结构化输出：若存在 ``### 回答`` 段落，只保留该段内容
    （含 ``【答案】`` 标记），去除 ``### 依据分层``、``### 推导与说明``、
    ``### 参考文献`` 等辅助段落，避免干扰答案提取。
    对于非 RAG（不含上述段落）的回答，原样返回。
    """
    # 查找 "### 回答" 段落起始位置
    m = re.search(r"^###\s*回答\s*$", text, re.MULTILINE)
    if m:
        body_start = m.end()
        # 段落结束于下一个 ### 标题或文本末尾
        m_next = re.search(r"^###\s", text[body_start:], re.MULTILINE)
        if m_next:
            body = text[body_start : body_start + m_next.start()]
        else:
            body = text[body_start:]
        stripped = body.strip()
        if stripped:
            return stripped

    # 没有 "### 回答" 段落时，仅移除不含答案的辅助段落，
    # 保留 "### 推导与说明"（答案可能在其中）。
    _rag_aux_re = re.compile(
        r"^###\s*(?:依据分层|参考文献)\s*$"
        r"[\s\S]*?"
        r"(?=^###\s|\Z)",
        re.MULTILINE,
    )
    cleaned = _rag_aux_re.sub("", text)
    # 去除段落之间的 Markdown 水平线
    cleaned = re.sub(r"^-{3,}\s*$", "", cleaned, flags=re.MULTILINE)
    return cleaned.strip() if cleaned.strip() else text


def sanitize_response_for_extraction(response: str) -> str:
    """
    为答案提取做预清洗：去除思维链块、RAG 结构化段落与噪声空白。
    """
    text = strip_hidden_reasoning_blocks(response)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = _strip_rag_structured_sections(text)
    return text.strip()


def sanitize_response_for_judge(response: str, max_chars: int = 12000) -> str:
    """
    为 Judge 构造紧凑输入：
    1) 去思维链
    2) 压缩多余空白
    3) 长度预算控制（中间截断）
    """
    text = strip_hidden_reasoning_blocks(response)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Judge 保留“推导与说明/回答”，仅移除明显噪声段，避免误伤推理质量评分
    rag_aux_re = re.compile(
        r"^###\s*(?:依据分层|参考文献)\s*$"
        r"[\s\S]*?"
        r"(?=^###\s|\Z)",
        re.MULTILINE,
    )
    text = rag_aux_re.sub("", text)
    text = re.sub(r"^-{3,}\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return truncate_middle(text, max_chars=max_chars)


def _prepare_judge_model_response(
    response: str,
    *,
    qtype: str,
    max_chars: int = 12000,
) -> str:
    """
    Judge 输入构造：
    - 解答题：保留清洗后的完整回答（用于评估推理与表述），并附上提取答案；
    - 其他题型：优先仅最终答案，提取失败时回退正文。
    """
    cleaned = sanitize_response_for_judge(response, max_chars=max_chars)
    extracted, ok = extract_answer_from_response(cleaned, qtype)
    if qtype == "解答题":
        if ok and extracted:
            merged = f"【模型提取答案】{extracted}\n\n【模型完整回答】\n{cleaned}"
            return truncate_middle(merged, max_chars=max_chars)
        return cleaned
    if ok and extracted:
        return extracted
    return cleaned


# ── LLM 调用 ────────────────────────────────────────────────────────

def call_llm(
    api_base: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    timeout: int = 120,
    response_format: Optional[Dict[str, Any]] = None,
) -> Tuple[str, int]:
    """调用 OpenAI 兼容 API，返回 (response_text, completion_tokens)。"""
    if requests is None:
        raise RuntimeError("请先安装 requests: pip install requests")

    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "extra_body": {"enable_thinking": False},
    }
    if response_format is not None:
        payload["response_format"] = response_format
    session = getattr(_REQUESTS_TLS, "session", None)
    if session is None:
        session = requests.Session()
        _REQUESTS_TLS.session = session
    resp = session.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    choice = data["choices"][0]
    text = choice.get("message", {}).get("content", "")
    usage = data.get("usage", {})
    tokens = usage.get("completion_tokens", len(text))
    return text, tokens


class MathLightRAGClient:
    """
    复用 query_math_lightrag 的初始化与查询路径：
      initialize_rag -> initialize_modular_naive -> run_query
    """

    _shared_loop_lock = threading.Lock()
    _shared_loop: Optional[asyncio.AbstractEventLoop] = None
    _shared_loop_thread: Optional[threading.Thread] = None
    _shared_loop_ref_count: int = 0
    _runtime_module_lock = threading.Lock()
    _runtime_module_signature: Optional[Tuple[Tuple[str, str], ...]] = None
    _runtime_modules: Optional[Tuple[Any, Any]] = None

    def __init__(
        self,
        *,
        mode: str,
        response_type: str,
        enable_intent_routing: bool,
        trace: bool,
        query_timeout: int,
        serialize_queries: bool = True,
        env_overrides: Optional[Dict[str, str]] = None,
        rag_eval: bool = False,
    ) -> None:
        self.mode = mode
        self.response_type = response_type
        self.enable_intent_routing = enable_intent_routing
        self.trace = trace
        self.query_timeout = query_timeout
        self.serialize_queries = serialize_queries
        self.env_overrides = env_overrides or {}
        self.rag_eval = rag_eval
        self._query_lock = threading.Lock()
        self._closed = False

        self._loop, self._loop_thread = self._acquire_shared_loop()

        self._rag = None
        self._modular_naive = None
        self._run_query = None
        self._run_math_module = None
        try:
            self._init_runtime()
        except Exception:
            is_last_client = self._release_shared_loop_ref()
            if is_last_client:
                try:
                    self._loop.call_soon_threadsafe(self._loop.stop)
                    self._loop_thread.join(timeout=5)
                    self._clear_shared_loop_refs()
                except Exception:
                    pass
            raise

    @classmethod
    def _run_loop_forever(cls, loop: asyncio.AbstractEventLoop) -> None:
        asyncio.set_event_loop(loop)
        loop.run_forever()

    @classmethod
    def _acquire_shared_loop(cls) -> Tuple[asyncio.AbstractEventLoop, threading.Thread]:
        with cls._shared_loop_lock:
            loop = cls._shared_loop
            loop_thread = cls._shared_loop_thread
            if (
                loop is None
                or loop_thread is None
                or (not loop_thread.is_alive())
                or loop.is_closed()
            ):
                loop = asyncio.new_event_loop()
                loop_thread = threading.Thread(
                    target=cls._run_loop_forever,
                    args=(loop,),
                    daemon=True,
                )
                loop_thread.start()
                cls._shared_loop = loop
                cls._shared_loop_thread = loop_thread
                cls._shared_loop_ref_count = 0

            cls._shared_loop_ref_count += 1
            return loop, loop_thread

    @classmethod
    def _release_shared_loop_ref(cls) -> bool:
        with cls._shared_loop_lock:
            if cls._shared_loop_ref_count > 0:
                cls._shared_loop_ref_count -= 1
            return cls._shared_loop_ref_count == 0

    @classmethod
    def _clear_shared_loop_refs(cls) -> None:
        with cls._shared_loop_lock:
            cls._shared_loop = None
            cls._shared_loop_thread = None
            cls._shared_loop_ref_count = 0

    def _run_coro_sync(self, coro: Any, timeout: Optional[float] = None) -> Any:
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    @classmethod
    def _get_runtime_modules(
        cls,
        env_signature: Tuple[Tuple[str, str], ...],
    ) -> Tuple[Any, Any, bool]:
        """
        按环境签名复用运行时模块，避免同配置重复 reload 带来的抖动。
        返回: (run_math_module, query_module, did_reload)
        """
        with cls._runtime_module_lock:
            cached = cls._runtime_modules
            if cached is not None and cls._runtime_module_signature == env_signature:
                run_math_module, query_module = cached
                return run_math_module, query_module, False

            run_math_module = importlib.import_module("run_math_lightrag")
            query_module = importlib.import_module("query_math_lightrag")

            # 首次加载直接复用 import 结果；仅在签名变化时执行 reload。
            did_reload = cached is not None
            if did_reload:
                run_math_module = importlib.reload(run_math_module)
                query_module = importlib.reload(query_module)

            cls._runtime_modules = (run_math_module, query_module)
            cls._runtime_module_signature = env_signature
            return run_math_module, query_module, did_reload

    def _init_runtime(self) -> None:
        # 延迟导入，避免非 RAG 场景增加依赖负担
        math_rag_root = str(Path(__file__).resolve().parents[1])
        if math_rag_root not in sys.path:
            sys.path.insert(0, math_rag_root)

        for k, v in self.env_overrides.items():
            os.environ[k] = str(v)
        env_signature: Tuple[Tuple[str, str], ...] = tuple(
            sorted((str(k), str(v)) for k, v in self.env_overrides.items())
        )
        # #region agent log
        _debug_log(
            "H3",
            "eval_pipeline.py:MathLightRAGClient._init_runtime:start",
            "begin rag runtime init",
            {
                "mode": self.mode,
                "serialize_queries": self.serialize_queries,
                "rag_eval": self.rag_eval,
                "env_overrides_keys": sorted(list(self.env_overrides.keys())),
                "env_signature_size": len(env_signature),
                "query_timeout": self.query_timeout,
            },
        )
        # #endregion
        try:
            run_math_module, query_module, did_reload = self._get_runtime_modules(env_signature)

            initialize_rag = getattr(query_module, "initialize_rag")
            initialize_modular_naive = getattr(query_module, "initialize_modular_naive")
            run_query = getattr(query_module, "run_query")

            async def _init() -> Tuple[Any, Any]:
                rag = await initialize_rag()
                modular_naive = await initialize_modular_naive(rag)
                return rag, modular_naive

            rag, modular_naive = self._run_coro_sync(_init(), timeout=max(self.query_timeout, 180))
            self._rag = rag
            self._modular_naive = modular_naive
            self._run_query = run_query
            self._run_math_module = run_math_module
            # #region agent log
            _debug_log(
                "H3",
                "eval_pipeline.py:MathLightRAGClient._init_runtime:module_load",
                "runtime modules prepared",
                {
                    "reloaded": did_reload,
                    "env_signature_size": len(env_signature),
                },
            )
            # #endregion
        except Exception as e:
            # #region agent log
            _debug_log(
                "H3",
                "eval_pipeline.py:MathLightRAGClient._init_runtime:error",
                "rag runtime init failed",
                {
                    "error_type": type(e).__name__,
                    "error": str(e),
                },
            )
            # #endregion
            raise
        # #region agent log
        _debug_log(
            "H3",
            "eval_pipeline.py:MathLightRAGClient._init_runtime:done",
            "rag runtime init completed",
            {},
        )
        # #endregion

    def query(self, query_text: str, qtype: str = "解答题") -> Tuple[str, int]:
        if self._rag is None or self._run_query is None:
            raise RuntimeError("MathLightRAGClient 尚未完成初始化")

        async def _query_once() -> Tuple[str, float, Dict[str, Any]]:
            return await self._run_query(
                self._rag,
                query_text,
                mode=self.mode,
                only_need_context=False,
                response_type=self.response_type,
                trace=self.trace,
                modular_naive=self._modular_naive,
                enable_intent_routing=self.enable_intent_routing,
                rag_eval=self.rag_eval,
                eval_qtype=qtype,
            )

        def _do_query() -> Tuple[str, int]:
            result, _elapsed, _intent = self._run_coro_sync(
                _query_once(), timeout=max(self.query_timeout, 30)
            )
            text = str(result) if result is not None else ""
            # 无 usage 信息时，使用字符长度作为近似输出规模
            return text, len(text)

        if self.serialize_queries:
            with self._query_lock:
                return _do_query()
        return _do_query()

    def close(self) -> None:
        if self._closed:
            return
        is_last_client = False
        released_ref = False

        async def _finalize() -> None:
            if self._modular_naive is not None:
                try:
                    self._modular_naive.os_service.client.close()
                except Exception:
                    pass
            if self._rag is not None:
                try:
                    await self._rag.finalize_storages()
                except Exception:
                    pass

        async def _drain_loop_tasks() -> None:
            # LightRAG 内部可能有后台协程（限流 worker / health check），
            # 关闭前先显式取消并回收，避免 "Task was destroyed but it is pending"。
            current = asyncio.current_task()
            pending = [t for t in asyncio.all_tasks() if t is not current and not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            try:
                await self._loop.shutdown_asyncgens()
            except Exception:
                pass
            try:
                await self._loop.shutdown_default_executor()
            except Exception:
                pass

        try:
            self._run_coro_sync(_finalize(), timeout=max(self.query_timeout, 60))
            is_last_client = self._release_shared_loop_ref()
            released_ref = True
            if is_last_client:
                self._run_coro_sync(_drain_loop_tasks(), timeout=30)
        finally:
            try:
                if not released_ref:
                    is_last_client = self._release_shared_loop_ref()
                if is_last_client and self._run_math_module is not None:
                    try:
                        release_fn = getattr(self._run_math_module, "release_local_embedding_resources", None)
                        if callable(release_fn):
                            release_fn(verbose=False)
                    except Exception:
                        pass
                if is_last_client:
                    self._loop.call_soon_threadsafe(self._loop.stop)
                    self._loop_thread.join(timeout=5)
                    self._clear_shared_loop_refs()
            except Exception:
                pass
            self._closed = True


STAGE_TOKEN_BY_CN: Dict[str, str] = {
    "小学": "primary",
    "初中": "junior",
    "高中": "senior",
}


def _replace_stage_token(base_value: str, target_token: str) -> str:
    if not base_value:
        return base_value
    out = str(base_value)
    out = re.sub(r"(?i)primary|junior|senior", target_token, out)
    out = out.replace("小学", target_token).replace("初中", target_token).replace("高中", target_token)
    return out


def _load_math_rag_yaml_defaults() -> Dict[str, Any]:
    yaml_path = Path(__file__).resolve().parents[1] / "math_rag.yaml"
    if yaml is None or not yaml_path.exists():
        return {}
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}

    paths = data.get("paths", {}) if isinstance(data, dict) else {}
    modular = data.get("modular_naive", {}) if isinstance(data, dict) else {}
    opensearch = modular.get("opensearch", {}) if isinstance(modular, dict) else {}
    qa = modular.get("qa", {}) if isinstance(modular, dict) else {}

    return {
        "working_dir": str(paths.get("working_dir", "") or ""),
        "doc_index": str(opensearch.get("index_name", "") or ""),
        "qa_index": str(qa.get("index_name", "") or ""),
        "rag_eval": bool((data.get("query", {}) if isinstance(data, dict) else {}).get("rag_eval", False)),
    }


def _build_stage_rag_env_overrides(
    stage_cn: str,
    *,
    working_dir_template: str,
    doc_index_template: str,
    qa_index_template: str,
) -> Dict[str, str]:
    token = STAGE_TOKEN_BY_CN.get(stage_cn)
    if token is None:
        raise ValueError(f"未知学段，无法路由学段数据库: {stage_cn}")
    return {
        "WORKING_DIR": _replace_stage_token(working_dir_template, token),
        "OPENSEARCH_INDEX_NAME": _replace_stage_token(doc_index_template, token),
        "OPENSEARCH_QA_INDEX_NAME": _replace_stage_token(qa_index_template, token),
    }


# ── 答案提取 ────────────────────────────────────────────────────────

def extract_answer_from_response(response: str, qtype: str) -> Tuple[str, bool]:
    """从模型输出中提取最终答案。返回 (answer, success)。"""
    def _cleanup_extracted_answer(ans: str) -> str:
        s = ans.strip().lstrip("：:").strip()
        # 去掉常见 Markdown 外层包裹，避免提取成裸 "**"
        s = re.sub(r"^\*\*(.*?)\*\*$", r"\1", s, flags=re.DOTALL)
        s = re.sub(r"^__(.*?)__$", r"\1", s, flags=re.DOTALL)
        s = re.sub(r"^`(.*?)`$", r"\1", s, flags=re.DOTALL)
        s = s.strip().rstrip("。.；;")
        if s in {"*", "**", "_", "__", "`", "```"}:
            return ""
        return s

    marker_patterns = [
        r"【答案】\s*(.*?)(?:\n|$)",
        r"\[答案\]\s*(.*?)(?:\n|$)",
        r"答案\s*[是为：:]\s*(.*?)(?:\n|$)",
        r"(?:故|所以|因此)\s*(?:选|答案\s*[是为]?)\s*[：:]?\s*(.*?)(?:\n|$)",
    ]

    for pat in marker_patterns:
        m = re.search(pat, response, re.DOTALL)
        if m:
            ans = _cleanup_extracted_answer(m.group(1))
            if ans:
                return ans, True
            # 若命中【答案】但本行仅有 markdown 标记，尝试读取后续非空行
            tail = response[m.end():]
            for line in tail.splitlines():
                cand = _cleanup_extracted_answer(line)
                if cand:
                    return cand, True

    if qtype == "单选题":
        # 优先在结尾查找“最终答案锚点”，避免抓到中途推理中的“选X”
        tail = response[-500:] if len(response) > 500 else response
        m = re.search(
            r"(?:【答案】|\[答案\]|答案(?:是|为)?|故选|选项)\s*[：:]?\s*([A-D])\s*[。.\n]*$",
            tail,
            flags=re.IGNORECASE,
        )
        if m:
            return m.group(1).upper().strip(), True

        patterns = [
            r"(?:故选|故答案选|答案(?:是|为)?|选项|选择)\s*[：:]?\s*([A-D])\b",
            r"(?:答案是|选择)\s*([A-D])",
            r"(?:正确.*?(?:选项|答案).*?)([A-D])\b",
        ]
        for pat in patterns:
            ms = list(re.finditer(pat, response, flags=re.IGNORECASE))
            if ms:
                return ms[-1].group(1).upper().strip(), True
        # 最后尝试从末尾找独立字母
        tail = response[-200:] if len(response) > 200 else response
        m = re.search(r"\b([A-D])\s*[。.\n]*$", tail)
        if m:
            return m.group(1).upper().strip(), True

    if qtype == "填空题":
        m = re.search(r"(?:故答案为|填)\s*[：:]?\s*(.*?)(?:\n|$)", response)
        if m and m.group(1).strip():
            ans = _cleanup_extracted_answer(m.group(1))
            if ans:
                return ans, True

    # 通用兜底：兼容普通单模型未按“【答案】”模板输出的情况
    # 1) 先尝试“最终答案/答案为”等明显锚点（取最后一次）
    generic_markers = [
        r"(?:最终答案|答案|答)\s*(?:是|为|[:：])\s*(.+)$",
        r"(?:因此|所以|故)\s*(?:可得|可知|可求得|答案)\s*[:：]?\s*(.+)$",
    ]
    for pat in generic_markers:
        ms = list(re.finditer(pat, response, flags=re.IGNORECASE | re.MULTILINE))
        if ms:
            ans = _cleanup_extracted_answer(ms[-1].group(1))
            if ans:
                return ans, True

    # 2) 最后一行兜底：常见于只在末行给答案的普通回复
    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    if lines:
        tail_line = _cleanup_extracted_answer(lines[-1])
        # 避免把纯解释句误当答案；若包含数字/字母选项/数学符号则接受
        if tail_line and re.search(r"([A-D]\b|[-+]?\d|[=<>≤≥]|\\frac|\\sqrt|\$)", tail_line, flags=re.IGNORECASE):
            return tail_line, True

    return "", False


# ── 答案判定 ────────────────────────────────────────────────────────

def _normalize_text(s: str) -> str:
    """统一全角、空白、标点后比较。"""
    trans = str.maketrans("（）【】，。：；＝＋－", "()[],.;:=+-")
    s = s.translate(trans)
    s = re.sub(r"\s+", "", s)
    s = s.strip("。.；;，,")
    return s.lower()


def _tokenize_for_metric(text: str) -> List[str]:
    """
    轻量分词：英文/数字按连续串，中文按字，其余符号按单字符。
    用于 BLEU/ROUGE 的辅助比较。
    """
    s = _normalize_text(text)
    if not s:
        return []
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]|[^a-z0-9\s]", s)


def _ngram_counts(tokens: List[str], n: int) -> Counter:
    if len(tokens) < n or n <= 0:
        return Counter()
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def compute_bleu(candidate: str, reference: str, max_n: int = 4) -> float:
    """
    计算轻量 BLEU-N（带 +1 平滑，范围 0-1），仅作辅助信号。
    默认 max_n=4，对应 BLEU-4。
    """
    cand_tokens = _tokenize_for_metric(candidate)
    ref_tokens = _tokenize_for_metric(reference)
    if not cand_tokens or not ref_tokens:
        return 0.0

    precisions: List[float] = []
    max_n = max(1, int(max_n))
    for n in range(1, max_n + 1):
        cand_ng = _ngram_counts(cand_tokens, n)
        ref_ng = _ngram_counts(ref_tokens, n)
        clipped = sum(min(cnt, ref_ng.get(ng, 0)) for ng, cnt in cand_ng.items())
        total = sum(cand_ng.values())
        p_n = (clipped + 1.0) / (total + 1.0) if total > 0 else 1.0
        precisions.append(p_n)

    c = len(cand_tokens)
    r = len(ref_tokens)
    bp = 1.0 if c > r else math.exp(1.0 - (r / max(c, 1)))
    score = bp * math.exp(sum(math.log(max(p, 1e-12)) for p in precisions) / len(precisions))
    return max(0.0, min(1.0, score))


def compute_bleu2(candidate: str, reference: str) -> float:
    """兼容旧函数名：返回 BLEU-2。"""
    return compute_bleu(candidate, reference, max_n=2)


def _lcs_len(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    # 滚动数组，避免二维表占用过大内存
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        curr = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def compute_rouge_l_f1(candidate: str, reference: str) -> float:
    """
    计算 ROUGE-L F1（范围 0-1），仅作辅助信号。
    """
    cand_tokens = _tokenize_for_metric(candidate)
    ref_tokens = _tokenize_for_metric(reference)
    if not cand_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_len(cand_tokens, ref_tokens)
    if lcs <= 0:
        return 0.0
    prec = lcs / len(cand_tokens)
    rec = lcs / len(ref_tokens)
    if prec + rec <= 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def compute_rouge_n_f1(candidate: str, reference: str, n: int = 1) -> float:
    """
    计算 ROUGE-N F1（范围 0-1），仅作辅助信号。
    """
    n = max(1, int(n))
    cand_tokens = _tokenize_for_metric(candidate)
    ref_tokens = _tokenize_for_metric(reference)
    if not cand_tokens or not ref_tokens:
        return 0.0
    cand_ng = _ngram_counts(cand_tokens, n)
    ref_ng = _ngram_counts(ref_tokens, n)
    if not cand_ng or not ref_ng:
        return 0.0
    overlap = sum(min(cnt, ref_ng.get(ng, 0)) for ng, cnt in cand_ng.items())
    if overlap <= 0:
        return 0.0
    prec = overlap / max(sum(cand_ng.values()), 1)
    rec = overlap / max(sum(ref_ng.values()), 1)
    if prec + rec <= 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def _compile_gold_regex(gold_answer: str) -> Optional[re.Pattern]:
    """
    填空题正则标准答案约定：
      1) re:<pattern>
      2) /<pattern>/（可选 flags: /.../i）
    """
    s = gold_answer.strip()
    if not s:
        return None

    pattern = ""
    flags = 0
    if s.startswith("re:"):
        pattern = s[3:].strip()
    else:
        m = re.match(r"^/(.*?)/([imsxADSU]*)$", s)
        if m:
            pattern = m.group(1)
            flag_str = m.group(2)
            if "i" in flag_str:
                flags |= re.IGNORECASE
            if "m" in flag_str:
                flags |= re.MULTILINE
            if "s" in flag_str:
                flags |= re.DOTALL
    if not pattern:
        return None
    try:
        return re.compile(pattern, flags=flags)
    except re.error:
        return None


def _try_parse_number(s: str) -> Optional[float]:
    """尝试将字符串解析为数字（支持分数、百分比）。"""
    # 去除常见子问编号前缀，避免将 "(1)" 误识别为答案数值
    s = re.sub(
        r"^\s*(?:\(|（)\s*(?:\d+|[ivxIVX]+|[一二三四五六七八九十]+)\s*(?:\)|）)\s*",
        "",
        s,
    )
    s = _normalize_text(s).replace("$", "").replace("\\", "")
    s = re.sub(r"[a-z]+", "", s)  # 去除单位
    # 分数 a/b
    m = re.match(r"^[({]?(-?\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)[)}]?$", s)
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except (ValueError, ZeroDivisionError):
            pass
    # 百分比
    m = re.match(r"^(-?\d+(?:\.\d+)?)%$", s)
    if m:
        try:
            return float(m.group(1)) / 100
        except ValueError:
            pass
    # 普通数字
    try:
        return float(s)
    except ValueError:
        pass

    # 文本中提取首个数字/分数（用于“44千米/小时”“约43.8”这类）
    m = re.search(r"(-?\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)", s)
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except (ValueError, ZeroDivisionError):
            pass
    m = re.search(r"(-?\d+(?:\.\d+)?)(%)?", s)
    if m:
        try:
            val = float(m.group(1))
            if m.group(2):
                val /= 100.0
            return val
        except ValueError:
            pass
    return None


def _numeric_tokens_equiv(a: str, b: str) -> bool:
    """比较两个数值 token 是否等价（支持分数/小数）。"""
    av = _try_parse_number(a)
    bv = _try_parse_number(b)
    if av is not None and bv is not None:
        if bv == 0:
            return abs(av) < 1e-9
        return abs(av - bv) / max(abs(bv), 1e-15) < 1e-6
    return _normalize_text(a) == _normalize_text(b)


def _parse_numeric_list(text: str) -> List[str]:
    """解析“纯数值列表”文本（如 1,2,3 / 1；2；3 / 1 2 3）。"""
    s = _normalize_text(text)
    if not s:
        return []
    s = s.replace("、", ",").replace(";", ",")
    s = re.sub(r"\s+", ",", s)
    s = re.sub(r",+", ",", s).strip(",")
    item = r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?"
    if not re.fullmatch(rf"{item}(?:,{item})+", s):
        return []
    return [x for x in s.split(",") if x]


def _extract_trailing_numeric_list(text: str) -> List[str]:
    """从文本末尾提取数值列表（用于“过程+最终列表答案”场景）。"""
    s = _normalize_text(text).replace("、", ",").replace(";", ",")
    item = r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?"
    m = re.search(rf"({item}(?:,{item}){{1,}})$", s)
    if not m:
        return []
    return [x for x in m.group(1).split(",") if x]


def _numeric_lists_equiv(a_list: List[str], b_list: List[str]) -> bool:
    if not a_list or not b_list or len(a_list) != len(b_list):
        return False
    return all(_numeric_tokens_equiv(a, b) for a, b in zip(a_list, b_list))


def _strip_numbered_prefix(s: str) -> str:
    return re.sub(
        r"^(?:\(|（)\s*(?:\d+|[ivxIVX]+|[一二三四五六七八九十]+)\s*(?:\)|）)\s*",
        "",
        s.strip(),
    )


def _extract_latex_fragments(text: str) -> List[str]:
    frags = re.findall(r"\$(.*?)\$", text, flags=re.DOTALL)
    out: List[str] = []
    for f in frags:
        t = _strip_numbered_prefix(f.strip())
        if t:
            out.append(t)
    return out


def _normalize_latex_expr(s: str) -> str:
    """轻量 LaTeX 表达式规范化，用于符号等价比较。"""
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\quad", " ").replace("\\qquad", " ")
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\dfrac", r"\\frac", s)
    s = re.sub(r"\\tfrac", r"\\frac", s)
    s = re.sub(r"\s+", "", s)
    s = s.strip("$").strip()
    return s


def _evaluate_basic_match(model_answer: str, gold_answer: str, qtype: str) -> Tuple[bool, bool, str, float]:
    """
    返回: (is_correct, strict_correct, match_mode, confidence)
    strict_correct 表示高确定性判定（字母/精确文本/数值等价）。
    """
    if not model_answer:
        return False, False, "empty_answer", 0.0

    # 单选题：只需比较选项字母
    if qtype == "单选题":
        model_letter = re.search(r"[A-D]", model_answer.upper())
        gold_letter = re.search(r"[A-D]", gold_answer.upper())
        if model_letter and gold_letter:
            ok = model_letter.group() == gold_letter.group()
            return ok, ok, "choice_letter", 1.0 if ok else 0.0
        return False, False, "choice_parse_fail", 0.0

    # 填空题正则匹配（用于支持可接受答案集合）
    if qtype == "填空题":
        rgx = _compile_gold_regex(gold_answer)
        if rgx is not None:
            ok = bool(rgx.fullmatch(model_answer.strip()))
            return ok, ok, "regex_fullmatch", 1.0 if ok else 0.0

    # 精确文本匹配
    if _normalize_text(model_answer) == _normalize_text(gold_answer):
        return True, True, "text_exact", 1.0

    # 常见“主答案+补充说明”场景：如“够；多出190元”
    if qtype in ("填空题", "解答题") and re.search(r"[;；,，]", model_answer):
        model_first = _split_by_delim(model_answer, r"[;；,，]")
        if model_first and _normalize_text(model_first[0]) == _normalize_text(gold_answer):
            return True, False, "text_prefix_exact", 0.9

    # 数值列表等价（如 1,2,3 vs 1；2；3）
    model_num_list = _parse_numeric_list(model_answer)
    gold_num_list = _parse_numeric_list(gold_answer)
    if _numeric_lists_equiv(model_num_list, gold_num_list):
        return True, True, "numeric_list_equiv", 0.98
    # 解答题常见“标准答案含过程描述，末尾给出列表结论”
    if qtype == "解答题" and model_num_list:
        gold_tail_list = _extract_trailing_numeric_list(gold_answer)
        if _numeric_lists_equiv(model_num_list, gold_tail_list):
            return True, False, "numeric_list_tail_match", 0.9

    # 解答题多式 LaTeX 对应比较（如 "$2\\sqrt{7}$；$\\frac{\\sqrt{3}}{2}$"）
    if qtype == "解答题":
        model_latex_parts = _extract_latex_fragments(model_answer)
        gold_latex_parts = _extract_latex_fragments(gold_answer)
        if (
            len(model_latex_parts) >= 2
            and len(model_latex_parts) == len(gold_latex_parts)
            and all(
                _normalize_latex_expr(m) == _normalize_latex_expr(g)
                for m, g in zip(model_latex_parts, gold_latex_parts)
            )
        ):
            return True, False, "latex_parts_equiv", 0.9

    # 数值等价
    m_num = _try_parse_number(model_answer)
    g_num = _try_parse_number(gold_answer)
    if m_num is not None and g_num is not None:
        # 容忍“百分号缺失/多写”的尺度差异：17.6% vs 17.6
        pct_scaled_ok = (
            abs(m_num - g_num * 100.0) <= 1e-6
            or abs(g_num - m_num * 100.0) <= 1e-6
        )
        if pct_scaled_ok:
            return True, False, "numeric_percent_scaled", 0.86
        # 允许轻微四舍五入误差（如 43.8 vs 44）
        rounded_equiv = abs(round(m_num) - round(g_num)) == 0 and abs(m_num - g_num) <= 0.25
        if rounded_equiv:
            return True, False, "numeric_rounded_equiv", 0.85
        if g_num == 0:
            ok = abs(m_num) < 1e-9
            return ok, ok, "numeric_equiv", 0.98 if ok else 0.0
        ok = abs(m_num - g_num) / max(abs(g_num), 1e-15) < 1e-6
        return ok, ok, "numeric_equiv", 0.98 if ok else 0.0

    # LaTeX 符号等价（轻量级）
    if _normalize_latex_expr(model_answer) == _normalize_latex_expr(gold_answer):
        return True, False, "latex_equiv", 0.9

    return False, False, "no_match", 0.0


def _split_numbered_slots(text: str) -> List[str]:
    """按 (1)/(2) 或 （1）（2）样式切分多空答案。"""
    marker = re.compile(
        r"(?:(?<=^)|(?<=[\s\n;；。,:：、$]))"
        r"(?:\(|（)\s*(?:[1-9]\d*|[ivxIVX]+|[一二三四五六七八九十]+)\s*(?:\)|）)\s*[：:\.\-、]?\s*"
    )
    ms = list(marker.finditer(text))
    if len(ms) < 2:
        return []
    parts: List[str] = []
    for i, m in enumerate(ms):
        start = m.end()
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        seg = text[start:end].strip().strip("。.;；,，")
        if seg:
            parts.append(seg)
    return parts


def _split_by_delim(text: str, pat: str) -> List[str]:
    parts = [p.strip().strip("。.;；,，") for p in re.split(pat, text)]
    return [p for p in parts if p]


def _can_use_whitespace_slot_split(text: str) -> bool:
    s = text.strip()
    if not s or not re.search(r"\s+", s):
        return False
    if re.search(r"[;；,，、\n]", s):
        return False
    # 含变量/等号/LaTeX 时通常是单个表达式，不应按空格拆槽
    if re.search(r"[$=a-zA-Z]", s):
        return False
    # 区间/集合类答案不适合按空格切分（如 [-6,-5) \cup (0,3)）
    if re.search(r"(\\cup|∞|infty|[\[\]\(\)\{\}])", s, flags=re.IGNORECASE):
        return False
    return True


def _parse_fill_slots_by_gold(model_answer: str, gold_answer: str) -> Tuple[List[str], List[str], str, float]:
    """
    使用 gold 的结构来约束填空题多空切分，降低过切风险。
    返回 (model_slots, gold_slots, split_mode, parse_confidence)。
    """
    gold_slots = _split_numbered_slots(gold_answer)
    if gold_slots:
        model_slots = _split_numbered_slots(model_answer)
        if model_slots:
            conf = 0.98 if len(model_slots) == len(gold_slots) else 0.6
            return model_slots, gold_slots, "numbered", conf
        # model 未按序号输出，回退到分号
        model_slots = _split_by_delim(model_answer, r"[;；]")
        conf = 0.75 if len(model_slots) == len(gold_slots) else 0.45
        return model_slots, gold_slots, "numbered_fallback_semicolon", conf

    if re.search(r"[;；]", gold_answer):
        gold_slots = _split_by_delim(gold_answer, r"[;；]")
        model_slots = _split_by_delim(model_answer, r"[;；]")
        if len(model_slots) != len(gold_slots):
            model_slots_mixed = _split_by_delim(model_answer, r"[;；,，、\s]+")
            if len(model_slots_mixed) == len(gold_slots):
                return model_slots_mixed, gold_slots, "semicolon_fallback_mixed", 0.86
        conf = 0.92 if len(model_slots) == len(gold_slots) else 0.5
        return model_slots, gold_slots, "semicolon", conf

    if re.search(r"[，,、]", gold_answer):
        gold_slots = _split_by_delim(gold_answer, r"[，,、]")
        model_slots = _split_by_delim(model_answer, r"[，,、]")
        if len(model_slots) != len(gold_slots):
            model_slots_mixed = _split_by_delim(model_answer, r"[，,、;；\s]+")
            if len(model_slots_mixed) == len(gold_slots):
                return model_slots_mixed, gold_slots, "comma_fallback_mixed", 0.84
        conf = 0.82 if len(model_slots) == len(gold_slots) else 0.45
        return model_slots, gold_slots, "comma", conf

    if _can_use_whitespace_slot_split(gold_answer):
        gold_slots = _split_by_delim(gold_answer, r"\s+")
        model_slots = _split_by_delim(model_answer, r"[;；,，、\s]+")
        conf = 0.88 if len(model_slots) == len(gold_slots) else 0.48
        return model_slots, gold_slots, "whitespace", conf

    if "\n" in gold_answer:
        gold_slots = _split_by_delim(gold_answer, r"\n+")
        model_slots = _split_by_delim(model_answer, r"\n+")
        conf = 0.8 if len(model_slots) == len(gold_slots) else 0.45
        return model_slots, gold_slots, "newline", conf

    # 无明显多空结构，作为单空处理
    return [model_answer.strip()], [gold_answer.strip()], "single", 1.0


def _strip_subanswer_label(text: str) -> str:
    """去除子问标签前缀：如(1)/(I)/（二）/第1问。"""
    s = text.strip()
    s = re.sub(r"^(?:第\s*\d+\s*问\s*[:：.]?\s*)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^(?:\(|（)\s*(?:\d+|[ivxIVX]+|[一二三四五六七八九十]+)\s*(?:\)|）)\s*[：:\.\-、]?\s*", "", s)
    return s.strip()


def _split_essay_parts(text: str) -> List[str]:
    """
    解答题多问切分：
    1) 优先按 (1)/(2)/(I)/(II) 等标签切
    2) 其次按分号切
    3) 否则单段
    """
    numbered = _split_numbered_slots(text)
    if numbered:
        return [_strip_subanswer_label(x) for x in numbered if _strip_subanswer_label(x)]
    by_semicolon = _split_by_delim(text, r"[;；]")
    if len(by_semicolon) >= 2:
        return [_strip_subanswer_label(x) for x in by_semicolon if _strip_subanswer_label(x)]
    s = _strip_subanswer_label(text)
    return [s] if s else []


def evaluate_fill_blank_answer(model_answer: str, gold_answer: str) -> Dict[str, Any]:
    """填空题主判定：按槽位匹配，输出 slot 级指标。"""
    model_slots, gold_slots, split_mode, parse_conf = _parse_fill_slots_by_gold(model_answer, gold_answer)
    slot_total = len(gold_slots)
    if slot_total == 0:
        return {
            "is_correct": False,
            "strict_correct": False,
            "match_mode": "fill_slot_parse_fail",
            "confidence": 0.0,
            "slot_total": 0,
            "slot_correct": 0,
            "slot_accuracy": 0.0,
            "parse_confidence": 0.0,
        }

    slot_correct = 0
    strict_all = True
    slot_scores: List[float] = []
    unmatched_slots: List[int] = []
    for i, g in enumerate(gold_slots):
        if i >= len(model_slots):
            strict_all = False
            slot_scores.append(0.0)
            unmatched_slots.append(i)
            continue
        ok, strict_ok, _mode, _conf = _evaluate_basic_match(model_slots[i], g, "填空题")
        if ok:
            slot_correct += 1
            slot_scores.append(1.0)
        else:
            strict_all = False
            slot_scores.append(0.0)
            unmatched_slots.append(i)
        if not strict_ok:
            strict_all = False

    slot_acc = slot_correct / slot_total
    is_correct = slot_acc >= 1.0 and len(model_slots) == slot_total
    strict_correct = is_correct and strict_all
    # 置信度反映“解析稳定性 × 槽位正确比例”，避免错误答案出现高置信
    confidence = parse_conf * slot_acc

    return {
        "is_correct": is_correct,
        "strict_correct": strict_correct,
        "match_mode": f"fill_slots:{split_mode}",
        "confidence": round(confidence, 4),
        "slot_total": slot_total,
        "slot_correct": slot_correct,
        "slot_accuracy": round(slot_acc, 4),
        "parse_confidence": round(parse_conf, 4),
        "rule_score": round(slot_acc, 4),
        "slot_scores": slot_scores,
        "unmatched_slots": unmatched_slots,
    }


def evaluate_essay_answer(model_answer: str, gold_answer: str) -> Dict[str, Any]:
    """
    解答题主判定：支持多小问部分得分。
    返回字典含 is_correct / strict_correct / confidence / essay_part_*。
    """
    gold_parts = _split_essay_parts(gold_answer)
    model_parts = _split_essay_parts(model_answer)

    if len(gold_parts) >= 2:
        if len(model_parts) == 1 and re.search(r"(?:\(|（)\s*(?:\d+|[ivxIVX]+)\s*(?:\)|）)", model_parts[0]):
            model_parts = _split_essay_parts(model_parts[0])

        part_total = len(gold_parts)
        part_answered = min(len(model_parts), part_total)

        part_correct = 0
        strict_flags: List[bool] = []
        for i in range(part_answered):
            ok, strict_ok, _m, _c = _evaluate_basic_match(model_parts[i].strip(), gold_parts[i].strip(), "填空题")
            if ok:
                part_correct += 1
            strict_flags.append(strict_ok)

        partial = part_correct / part_total if part_total > 0 else 0.0
        is_complete = len(model_parts) == part_total
        is_correct = is_complete and part_correct == part_total
        strict_correct = is_correct and all(strict_flags) and len(strict_flags) == part_total
        match_mode = "multipart_structured" if is_complete else "multipart_partial"
        confidence = partial if is_complete else partial * 0.8
        return {
            "is_correct": is_correct,
            "strict_correct": strict_correct,
            "match_mode": match_mode,
            "confidence": round(confidence, 4),
            "essay_part_total": part_total,
            "essay_part_answered": part_answered,
            "essay_part_correct": part_correct,
            "essay_partial_score": round(partial, 4),
        }

    ok, strict_ok, mode, conf = _evaluate_basic_match(model_answer, gold_answer, "解答题")
    return {
        "is_correct": ok,
        "strict_correct": strict_ok,
        "match_mode": mode,
        "confidence": conf,
        "essay_part_total": 1,
        "essay_part_answered": 1 if model_answer else 0,
        "essay_part_correct": 1 if ok else 0,
        "essay_partial_score": 1.0 if ok else 0.0,
    }


def evaluate_answer_match(model_answer: str, gold_answer: str, qtype: str) -> Tuple[bool, bool, str, float]:
    """综合判定答案是否正确，并返回判定模式与置信度。"""
    if qtype == "解答题":
        d = evaluate_essay_answer(model_answer, gold_answer)
        return bool(d["is_correct"]), bool(d["strict_correct"]), str(d["match_mode"]), float(d["confidence"])

    return _evaluate_basic_match(model_answer, gold_answer, qtype)


# ── LLM-Judge 推理质量评分 ─────────────────────────────────────────

def _extract_first_json_object(text: str) -> Optional[str]:
    """从文本中提取首个 JSON 对象字符串。"""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _clamp_judge_score(x: float) -> float:
    return max(1.0, min(5.0, x))


def compute_weighted_judge_score(scores: Dict[str, float], weights: Dict[str, float]) -> float:
    """按权重计算综合评分（1-5）。仅使用存在的维度并重归一。"""
    num = 0.0
    den = 0.0
    for k, w in weights.items():
        if k in scores:
            num += _clamp_judge_score(scores[k]) * w
            den += w
    if den <= 0:
        return -1.0
    return round(num / den, 2)


def parse_judge_scores(judge_response: str) -> Dict[str, float]:
    """从 Judge 输出解析评分，优先 JSON，失败则回退行文本。"""
    keys = ("答案正确性", "推理完整性", "表述规范性", "子问覆盖率", "子问正确率", "综合评分")
    scores: Dict[str, float] = {}

    json_block = _extract_first_json_object(judge_response)
    if json_block:
        try:
            obj = json.loads(json_block)
            if isinstance(obj, dict):
                for key in keys:
                    v = obj.get(key)
                    if isinstance(v, (int, float)):
                        scores[key] = float(v)
        except json.JSONDecodeError:
            pass

    if scores:
        return scores

    # 回退：兼容旧格式 "键: 分数"
    for key in keys:
        m = re.search(rf"{key}[：:]\s*(\d(?:\.\d+)?)", judge_response)
        if m:
            scores[key] = float(m.group(1))
    return scores


def normalize_judge_1_to_5(score: float) -> float:
    """将 1-5 分线性映射到 0-1。"""
    return max(0.0, min(1.0, (score - 1.0) / 4.0))


def judge_reasoning(
    question: str,
    gold_answer: str,
    gold_solve: str,
    model_response: str,
    api_base: str,
    api_key: str,
    judge_model: str,
    judge_max_chars: int = 12000,
    timeout: int = 120,
) -> Dict[str, float]:
    """调用 LLM-judge 对解答题的推理过程评分。"""
    cleaned_response = _prepare_judge_model_response(
        model_response,
        qtype="解答题",
        max_chars=judge_max_chars,
    )
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=question,
        gold_answer=gold_answer,
        gold_solve=gold_solve,
        model_response=cleaned_response,
    )

    def _call_with_structured_retry() -> str:
        try:
            resp_text, _ = call_llm(
                api_base=api_base,
                api_key=api_key,
                model=judge_model,
                system_prompt="你是一位严格公正的数学阅卷专家。",
                user_prompt=prompt,
                temperature=0.0,
                max_tokens=512,
                timeout=timeout,
                response_format={"type": "json_object"},
            )
            return resp_text
        except Exception:
            # 兼容不支持 response_format 的 OpenAI 兼容网关
            resp_text, _ = call_llm(
                api_base=api_base,
                api_key=api_key,
                model=judge_model,
                system_prompt="你是一位严格公正的数学阅卷专家。",
                user_prompt=prompt,
                temperature=0.0,
                max_tokens=512,
                timeout=timeout,
            )
            return resp_text

    try:
        resp_text = _call_with_structured_retry()
        scores = parse_judge_scores(resp_text)
        # 综合评分由系统按权重计算，避免 Judge 自带综合分不可控
        weighted = compute_weighted_judge_score(scores, ESSAY_JUDGE_WEIGHTS)
        if weighted > 0:
            scores["综合评分"] = weighted
        return scores
    except Exception as e:
        return {"error": str(e)}


def judge_fill_blank(
    question: str,
    gold_answer: str,
    model_answer: str,
    model_response: str,
    api_base: str,
    api_key: str,
    judge_model: str,
    judge_max_chars: int = 12000,
    timeout: int = 120,
) -> Dict[str, float]:
    """填空题辅助 Judge：只做辅助信号，不覆盖主判定。"""
    compact_response = _prepare_judge_model_response(
        model_response,
        qtype="填空题",
        max_chars=judge_max_chars,
    )
    prompt = (
        "你是一位数学阅卷专家，请对填空题作答进行辅助评分（仅作参考）。\n\n"
        f"【题目】\n{question}\n\n"
        f"【标准答案】\n{gold_answer}\n\n"
        f"【模型提取答案】\n{model_answer}\n\n"
        f"【模型完整回答】\n{compact_response}\n\n"
        "请重点判断：若为多空填空，模型是否与标准答案逐空对应。\n"
        "输出格式（严格遵守）：\n"
        "答案正确性: <1-5>\n"
        "推理完整性: <1-5>\n"
        "表述规范性: <1-5>\n"
        "综合评分: <1-5>\n"
        "评语: <简要评语>"
    )

    def _call_with_structured_retry() -> str:
        try:
            resp_text, _ = call_llm(
                api_base=api_base,
                api_key=api_key,
                model=judge_model,
                system_prompt="你是一位严格公正的数学阅卷专家。",
                user_prompt=prompt,
                temperature=0.0,
                max_tokens=512,
                timeout=timeout,
                response_format={"type": "json_object"},
            )
            return resp_text
        except Exception:
            resp_text, _ = call_llm(
                api_base=api_base,
                api_key=api_key,
                model=judge_model,
                system_prompt="你是一位严格公正的数学阅卷专家。",
                user_prompt=prompt,
                temperature=0.0,
                max_tokens=512,
                timeout=timeout,
            )
            return resp_text

    try:
        resp_text = _call_with_structured_retry()
        return parse_judge_scores(resp_text)
    except Exception as e:
        return {"error": str(e)}


# ── 单题评测 ────────────────────────────────────────────────────────

def evaluate_one(
    q: Question,
    api_base: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
    rag_client: Optional[MathLightRAGClient] = None,
) -> EvalResult:
    """对单道题执行推理 + 判定。"""
    result = EvalResult(
        qid=q.qid,
        stage=q.stage,
        qtype=q.qtype,
        question=q.question,
        gold_answer=q.gold_answer,
    )

    t0 = time.time()
    try:
        if rag_client is not None:
            resp_text, tokens = rag_client.query(q.question, qtype=q.qtype)
        else:
            template = PROMPT_TEMPLATES.get(q.qtype, PROMPT_TEMPLATES["解答题"])
            user_prompt = template.format(question=q.question)
            resp_text, tokens = call_llm(
                api_base=api_base,
                api_key=api_key,
                model=model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )
        result.model_raw_response = resp_text
        result.response_tokens = tokens
    except Exception as e:
        result.error = str(e)
        # #region agent log
        _debug_log(
            "H4",
            "eval_pipeline.py:evaluate_one:infer_error",
            "single question inference failed",
            {
                "qid": q.qid,
                "stage": q.stage,
                "qtype": q.qtype,
                "uses_rag_client": bool(rag_client is not None),
                "error_type": type(e).__name__,
                "error": str(e),
            },
        )
        # #endregion
        result.latency_ms = (time.time() - t0) * 1000
        return result

    result.latency_ms = (time.time() - t0) * 1000

    cleaned_resp = sanitize_response_for_extraction(resp_text)
    extracted, success = extract_answer_from_response(cleaned_resp, q.qtype)
    result.model_extracted_answer = extracted
    result.extract_success = success

    if success:
        if q.qtype == "填空题":
            fill_eval = evaluate_fill_blank_answer(extracted, q.gold_answer)
            result.is_correct = bool(fill_eval["is_correct"])
            result.strict_correct = bool(fill_eval["strict_correct"])
            result.match_mode = str(fill_eval["match_mode"])
            result.confidence = float(fill_eval["confidence"])
            result.slot_total = int(fill_eval["slot_total"])
            result.slot_correct = int(fill_eval["slot_correct"])
            result.slot_accuracy = float(fill_eval["slot_accuracy"])
            result.parse_confidence = float(fill_eval["parse_confidence"])
            result.fill_rule_score = float(fill_eval.get("rule_score", result.slot_accuracy))
            # 先以规则分作为最终分，若后续触发 Judge 再做融合
            result.fill_final_score = result.fill_rule_score
            result.answer_bleu4 = round(compute_bleu(extracted, q.gold_answer, max_n=4), 4)
            result.answer_bleu2 = round(compute_bleu2(extracted, q.gold_answer), 4)  # 兼容保留
            result.answer_rouge_1 = round(compute_rouge_n_f1(extracted, q.gold_answer, n=1), 4)
            result.answer_rouge_2 = round(compute_rouge_n_f1(extracted, q.gold_answer, n=2), 4)
            result.answer_rouge_l = round(compute_rouge_l_f1(extracted, q.gold_answer), 4)
        else:
            if q.qtype == "解答题":
                essay_eval = evaluate_essay_answer(extracted, q.gold_answer)
                result.is_correct = bool(essay_eval["is_correct"])
                result.strict_correct = bool(essay_eval["strict_correct"])
                result.match_mode = str(essay_eval["match_mode"])
                result.confidence = float(essay_eval["confidence"])
                result.essay_part_total = int(essay_eval["essay_part_total"])
                result.essay_part_answered = int(essay_eval["essay_part_answered"])
                result.essay_part_correct = int(essay_eval["essay_part_correct"])
                result.essay_partial_score = float(essay_eval["essay_partial_score"])
                result.answer_bleu4 = round(compute_bleu(extracted, q.gold_answer, max_n=4), 4)
                result.answer_bleu2 = round(compute_bleu2(extracted, q.gold_answer), 4)  # 兼容保留
                result.answer_rouge_1 = round(compute_rouge_n_f1(extracted, q.gold_answer, n=1), 4)
                result.answer_rouge_2 = round(compute_rouge_n_f1(extracted, q.gold_answer, n=2), 4)
                result.answer_rouge_l = round(compute_rouge_l_f1(extracted, q.gold_answer), 4)
            else:
                is_correct, strict_correct, match_mode, confidence = evaluate_answer_match(
                    extracted, q.gold_answer, q.qtype
                )
                result.is_correct = is_correct
                result.strict_correct = strict_correct
                result.match_mode = match_mode
                result.confidence = confidence

    return result


# ── 指标计算 ────────────────────────────────────────────────────────

@dataclass
class MetricBucket:
    total: int = 0
    correct: int = 0
    strict_correct: int = 0
    extract_success: int = 0
    high_conf_total: int = 0
    high_conf_correct: int = 0
    error_count: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    total_confidence: float = 0.0
    reasoning_scores: List[float] = field(default_factory=list)
    fill_slot_total: int = 0
    fill_slot_correct: int = 0
    fill_parse_conf_sum: float = 0.0
    fill_parse_conf_count: int = 0
    blank_judge_scores: List[float] = field(default_factory=list)
    blank_judge_norm_scores: List[float] = field(default_factory=list)
    fill_rule_scores: List[float] = field(default_factory=list)
    fill_final_scores: List[float] = field(default_factory=list)
    answer_bleu4_scores: List[float] = field(default_factory=list)
    answer_bleu2_scores: List[float] = field(default_factory=list)  # 兼容旧字段
    answer_rouge_1_scores: List[float] = field(default_factory=list)
    answer_rouge_2_scores: List[float] = field(default_factory=list)
    answer_rouge_l_scores: List[float] = field(default_factory=list)
    essay_judge_answer_correctness_scores: List[float] = field(default_factory=list)
    essay_judge_reasoning_completeness_scores: List[float] = field(default_factory=list)
    essay_judge_expression_norm_scores: List[float] = field(default_factory=list)
    essay_partial_scores: List[float] = field(default_factory=list)
    essay_part_total: int = 0
    essay_part_answered: int = 0
    essay_part_correct: int = 0
    essay_judge_subq_coverage_scores: List[float] = field(default_factory=list)
    essay_judge_subq_accuracy_scores: List[float] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

    @property
    def extract_rate(self) -> float:
        return self.extract_success / self.total if self.total > 0 else 0.0

    @property
    def strict_accuracy(self) -> float:
        return self.strict_correct / self.total if self.total > 0 else 0.0

    @property
    def high_conf_coverage(self) -> float:
        return self.high_conf_total / self.total if self.total > 0 else 0.0

    @property
    def high_conf_accuracy(self) -> float:
        return self.high_conf_correct / self.high_conf_total if self.high_conf_total > 0 else 0.0

    @property
    def error_rate(self) -> float:
        return self.error_count / self.total if self.total > 0 else 0.0

    @property
    def avg_tokens(self) -> float:
        return self.total_tokens / self.total if self.total > 0 else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total if self.total > 0 else 0.0

    @property
    def avg_model_latency_ms(self) -> float:
        """评测模型单题推理平均时长（不含 Judge）。"""
        return self.avg_latency_ms

    @property
    def avg_reasoning_score(self) -> float:
        return sum(self.reasoning_scores) / len(self.reasoning_scores) if self.reasoning_scores else -1.0

    @property
    def avg_confidence(self) -> float:
        return self.total_confidence / self.extract_success if self.extract_success > 0 else 0.0

    @property
    def fill_slot_accuracy(self) -> float:
        return self.fill_slot_correct / self.fill_slot_total if self.fill_slot_total > 0 else 0.0

    @property
    def avg_fill_parse_confidence(self) -> float:
        return self.fill_parse_conf_sum / self.fill_parse_conf_count if self.fill_parse_conf_count > 0 else 0.0

    @property
    def avg_blank_judge_score(self) -> float:
        return sum(self.blank_judge_scores) / len(self.blank_judge_scores) if self.blank_judge_scores else -1.0

    @property
    def avg_blank_judge_score_norm(self) -> float:
        return (
            sum(self.blank_judge_norm_scores) / len(self.blank_judge_norm_scores)
            if self.blank_judge_norm_scores else -1.0
        )

    @property
    def avg_fill_rule_score(self) -> float:
        return sum(self.fill_rule_scores) / len(self.fill_rule_scores) if self.fill_rule_scores else -1.0

    @property
    def avg_fill_final_score(self) -> float:
        return sum(self.fill_final_scores) / len(self.fill_final_scores) if self.fill_final_scores else -1.0

    @property
    def avg_answer_bleu4(self) -> float:
        return sum(self.answer_bleu4_scores) / len(self.answer_bleu4_scores) if self.answer_bleu4_scores else -1.0

    @property
    def avg_answer_bleu2(self) -> float:
        return sum(self.answer_bleu2_scores) / len(self.answer_bleu2_scores) if self.answer_bleu2_scores else -1.0

    @property
    def avg_answer_rouge_1(self) -> float:
        return (
            sum(self.answer_rouge_1_scores) / len(self.answer_rouge_1_scores)
            if self.answer_rouge_1_scores else -1.0
        )

    @property
    def avg_answer_rouge_2(self) -> float:
        return (
            sum(self.answer_rouge_2_scores) / len(self.answer_rouge_2_scores)
            if self.answer_rouge_2_scores else -1.0
        )

    @property
    def avg_answer_rouge_l(self) -> float:
        return (
            sum(self.answer_rouge_l_scores) / len(self.answer_rouge_l_scores)
            if self.answer_rouge_l_scores else -1.0
        )

    @property
    def avg_essay_judge_answer_correctness(self) -> float:
        return (
            sum(self.essay_judge_answer_correctness_scores) / len(self.essay_judge_answer_correctness_scores)
            if self.essay_judge_answer_correctness_scores else -1.0
        )

    @property
    def avg_essay_judge_reasoning_completeness(self) -> float:
        return (
            sum(self.essay_judge_reasoning_completeness_scores) / len(self.essay_judge_reasoning_completeness_scores)
            if self.essay_judge_reasoning_completeness_scores else -1.0
        )

    @property
    def avg_essay_judge_expression_norm(self) -> float:
        return (
            sum(self.essay_judge_expression_norm_scores) / len(self.essay_judge_expression_norm_scores)
            if self.essay_judge_expression_norm_scores else -1.0
        )

    @property
    def avg_essay_partial_score(self) -> float:
        return sum(self.essay_partial_scores) / len(self.essay_partial_scores) if self.essay_partial_scores else -1.0

    @property
    def essay_part_coverage(self) -> float:
        return self.essay_part_answered / self.essay_part_total if self.essay_part_total > 0 else 0.0

    @property
    def essay_part_accuracy(self) -> float:
        return self.essay_part_correct / self.essay_part_total if self.essay_part_total > 0 else 0.0

    @property
    def avg_essay_judge_subq_coverage(self) -> float:
        return (
            sum(self.essay_judge_subq_coverage_scores) / len(self.essay_judge_subq_coverage_scores)
            if self.essay_judge_subq_coverage_scores else -1.0
        )

    @property
    def avg_essay_judge_subq_accuracy(self) -> float:
        return (
            sum(self.essay_judge_subq_accuracy_scores) / len(self.essay_judge_subq_accuracy_scores)
            if self.essay_judge_subq_accuracy_scores else -1.0
        )

    @staticmethod
    def _wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
        if n <= 0:
            return 0.0, 0.0
        p = k / n
        denom = 1.0 + (z * z / n)
        center = (p + z * z / (2 * n)) / denom
        margin = (z / denom) * math.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n)))
        low = max(0.0, center - margin)
        high = min(1.0, center + margin)
        return low, high

    def to_dict(self) -> Dict[str, Any]:
        acc_low, acc_high = self._wilson_interval(self.correct, self.total)
        strict_low, strict_high = self._wilson_interval(self.strict_correct, self.total)
        d: Dict[str, Any] = {
            "total": self.total,
            "correct": self.correct,
            "accuracy": round(self.accuracy, 4),
            "strict_correct": self.strict_correct,
            "strict_accuracy": round(self.strict_accuracy, 4),
            "accuracy_ci95": [round(acc_low, 4), round(acc_high, 4)],
            "strict_accuracy_ci95": [round(strict_low, 4), round(strict_high, 4)],
            "extract_success": self.extract_success,
            "extract_rate": round(self.extract_rate, 4),
            "high_conf_total": self.high_conf_total,
            "high_conf_correct": self.high_conf_correct,
            "high_conf_coverage": round(self.high_conf_coverage, 4),
            "high_conf_accuracy": round(self.high_conf_accuracy, 4),
            "avg_confidence": round(self.avg_confidence, 4),
            "error_count": self.error_count,
            "avg_tokens": round(self.avg_tokens, 1),
            "avg_latency_ms": round(self.avg_latency_ms, 1),
            "avg_model_latency_ms": round(self.avg_model_latency_ms, 1),
        }
        if self.reasoning_scores:
            d["avg_reasoning_score"] = round(self.avg_reasoning_score, 2)
        if self.fill_slot_total > 0:
            d["fill_slot_total"] = self.fill_slot_total
            d["fill_slot_correct"] = self.fill_slot_correct
            d["fill_slot_accuracy"] = round(self.fill_slot_accuracy, 4)
        if self.fill_parse_conf_count > 0:
            d["avg_fill_parse_confidence"] = round(self.avg_fill_parse_confidence, 4)
        if self.blank_judge_scores:
            d["avg_blank_judge_score"] = round(self.avg_blank_judge_score, 2)
            d["blank_judge_count"] = len(self.blank_judge_scores)
        if self.blank_judge_norm_scores:
            d["avg_blank_judge_score_norm"] = round(self.avg_blank_judge_score_norm, 4)
        if self.fill_rule_scores:
            d["avg_fill_rule_score"] = round(self.avg_fill_rule_score, 4)
        if self.fill_final_scores:
            d["avg_fill_final_score"] = round(self.avg_fill_final_score, 4)
        if self.answer_bleu4_scores:
            d["avg_answer_bleu4"] = round(self.avg_answer_bleu4, 4)
        if self.answer_bleu2_scores:
            d["avg_answer_bleu2"] = round(self.avg_answer_bleu2, 4)  # 兼容保留
        if self.answer_rouge_1_scores:
            d["avg_answer_rouge_1"] = round(self.avg_answer_rouge_1, 4)
        if self.answer_rouge_2_scores:
            d["avg_answer_rouge_2"] = round(self.avg_answer_rouge_2, 4)
        if self.answer_rouge_l_scores:
            d["avg_answer_rouge_l"] = round(self.avg_answer_rouge_l, 4)
        if self.essay_judge_answer_correctness_scores:
            d["avg_essay_judge_answer_correctness"] = round(self.avg_essay_judge_answer_correctness, 2)
        if self.essay_judge_reasoning_completeness_scores:
            d["avg_essay_judge_reasoning_completeness"] = round(self.avg_essay_judge_reasoning_completeness, 2)
        if self.essay_judge_expression_norm_scores:
            d["avg_essay_judge_expression_norm"] = round(self.avg_essay_judge_expression_norm, 2)
        if self.essay_partial_scores:
            d["avg_essay_partial_score"] = round(self.avg_essay_partial_score, 4)
        if self.essay_part_total > 0:
            d["essay_part_total"] = self.essay_part_total
            d["essay_part_answered"] = self.essay_part_answered
            d["essay_part_correct"] = self.essay_part_correct
            d["essay_part_coverage"] = round(self.essay_part_coverage, 4)
            d["essay_part_accuracy"] = round(self.essay_part_accuracy, 4)
        if self.essay_judge_subq_coverage_scores:
            d["avg_essay_judge_subq_coverage"] = round(self.avg_essay_judge_subq_coverage, 4)
        if self.essay_judge_subq_accuracy_scores:
            d["avg_essay_judge_subq_accuracy"] = round(self.avg_essay_judge_subq_accuracy, 4)
        return d

    def update(self, r: EvalResult) -> None:
        self.total += 1
        if r.is_correct:
            self.correct += 1
        if r.strict_correct:
            self.strict_correct += 1
        if r.extract_success:
            self.extract_success += 1
            self.total_confidence += r.confidence
            if r.confidence >= 0.9:
                self.high_conf_total += 1
                if r.is_correct:
                    self.high_conf_correct += 1
        if r.error:
            self.error_count += 1
        self.total_tokens += r.response_tokens
        self.total_latency_ms += r.latency_ms
        if r.reasoning_score >= 0:
            self.reasoning_scores.append(r.reasoning_score)
        if r.qtype == "填空题":
            if r.slot_total > 0:
                self.fill_slot_total += r.slot_total
                self.fill_slot_correct += r.slot_correct
            if r.parse_confidence > 0:
                self.fill_parse_conf_sum += r.parse_confidence
                self.fill_parse_conf_count += 1
            if r.blank_judge_score >= 0:
                self.blank_judge_scores.append(r.blank_judge_score)
            if r.blank_judge_score_norm >= 0:
                self.blank_judge_norm_scores.append(r.blank_judge_score_norm)
            if r.fill_rule_score >= 0:
                self.fill_rule_scores.append(r.fill_rule_score)
            if r.fill_final_score >= 0:
                self.fill_final_scores.append(r.fill_final_score)
        if r.answer_bleu4 >= 0:
            self.answer_bleu4_scores.append(r.answer_bleu4)
        if r.answer_bleu2 >= 0:
            self.answer_bleu2_scores.append(r.answer_bleu2)  # 兼容保留
        if r.answer_rouge_1 >= 0:
            self.answer_rouge_1_scores.append(r.answer_rouge_1)
        if r.answer_rouge_2 >= 0:
            self.answer_rouge_2_scores.append(r.answer_rouge_2)
        if r.answer_rouge_l >= 0:
            self.answer_rouge_l_scores.append(r.answer_rouge_l)
        if r.essay_judge_answer_correctness >= 0:
            self.essay_judge_answer_correctness_scores.append(r.essay_judge_answer_correctness)
        if r.essay_judge_reasoning_completeness >= 0:
            self.essay_judge_reasoning_completeness_scores.append(r.essay_judge_reasoning_completeness)
        if r.essay_judge_expression_norm >= 0:
            self.essay_judge_expression_norm_scores.append(r.essay_judge_expression_norm)
        if r.qtype == "解答题":
            if r.essay_partial_score >= 0:
                self.essay_partial_scores.append(r.essay_partial_score)
            if r.essay_part_total > 0:
                self.essay_part_total += r.essay_part_total
                self.essay_part_answered += r.essay_part_answered
                self.essay_part_correct += r.essay_part_correct
            if r.essay_judge_subq_coverage >= 0:
                self.essay_judge_subq_coverage_scores.append(r.essay_judge_subq_coverage)
            if r.essay_judge_subq_accuracy >= 0:
                self.essay_judge_subq_accuracy_scores.append(r.essay_judge_subq_accuracy)


def compute_metrics(results: List[EvalResult]) -> Dict[str, Any]:
    """计算多维度评测指标。"""
    overall = MetricBucket()
    by_stage: Dict[str, MetricBucket] = defaultdict(MetricBucket)
    by_type: Dict[str, MetricBucket] = defaultdict(MetricBucket)
    by_stage_type: Dict[str, MetricBucket] = defaultdict(MetricBucket)

    for r in results:
        overall.update(r)
        by_stage[r.stage].update(r)
        by_type[r.qtype].update(r)
        by_stage_type[f"{r.stage}-{r.qtype}"].update(r)

    return {
        "overall": overall.to_dict(),
        "by_stage": {k: v.to_dict() for k, v in sorted(by_stage.items())},
        "by_type": {k: v.to_dict() for k, v in sorted(by_type.items())},
        "by_stage_type": {k: v.to_dict() for k, v in sorted(by_stage_type.items())},
    }


# ── 统计过滤（仅影响 metrics/report，不影响明细落盘）────────────────────────

_STATS_ERROR_TYPE_ALIASES: Dict[str, str] = {
    "empty": "empty_response",
    "empty_response": "empty_response",
    "timeout": "timeout",
    "network": "network",
    "connection": "network",
    "rate_limit": "rate_limit",
    "ratelimit": "rate_limit",
    "api_error": "api_error",
    "error_field": "error_field",
    "extract_fail": "extract_fail",
}


def _normalize_stats_error_types(raw: str) -> Set[str]:
    text = (raw or "").strip().lower()
    if not text or text == "all":
        return {"all"}
    out: Set[str] = set()
    for token in re.split(r"[,，\s]+", text):
        t = token.strip().lower()
        if not t:
            continue
        out.add(_STATS_ERROR_TYPE_ALIASES.get(t, t))
    return out or {"all"}


def _detect_result_error_types(r: EvalResult) -> Set[str]:
    types: Set[str] = set()
    err = (r.error or "").strip()
    err_lower = err.lower()
    raw_resp = (r.model_raw_response or "").strip()

    if not raw_resp:
        types.add("empty_response")
    if err:
        types.add("error_field")
    if not r.extract_success:
        types.add("extract_fail")

    if (
        "timeout" in err_lower
        or "timed out" in err_lower
        or "apitimeouterror" in err_lower
        or "timeouterror" in err_lower
    ):
        types.add("timeout")
    if (
        "connection" in err_lower
        or "connect" in err_lower
        or "refused" in err_lower
        or "unreachable" in err_lower
        or "max retries exceeded" in err_lower
    ):
        types.add("network")
    if "rate limit" in err_lower or "ratelimit" in err_lower or "429" in err_lower:
        types.add("rate_limit")
    if "api" in err_lower or "invalid response" in err_lower:
        types.add("api_error")
    return types


def _filter_results_for_statistics(
    results: List[EvalResult],
    *,
    enable_filter: bool,
    filter_error_types: str,
) -> Tuple[List[EvalResult], Dict[str, Any]]:
    selected_types = _normalize_stats_error_types(filter_error_types)
    by_type_counts: Counter[str] = Counter()
    filtered_qids: List[str] = []

    if not enable_filter:
        return results, {
            "enabled": False,
            "types": sorted(selected_types),
            "raw_total": len(results),
            "effective_total": len(results),
            "filtered_total": 0,
            "filtered_by_type": {},
            "filtered_qids": [],
        }

    kept: List[EvalResult] = []
    for r in results:
        err_types = _detect_result_error_types(r)
        should_filter = False
        if "all" in selected_types:
            should_filter = bool(err_types)
        else:
            should_filter = bool(err_types & selected_types)
        if should_filter:
            filtered_qids.append(r.qid)
            for t in sorted(err_types):
                by_type_counts[t] += 1
            continue
        kept.append(r)

    return kept, {
        "enabled": True,
        "types": sorted(selected_types),
        "raw_total": len(results),
        "effective_total": len(kept),
        "filtered_total": len(results) - len(kept),
        "filtered_by_type": dict(sorted(by_type_counts.items())),
        "filtered_qids": filtered_qids,
    }


# ── 报告生成 ────────────────────────────────────────────────────────

def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _fmt_judge_5(x: float) -> str:
    return f"{x:.2f}/5" if x >= 0 else "-"


def generate_markdown_report(
    metrics: Dict[str, Any],
    model_name: str,
    dataset_path: str,
    total_time_sec: float,
    stats_filter_meta: Optional[Dict[str, Any]] = None,
) -> str:
    """生成可读的 Markdown 评测报告。"""
    lines: List[str] = []
    lines.append("# 大模型数学推理能力评测报告\n")
    lines.append(f"- **评测模型**: {model_name}")
    lines.append(f"- **数据集**: {dataset_path}")
    lines.append(f"- **总题数**: {metrics['overall']['total']}")
    lines.append(f"- **总用时**: {total_time_sec:.1f}s")
    if stats_filter_meta and stats_filter_meta.get("enabled"):
        lines.append(
            "- **统计过滤**: 开启 "
            f"(raw={stats_filter_meta.get('raw_total', 0)}, "
            f"filtered={stats_filter_meta.get('filtered_total', 0)}, "
            f"effective={stats_filter_meta.get('effective_total', 0)})"
        )
        lines.append(
            f"- **过滤类型**: {', '.join(stats_filter_meta.get('types', [])) or 'all'}"
        )
    lines.append("")

    ov = metrics["overall"]
    lines.append("## 1. 总体指标\n")
    lines.append(f"| 指标 | 值 |")
    lines.append(f"|------|------|")
    lines.append(f"| 总体准确率 | **{_pct(ov['accuracy'])}** ({ov['correct']}/{ov['total']}) |")
    lines.append(f"| 严格准确率 | **{_pct(ov['strict_accuracy'])}** ({ov['strict_correct']}/{ov['total']}) |")
    lines.append(
        f"| 总体准确率95%置信区间 | [{_pct(ov['accuracy_ci95'][0])}, {_pct(ov['accuracy_ci95'][1])}] |"
    )
    lines.append(
        f"| 严格准确率95%置信区间 | [{_pct(ov['strict_accuracy_ci95'][0])}, {_pct(ov['strict_accuracy_ci95'][1])}] |"
    )
    lines.append(f"| 答案提取成功率 | {_pct(ov['extract_rate'])} |")
    lines.append(f"| 高置信覆盖率 | {_pct(ov['high_conf_coverage'])} |")
    lines.append(f"| 高置信准确率 | {_pct(ov['high_conf_accuracy'])} |")
    lines.append(f"| 平均判定置信度 | {ov['avg_confidence']:.3f} |")
    lines.append(f"| API 调用错误率 | {_pct(ov.get('error_count', 0) / max(ov['total'], 1))} |")
    lines.append(f"| 平均输出 Token 数 | {ov['avg_tokens']:.1f} |")
    if "avg_model_latency_ms" in ov:
        lines.append(f"| 模型单题平均推理时长 | {ov['avg_model_latency_ms']:.0f}ms |")
    lines.append(f"| 平均响应延迟 | {ov['avg_latency_ms']:.0f}ms |")
    if "avg_reasoning_score" in ov:
        lines.append(f"| 平均推理质量评分 | {ov['avg_reasoning_score']:.2f}/5 |")
    if "avg_answer_bleu4" in ov:
        lines.append(f"| 平均 BLEU-4（辅助） | {ov['avg_answer_bleu4']:.3f} |")
    if "avg_answer_bleu2" in ov:
        lines.append(f"| 平均 BLEU-2（辅助） | {ov['avg_answer_bleu2']:.3f} |")
    if "avg_answer_rouge_1" in ov:
        lines.append(f"| 平均 ROUGE-1（辅助） | {ov['avg_answer_rouge_1']:.3f} |")
    if "avg_answer_rouge_2" in ov:
        lines.append(f"| 平均 ROUGE-2（辅助） | {ov['avg_answer_rouge_2']:.3f} |")
    if "avg_answer_rouge_l" in ov:
        lines.append(f"| 平均 ROUGE-L（辅助） | {ov['avg_answer_rouge_l']:.3f} |")
    lines.append("")

    lines.append("## 2. 按学段分析\n")
    lines.append("| 学段 | 题数 | 准确率 | 严格准确率 | 提取率 |")
    lines.append("|------|------|--------|------------|--------|")
    for stage_order in ["小学", "初中", "高中"]:
        if stage_order in metrics["by_stage"]:
            s = metrics["by_stage"][stage_order]
            lines.append(
                f"| {stage_order} | {s['total']} | **{_pct(s['accuracy'])}** "
                f"| {_pct(s['strict_accuracy'])} | {_pct(s['extract_rate'])} |"
            )
    lines.append("")

    lines.append("## 3. 按题型分析\n")
    lines.append("| 题型 | 题数 | 准确率 | 严格准确率 | 提取率 |")
    lines.append("|------|------|--------|------------|--------|")
    for t in ["单选题", "填空题", "解答题"]:
        if t in metrics["by_type"]:
            s = metrics["by_type"][t]
            lines.append(
                f"| {t} | {s['total']} | **{_pct(s['accuracy'])}** "
                f"| {_pct(s['strict_accuracy'])} | {_pct(s['extract_rate'])} |"
            )
    lines.append("")

    fill_type = metrics["by_type"].get("填空题", {})
    if "fill_slot_total" in fill_type:
        lines.append("### 3.1 填空题槽位主指标（客观判定）\n")
        lines.append("| 指标 | 值 |")
        lines.append("|------|----|")
        lines.append(
            f"| 槽位准确率（slot_accuracy） | **{_pct(fill_type['fill_slot_accuracy'])}** "
            f"({fill_type['fill_slot_correct']}/{fill_type['fill_slot_total']}) |"
        )
        if "avg_fill_rule_score" in fill_type:
            lines.append(f"| 平均规则分（0-1） | {fill_type['avg_fill_rule_score']:.3f} |")
        if "avg_fill_final_score" in fill_type:
            lines.append(f"| 平均最终分（0-1） | {fill_type['avg_fill_final_score']:.3f} |")
        if "avg_fill_parse_confidence" in fill_type:
            lines.append(f"| 平均解析置信度 | {fill_type['avg_fill_parse_confidence']:.3f} |")
        if "avg_answer_bleu4" in fill_type:
            lines.append(f"| 平均 BLEU-4（辅助） | {fill_type['avg_answer_bleu4']:.3f} |")
        if "avg_answer_bleu2" in fill_type:
            lines.append(f"| 平均 BLEU-2（辅助） | {fill_type['avg_answer_bleu2']:.3f} |")
        if "avg_answer_rouge_1" in fill_type:
            lines.append(f"| 平均 ROUGE-1（辅助） | {fill_type['avg_answer_rouge_1']:.3f} |")
        if "avg_answer_rouge_2" in fill_type:
            lines.append(f"| 平均 ROUGE-2（辅助） | {fill_type['avg_answer_rouge_2']:.3f} |")
        if "avg_answer_rouge_l" in fill_type:
            lines.append(f"| 平均 ROUGE-L（辅助） | {fill_type['avg_answer_rouge_l']:.3f} |")
        lines.append("")

    if "avg_blank_judge_score" in fill_type:
        lines.append("### 3.2 填空题辅助 Judge（仅参考）\n")
        lines.append("| 指标 | 值 |")
        lines.append("|------|----|")
        lines.append(
            f"| 平均辅助 Judge 分 | {fill_type['avg_blank_judge_score']:.2f}/5 "
            f"(n={fill_type.get('blank_judge_count', 0)}) |"
        )
        if "avg_blank_judge_score_norm" in fill_type:
            lines.append(f"| 平均辅助 Judge 分（0-1） | {fill_type['avg_blank_judge_score_norm']:.3f} |")
        lines.append("")

    essay_type = metrics["by_type"].get("解答题", {})
    if (
        "avg_answer_bleu4" in essay_type
        or "avg_answer_bleu2" in essay_type
        or "avg_answer_rouge_1" in essay_type
        or "avg_answer_rouge_2" in essay_type
        or "avg_answer_rouge_l" in essay_type
    ):
        lines.append("### 3.3 解答题文本相似度（辅助）\n")
        lines.append("| 指标 | 值 |")
        lines.append("|------|----|")
        if "avg_answer_bleu4" in essay_type:
            lines.append(f"| 平均 BLEU-4（辅助） | {essay_type['avg_answer_bleu4']:.3f} |")
        if "avg_answer_bleu2" in essay_type:
            lines.append(f"| 平均 BLEU-2（辅助） | {essay_type['avg_answer_bleu2']:.3f} |")
        if "avg_answer_rouge_1" in essay_type:
            lines.append(f"| 平均 ROUGE-1（辅助） | {essay_type['avg_answer_rouge_1']:.3f} |")
        if "avg_answer_rouge_2" in essay_type:
            lines.append(f"| 平均 ROUGE-2（辅助） | {essay_type['avg_answer_rouge_2']:.3f} |")
        if "avg_answer_rouge_l" in essay_type:
            lines.append(f"| 平均 ROUGE-L（辅助） | {essay_type['avg_answer_rouge_l']:.3f} |")
        lines.append("")

    if "essay_part_total" in essay_type:
        lines.append("### 3.4 解答题分问客观评分（部分分）\n")
        lines.append("| 指标 | 值 |")
        lines.append("|------|----|")
        lines.append(
            f"| 分问正确率（part_accuracy） | {_pct(essay_type['essay_part_accuracy'])} "
            f"({essay_type['essay_part_correct']}/{essay_type['essay_part_total']}) |"
        )
        lines.append(
            f"| 分问覆盖率（part_coverage） | {_pct(essay_type['essay_part_coverage'])} "
            f"({essay_type['essay_part_answered']}/{essay_type['essay_part_total']}) |"
        )
        if "avg_essay_partial_score" in essay_type:
            lines.append(f"| 平均部分分（0-1） | {essay_type['avg_essay_partial_score']:.3f} |")
        lines.append("")

    lines.append("## 4. 学段 × 题型 交叉分析\n")
    lines.append("| 学段-题型 | 题数 | 准确率 | 严格准确率 | 提取率 |")
    lines.append("|-----------|------|--------|------------|--------|")
    cross = metrics["by_stage_type"]
    for stage in ["小学", "初中", "高中"]:
        for t in ["单选题", "填空题", "解答题"]:
            key = f"{stage}-{t}"
            if key in cross:
                s = cross[key]
                lines.append(
                    f"| {key} | {s['total']} | **{_pct(s['accuracy'])}** | {_pct(s['strict_accuracy'])} | {_pct(s['extract_rate'])} |"
                )
    lines.append("")

    if any("avg_reasoning_score" in cross.get(f"{st}-解答题", {}) for st in ["小学", "初中", "高中"]):
        lines.append("## 5. 解答题推理质量评分（LLM-Judge）\n")
        lines.append("| 学段 | 综合评分 | 答案正确性 | 推理完整性 | 表述规范性 | 子问覆盖率 | 子问正确率 |")
        lines.append("|------|----------|------------|------------|------------|------------|------------|")
        for stage in ["小学", "初中", "高中"]:
            key = f"{stage}-解答题"
            if key in cross and "avg_reasoning_score" in cross[key]:
                s = cross[key]
                lines.append(
                    f"| {stage} | {_fmt_judge_5(s['avg_reasoning_score'])} | "
                    f"{_fmt_judge_5(s.get('avg_essay_judge_answer_correctness', -1))} | "
                    f"{_fmt_judge_5(s.get('avg_essay_judge_reasoning_completeness', -1))} | "
                    f"{_fmt_judge_5(s.get('avg_essay_judge_expression_norm', -1))} | "
                    f"{_pct(s.get('avg_essay_judge_subq_coverage', 0.0)) if s.get('avg_essay_judge_subq_coverage', -1) >= 0 else '-'} | "
                    f"{_pct(s.get('avg_essay_judge_subq_accuracy', 0.0)) if s.get('avg_essay_judge_subq_accuracy', -1) >= 0 else '-'} |"
                )
        lines.append("")

    return "\n".join(lines)


# ── 主流程 ──────────────────────────────────────────────────────────

def load_dataset(path: Path) -> List[Question]:
    questions: List[Question] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            questions.append(Question(
                qid=obj.get("qid", ""),
                stage=obj.get("stage", ""),
                qtype=obj.get("type", ""),
                question=obj.get("question", ""),
                gold_answer=obj.get("gold_answer", ""),
                gold_analyse=obj.get("gold_analyse", ""),
                gold_solve=obj.get("gold_solve", ""),
            ))
    return questions


def dump_dataset(path: Path, questions: List[Question]) -> None:
    """将当前题集写出为 JSONL，供子进程按学段隔离评测复用。"""
    with path.open("w", encoding="utf-8") as f:
        for q in questions:
            obj = {
                "qid": q.qid,
                "stage": q.stage,
                "type": q.qtype,
                "question": q.question,
                "gold_answer": q.gold_answer,
                "gold_analyse": q.gold_analyse,
                "gold_solve": q.gold_solve,
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _add_bool_flag(cmd: List[str], flag: str, value: bool) -> None:
    cmd.append(flag if value else f"--no-{flag[2:]}")


def _build_stage_child_signature(
    args: argparse.Namespace,
    stage_dataset_path: Path,
    stage_questions: List[Question],
) -> Dict[str, Any]:
    """
    构建学段子进程的签名（与子进程实际参数保持一致），用于父进程预判是否可复用。
    """
    child_args = SimpleNamespace(**vars(args))
    child_args.max_samples = 0
    child_args.sample_strategy = "head"
    child_args.stage_filter = ""
    child_args.rag_split_by_stage = False
    child_args.rag_stage_isolated_process = False
    return build_run_signature(child_args, stage_dataset_path, stage_questions)


def _can_reuse_completed_stage(
    *,
    stage_output_dir: Path,
    expected_signature: Dict[str, Any],
    stage_qids: Set[str],
) -> Tuple[bool, int]:
    """
    父进程预检查学段是否已完成且与当前任务签名一致。
    仅命中完整结果时才跳过子进程，避免脏/残缺文件误复用。
    """
    state_path = stage_output_dir / "eval_run_meta.json"
    detail_path = stage_output_dir / "eval_details.jsonl"
    if (not state_path.exists()) or (not detail_path.exists()):
        return False, 0

    try:
        state_obj = json.loads(state_path.read_text(encoding="utf-8"))
        if state_obj.get("status") != "completed":
            return False, 0
        if state_obj.get("signature") != expected_signature:
            return False, 0
    except Exception:
        return False, 0

    restored = load_result_file_as_progress(detail_path, stage_qids)
    if len(restored) != len(stage_qids):
        return False, len(restored)
    return True, len(restored)


def run_isolated_stage_evaluation(args: argparse.Namespace, questions: List[Question], output_dir: Path) -> List[EvalResult]:
    """
    按学段启动独立子进程评测，彻底隔离 event-loop 与锁生命周期。
    """
    stage_order = ["小学", "初中", "高中"]
    stages = [s for s in stage_order if any(q.stage == s for q in questions)]
    for q in questions:
        if q.stage not in stages:
            stages.append(q.stage)

    output_dir.mkdir(parents=True, exist_ok=True)
    stage_dataset_dir = output_dir / "_stage_runner_datasets"
    stage_dataset_dir.mkdir(parents=True, exist_ok=True)

    token_map = {"小学": "primary", "初中": "junior", "高中": "senior"}
    script_path = Path(__file__).resolve()
    base_cwd = script_path.parent

    stage_groups = _group_questions_by_stage(questions)
    stage_jobs: List[Tuple[str, Path, List[str], Dict[str, str]]] = []
    reused_stage_count = 0
    reused_question_count = 0
    for stage_name in stages:
        stage_token = token_map.get(stage_name, re.sub(r"\W+", "_", stage_name) or "stage")
        stage_output_dir = output_dir / f"stage_{stage_token}"
        stage_questions = stage_groups.get(stage_name, [])
        if not stage_questions:
            continue
        stage_dataset_path = stage_dataset_dir / f"{stage_token}.jsonl"
        dump_dataset(stage_dataset_path, stage_questions)
        expected_signature = _build_stage_child_signature(args, stage_dataset_path, stage_questions)
        stage_qids = {q.qid for q in stage_questions}
        can_reuse, restored_count = _can_reuse_completed_stage(
            stage_output_dir=stage_output_dir,
            expected_signature=expected_signature,
            stage_qids=stage_qids,
        )
        if can_reuse:
            reused_stage_count += 1
            reused_question_count += restored_count
            print(
                f"[INFO] 学段[{stage_name}] 已命中父进程预检查："
                f"复用已完成结果 {restored_count}/{len(stage_questions)}，跳过子进程"
            )
            continue
        stage_env_overrides = _build_stage_rag_env_overrides(
            stage_name,
            working_dir_template=args.rag_stage_working_dir,
            doc_index_template=args.rag_stage_doc_index,
            qa_index_template=args.rag_stage_qa_index,
        )
        child_env = os.environ.copy()
        child_env.update(stage_env_overrides)
        cmd: List[str] = [
            sys.executable,
            str(script_path),
            "--dataset", str(stage_dataset_path),
            "--output-dir", str(stage_output_dir),
            "--infer-backend", args.infer_backend,
            "--model", args.model,
            "--api-base", args.api_base,
            "--api-key", args.api_key,
            "--concurrency", str(args.concurrency),
            "--temperature", str(args.temperature),
            "--max-tokens", str(args.max_tokens),
            "--timeout", str(args.timeout),
            "--judge-api-base", args.judge_api_base,
            "--judge-api-key", args.judge_api_key,
            "--judge-model", args.judge_model,
            "--judge-sample", str(args.judge_sample),
            "--judge-max-chars", str(args.judge_max_chars),
            "--max-samples", "0",
            "--sample-strategy", "head",
            "--sample-seed", str(args.sample_seed),
            "--log-step", str(args.log_step),
            "--rag-mode", args.rag_mode,
            "--rag-response-type", args.rag_response_type,
            "--rag-client-pool-size", str(args.rag_client_pool_size),
            "--rag-stage-working-dir", args.rag_stage_working_dir,
            "--rag-stage-doc-index", args.rag_stage_doc_index,
            "--rag-stage-qa-index", args.rag_stage_qa_index,
            "--no-rag-split-by-stage",
            "--no-rag-stage-isolated-process",
        ]
        _add_bool_flag(cmd, "--rag-intent-routing", bool(args.rag_intent_routing))
        _add_bool_flag(cmd, "--rag-serialize-queries", bool(args.rag_serialize_queries))
        _add_bool_flag(cmd, "--rag-eval", bool(args.rag_eval))
        _add_bool_flag(cmd, "--show-progress", bool(args.show_progress))
        if args.rag_trace:
            cmd.append("--rag-trace")
        if args.enable_judge:
            cmd.append("--enable-judge")
        print(
            f"[INFO] 学段[{stage_name}] 子进程路由："
            f"working_dir={stage_env_overrides['WORKING_DIR']}, "
            f"doc_index={stage_env_overrides['OPENSEARCH_INDEX_NAME']}, "
            f"qa_index={stage_env_overrides['OPENSEARCH_QA_INDEX_NAME']}"
        )
        # #region agent log
        _debug_log(
            "H1",
            "eval_pipeline.py:run_isolated_stage_evaluation:stage_job",
            "built stage subprocess command",
            {
                "stage": stage_name,
                "stage_question_count": len(stage_questions),
                "stage_dataset_path": str(stage_dataset_path),
                "stage_output_dir": str(stage_output_dir),
                "cmd": cmd,
                "working_dir": stage_env_overrides.get("WORKING_DIR", ""),
                "doc_index": stage_env_overrides.get("OPENSEARCH_INDEX_NAME", ""),
                "qa_index": stage_env_overrides.get("OPENSEARCH_QA_INDEX_NAME", ""),
            },
        )
        # #endregion
        stage_jobs.append((stage_name, stage_output_dir, cmd, child_env))

    stage_failures: Dict[str, str] = {}
    if stage_jobs:
        stage_workers = max(1, min(len(stage_jobs), int(args.stage_workers)))
        print(
            f"[INFO] 学段隔离子进程并行启动：workers={stage_workers}, "
            f"stages={len(stage_jobs)}, reused_stages={reused_stage_count}"
        )
        pending = deque(stage_jobs)
        running: Dict[str, subprocess.Popen] = {}

        def _terminate_running_children() -> None:
            if not running:
                return
            print("[WARN] 收到中断信号，正在终止学段子进程...")
            for stage_name, proc in list(running.items()):
                try:
                    if proc.poll() is None:
                        proc.terminate()
                except Exception:
                    pass
            deadline = time.time() + 8.0
            for stage_name, proc in list(running.items()):
                try:
                    remaining = max(0.0, deadline - time.time())
                    proc.wait(timeout=remaining)
                except Exception:
                    try:
                        if proc.poll() is None:
                            proc.kill()
                    except Exception:
                        pass

        try:
            while pending or running:
                while pending and len(running) < stage_workers:
                    stage_name, stage_output_dir, cmd, child_env = pending.popleft()
                    print(f"[INFO] 提交学段子进程：stage={stage_name}，输出目录={stage_output_dir}")
                    proc = subprocess.Popen(cmd, cwd=str(base_cwd), env=child_env)
                    running[stage_name] = proc

                finished_stages: List[str] = []
                for stage_name, proc in list(running.items()):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    finished_stages.append(stage_name)
                    if rc == 0:
                        print(f"[INFO] 学段子进程完成：stage={stage_name}")
                    else:
                        err = f"subprocess exit code {rc}"
                        stage_failures[stage_name] = err
                        print(f"[ERROR] 学段子进程失败：stage={stage_name}, error={err}", file=sys.stderr)
                        # #region agent log
                        _debug_log(
                            "H1",
                            "eval_pipeline.py:run_isolated_stage_evaluation:stage_failure",
                            "stage subprocess failed",
                            {
                                "stage": stage_name,
                                "error_type": "CalledProcessError",
                                "error": err,
                            },
                        )
                        # #endregion
                for stage_name in finished_stages:
                    running.pop(stage_name, None)

                if not finished_stages:
                    time.sleep(0.2)
        except KeyboardInterrupt:
            _terminate_running_children()
            raise
        finally:
            for stage_name, proc in list(running.items()):
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=3)
                except Exception:
                    try:
                        if proc.poll() is None:
                            proc.kill()
                    except Exception:
                        pass
                running.pop(stage_name, None)
    else:
        print(
            f"[INFO] 学段隔离子进程全部命中预检查复用："
            f"reused_stages={reused_stage_count}, reused_questions={reused_question_count}"
        )

    if stage_failures:
        failed = ", ".join(sorted(stage_failures.keys()))
        raise RuntimeError(f"学段子进程评测失败: {failed}")

    # 汇总各学段 log-step 指标到根输出目录，便于统一查看
    if args.log_step > 0:
        merged_step_log = output_dir / "eval_step_metrics.jsonl"
        try:
            if merged_step_log.exists():
                merged_step_log.unlink()
        except Exception:
            pass
        for stage_name in stages:
            stage_token = token_map.get(stage_name, re.sub(r"\W+", "_", stage_name) or "stage")
            stage_step_log = output_dir / f"stage_{stage_token}" / "eval_step_metrics.jsonl"
            if not stage_step_log.exists():
                continue
            try:
                with stage_step_log.open("r", encoding="utf-8") as src, merged_step_log.open("a", encoding="utf-8") as dst:
                    for line in src:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        obj["stage_process"] = stage_name
                        dst.write(json.dumps(obj, ensure_ascii=False) + "\n")
            except Exception:
                continue

    # 汇总三学段逐题结果
    merged: Dict[str, EvalResult] = {}
    for stage_name in stages:
        stage_token = token_map.get(stage_name, re.sub(r"\W+", "_", stage_name) or "stage")
        detail_path = output_dir / f"stage_{stage_token}" / "eval_details.jsonl"
        if not detail_path.exists():
            continue
        with detail_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                r = EvalResult(**obj)
                merged[r.qid] = r

    ordered = [merged[q.qid] for q in questions if q.qid in merged]
    return ordered


def _compute_rag_client_pool_size(
    requested_pool_size: int,
    concurrency: int,
    question_count: int,
) -> int:
    """计算单进程可用的 RAG 客户端池大小（至少 1）。"""
    return max(1, min(int(requested_pool_size), int(concurrency), max(1, int(question_count))))


def _create_rag_client_pool(
    *,
    pool_size: int,
    mode: str,
    response_type: str,
    enable_intent_routing: bool,
    trace: bool,
    query_timeout: int,
    serialize_queries: bool,
    rag_eval: bool,
    env_overrides: Optional[Dict[str, str]] = None,
) -> List[MathLightRAGClient]:
    clients: List[MathLightRAGClient] = []
    for idx in range(pool_size):
        # #region agent log
        _debug_log(
            "H2",
            "eval_pipeline.py:_create_rag_client_pool",
            "creating rag client",
            {
                "client_index": idx,
                "pool_size": pool_size,
                "mode": mode,
                "serialize_queries": serialize_queries,
                "rag_eval": rag_eval,
                "has_env_overrides": bool(env_overrides),
            },
        )
        # #endregion
        try:
            client = MathLightRAGClient(
                mode=mode,
                response_type=response_type,
                enable_intent_routing=enable_intent_routing,
                trace=trace,
                query_timeout=query_timeout,
                serialize_queries=serialize_queries,
                env_overrides=env_overrides,
                rag_eval=rag_eval,
            )
            clients.append(client)
        except Exception as e:
            # #region agent log
            _debug_log(
                "H2",
                "eval_pipeline.py:_create_rag_client_pool",
                "rag client creation failed",
                {
                    "client_index": idx,
                    "error_type": type(e).__name__,
                    "error": str(e),
                },
            )
            # #endregion
            raise
    # #region agent log
    _debug_log(
        "H2",
        "eval_pipeline.py:_create_rag_client_pool",
        "rag client pool created",
        {
            "pool_size": pool_size,
            "created": len(clients),
        },
    )
    # #endregion
    return clients


def _close_rag_client_pool(clients: List[MathLightRAGClient]) -> None:
    for client in clients:
        try:
            client.close()
        except Exception:
            pass


def _group_questions_by_stage(questions: List[Question]) -> Dict[str, List[Question]]:
    stage_order = ["小学", "初中", "高中"]
    grouped: Dict[str, List[Question]] = defaultdict(list)
    for q in questions:
        grouped[q.stage].append(q)

    stage_groups: Dict[str, List[Question]] = {}
    for stage_name in stage_order:
        if grouped.get(stage_name):
            stage_groups[stage_name] = grouped[stage_name]
    for stage_name, group in grouped.items():
        if stage_name not in stage_groups:
            stage_groups[stage_name] = group
    return stage_groups


def _save_eval_outputs(
    *,
    output_dir: Path,
    model_name: str,
    dataset_path: Path,
    total_questions: int,
    total_time: float,
    results: List[EvalResult],
    stats_filter_errors: bool,
    stats_filter_error_types: str,
) -> Tuple[Path, Path, Path, str]:
    """统一写出逐题结果、JSON 报告和 Markdown 报告。"""
    detail_path = output_dir / "eval_details.jsonl"
    with detail_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    metric_results, stats_filter_meta = _filter_results_for_statistics(
        results,
        enable_filter=stats_filter_errors,
        filter_error_types=stats_filter_error_types,
    )
    metrics = compute_metrics(metric_results)
    report_data = {
        "model": model_name,
        "dataset": str(dataset_path),
        "total_questions": total_questions,
        "total_time_sec": round(total_time, 2),
        "stats_filter": stats_filter_meta,
        "metrics": metrics,
    }
    json_report_path = output_dir / "eval_report.json"
    json_report_path.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")

    md_report = generate_markdown_report(
        metrics,
        model_name,
        str(dataset_path),
        total_time,
        stats_filter_meta=stats_filter_meta,
    )
    md_report_path = output_dir / "eval_report.md"
    md_report_path.write_text(md_report, encoding="utf-8")
    return detail_path, json_report_path, md_report_path, md_report


def _print_eval_summary(
    *,
    md_report: str,
    detail_path: Path,
    json_report_path: Path,
    md_report_path: Path,
    state_path: Path,
) -> None:
    print(f"\n{'=' * 60}")
    print(md_report)
    print(f"{'=' * 60}")
    print(f"[OK] 逐题详情: {detail_path}")
    print(f"[OK] JSON 报告: {json_report_path}")
    print(f"[OK] Markdown 报告: {md_report_path}")
    print(f"[OK] 运行元数据: {state_path}")


def _should_use_stage_isolated_process(args: argparse.Namespace) -> bool:
    return (
        args.infer_backend == "math_lightrag"
        and args.rag_split_by_stage
        and args.rag_stage_isolated_process
        and not args.stage_filter
    )


def _normalize_rag_runtime_args(args: argparse.Namespace, yaml_defaults: Dict[str, Any]) -> None:
    """规范化 RAG 相关运行参数，保持现有默认覆盖逻辑。"""
    if args.infer_backend == "math_lightrag":
        if args.rag_eval is None:
            env_rag_eval = os.environ.get("RAG_EVAL")
            if env_rag_eval is not None:
                args.rag_eval = str(env_rag_eval).strip().lower() in {"1", "true", "on", "yes"}
            else:
                args.rag_eval = bool(yaml_defaults.get("rag_eval", False))
        if not args.rag_stage_working_dir:
            args.rag_stage_working_dir = (
                os.environ.get("WORKING_DIR")
                or yaml_defaults.get("working_dir", "")
                or "/home/beau/lightrag/math_rag_final/junior_kg"
            )
        if not args.rag_stage_doc_index:
            args.rag_stage_doc_index = (
                os.environ.get("OPENSEARCH_INDEX_NAME")
                or yaml_defaults.get("doc_index", "")
                or "math_junior_rag_chunks"
            )
        if not args.rag_stage_qa_index:
            args.rag_stage_qa_index = (
                os.environ.get("OPENSEARCH_QA_INDEX_NAME")
                or yaml_defaults.get("qa_index", "")
                or "math_junior_rag_qa"
            )
    elif args.rag_eval is None:
        args.rag_eval = False


def _run_rag_backend_evaluation(
    *,
    args: argparse.Namespace,
    questions: List[Question],
    run_eval_kwargs: Dict[str, Any],
    existing_results: Dict[str, EvalResult],
) -> List[EvalResult]:
    """执行非学段隔离子进程模式下的 RAG 评测。"""
    # #region agent log
    _debug_log(
        "H5",
        "eval_pipeline.py:_run_rag_backend_evaluation:entry",
        "enter rag backend evaluation",
        {
            "infer_backend": args.infer_backend,
            "rag_split_by_stage": bool(args.rag_split_by_stage),
            "rag_stage_isolated_process": bool(args.rag_stage_isolated_process),
            "stage_filter": args.stage_filter,
            "rag_eval": bool(args.rag_eval),
            "concurrency": int(args.concurrency),
            "rag_client_pool_size": int(args.rag_client_pool_size),
        },
    )
    # #endregion
    print(
        "[INFO] 启用数学 LightRAG 评测后端："
        f"mode={args.rag_mode}, intent_routing={args.rag_intent_routing}, "
        f"serialize_queries={args.rag_serialize_queries}, split_by_stage={args.rag_split_by_stage}, "
        f"rag_eval={args.rag_eval}, rag_client_pool_size={args.rag_client_pool_size}"
    )
    if args.rag_split_by_stage:
        print(
            "[INFO] 学段分库模板："
            f"WORKING_DIR={args.rag_stage_working_dir}, "
            f"DOC_INDEX={args.rag_stage_doc_index}, "
            f"QA_INDEX={args.rag_stage_qa_index}"
        )

    if not args.rag_split_by_stage:
        rag_clients: List[MathLightRAGClient] = []
        try:
            pool_size = _compute_rag_client_pool_size(
                args.rag_client_pool_size,
                args.concurrency,
                len(questions),
            )
            print(f"[INFO] 单库 RAG 客户端池大小: {pool_size}")
            rag_clients = _create_rag_client_pool(
                pool_size=pool_size,
                mode=args.rag_mode,
                response_type=args.rag_response_type,
                enable_intent_routing=args.rag_intent_routing,
                trace=args.rag_trace,
                query_timeout=args.timeout,
                serialize_queries=args.rag_serialize_queries,
                rag_eval=args.rag_eval,
            )
            return run_evaluation(
                questions=questions,
                **run_eval_kwargs,
                rag_client=None,
                rag_clients=rag_clients,
            )
        finally:
            _close_rag_client_pool(rag_clients)

    results_by_qid: Dict[str, EvalResult] = {}
    stage_groups = _group_questions_by_stage(questions)
    existing_by_stage: Dict[str, Dict[str, EvalResult]] = defaultdict(dict)
    for qid, r in existing_results.items():
        existing_by_stage[r.stage][qid] = r

    for stage_name, stage_questions in stage_groups.items():
        env_overrides = _build_stage_rag_env_overrides(
            stage_name,
            working_dir_template=args.rag_stage_working_dir,
            doc_index_template=args.rag_stage_doc_index,
            qa_index_template=args.rag_stage_qa_index,
        )
        print(
            f"[INFO] 学段[{stage_name}] 启动分库 RAG："
            f"working_dir={env_overrides['WORKING_DIR']}, "
            f"doc_index={env_overrides['OPENSEARCH_INDEX_NAME']}, "
            f"qa_index={env_overrides['OPENSEARCH_QA_INDEX_NAME']}"
        )
        stage_existing = dict(existing_by_stage.get(stage_name, {}))
        stage_rag_clients: List[MathLightRAGClient] = []
        try:
            stage_pool_size = _compute_rag_client_pool_size(
                args.rag_client_pool_size,
                args.concurrency,
                len(stage_questions),
            )
            print(f"[INFO] 学段[{stage_name}] RAG 客户端池大小: {stage_pool_size}")
            stage_rag_clients = _create_rag_client_pool(
                pool_size=stage_pool_size,
                mode=args.rag_mode,
                response_type=args.rag_response_type,
                enable_intent_routing=args.rag_intent_routing,
                trace=args.rag_trace,
                query_timeout=args.timeout,
                serialize_queries=args.rag_serialize_queries,
                rag_eval=args.rag_eval,
                env_overrides=env_overrides,
            )
            stage_results = run_evaluation(
                questions=stage_questions,
                api_base=run_eval_kwargs["api_base"],
                api_key=run_eval_kwargs["api_key"],
                model=run_eval_kwargs["model"],
                concurrency=run_eval_kwargs["concurrency"],
                temperature=run_eval_kwargs["temperature"],
                max_tokens=run_eval_kwargs["max_tokens"],
                timeout=run_eval_kwargs["timeout"],
                enable_judge=run_eval_kwargs["enable_judge"],
                judge_api_base=run_eval_kwargs["judge_api_base"],
                judge_api_key=run_eval_kwargs["judge_api_key"],
                judge_model=run_eval_kwargs["judge_model"],
                judge_sample=run_eval_kwargs["judge_sample"],
                judge_max_chars=run_eval_kwargs["judge_max_chars"],
                judge_fallback_correct=run_eval_kwargs["judge_fallback_correct"],
                essay_judge_correct_threshold=run_eval_kwargs["essay_judge_correct_threshold"],
                fill_judge_correct_threshold=run_eval_kwargs["fill_judge_correct_threshold"],
                show_progress=run_eval_kwargs["show_progress"],
                log_step=run_eval_kwargs["log_step"],
                log_step_output_path=run_eval_kwargs.get("log_step_output_path"),
                existing_results=stage_existing,
                on_result_persist=run_eval_kwargs["on_result_persist"],
                rag_client=None,
                rag_clients=stage_rag_clients,
            )
            for r in stage_results:
                results_by_qid[r.qid] = r
        finally:
            _close_rag_client_pool(stage_rag_clients)

    return [results_by_qid[q.qid] for q in questions if q.qid in results_by_qid]


def build_run_signature(args: argparse.Namespace, dataset_path: Path, questions: List[Question]) -> Dict[str, Any]:
    """构建用于断点续跑的参数签名。"""
    qid_digest = hashlib.sha256(
        "\n".join(q.qid for q in questions).encode("utf-8")
    ).hexdigest()
    return {
        "dataset": str(dataset_path.resolve()),
        "model": args.model,
        "api_base": args.api_base,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
        "concurrency": args.concurrency,
        "enable_judge": args.enable_judge,
        "judge_model": args.judge_model or args.model,
        "judge_api_base": args.judge_api_base or args.api_base,
        "judge_sample": args.judge_sample,
        "judge_max_chars": args.judge_max_chars,
        "judge_fallback_correct": args.judge_fallback_correct,
        "essay_judge_correct_threshold": args.essay_judge_correct_threshold,
        "fill_judge_correct_threshold": args.fill_judge_correct_threshold,
        "max_samples": args.max_samples,
        "sample_strategy": args.sample_strategy,
        "sample_seed": args.sample_seed,
        "question_count": len(questions),
        "question_ids_sha256": qid_digest,
        "infer_backend": args.infer_backend,
        "rag_mode": args.rag_mode,
        "rag_response_type": args.rag_response_type,
        "rag_client_pool_size": args.rag_client_pool_size,
        "rag_intent_routing": args.rag_intent_routing,
        "rag_split_by_stage": args.rag_split_by_stage,
        "rag_stage_isolated_process": args.rag_stage_isolated_process,
        "stage_workers": args.stage_workers,
        "stage_filter": args.stage_filter,
        "rag_stage_working_dir": args.rag_stage_working_dir,
        "rag_stage_doc_index": args.rag_stage_doc_index,
        "rag_stage_qa_index": args.rag_stage_qa_index,
        "rag_eval": args.rag_eval,
        "stats_filter_errors": args.stats_filter_errors,
        "stats_filter_error_types": args.stats_filter_error_types,
    }


def write_run_meta(
    meta_path: Path,
    *,
    signature: Dict[str, Any],
    model_name: str,
    total_questions: int,
    completed_count: int,
) -> None:
    state = {
        "version": 1,
        "status": "completed",
        "model_name": model_name,
        "signature": signature,
        "total_questions": total_questions,
        "completed_count": completed_count,
        "progress_pct": round((completed_count / total_questions) * 100, 2) if total_questions > 0 else 0.0,
        "updated_at": int(time.time()),
    }
    meta_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def load_result_file_as_progress(result_path: Path, valid_qids: set[str]) -> Dict[str, EvalResult]:
    """从任意 EvalResult JSONL 文件恢复结果（兼容 progress/detail）。"""
    loaded: Dict[str, EvalResult] = {}
    if not result_path.exists():
        return loaded
    with result_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                qid = str(obj.get("qid", ""))
                if not qid or qid not in valid_qids:
                    continue
                loaded[qid] = EvalResult(**obj)
            except Exception:
                # 忽略损坏行，避免单行异常导致续跑失败
                continue
    return loaded


def run_evaluation(
    questions: List[Question],
    api_base: str,
    api_key: str,
    model: str,
    concurrency: int,
    temperature: float,
    max_tokens: int,
    timeout: int,
    enable_judge: bool,
    judge_api_base: str,
    judge_api_key: str,
    judge_model: str,
    judge_sample: int,
    judge_max_chars: int,
    judge_fallback_correct: bool,
    essay_judge_correct_threshold: float,
    fill_judge_correct_threshold: float,
    show_progress: bool,
    log_step: int = 0,
    log_step_output_path: Optional[Path] = None,
    existing_results: Optional[Dict[str, EvalResult]] = None,
    on_result_persist: Optional[Callable[[EvalResult], None]] = None,
    rag_client: Optional[MathLightRAGClient] = None,
    rag_clients: Optional[List[MathLightRAGClient]] = None,
) -> List[EvalResult]:
    """并发执行模型推理与评分。"""
    results: List[EvalResult] = [None] * len(questions)  # type: ignore[list-item]
    use_tqdm = show_progress and TQDM_AVAILABLE
    existing_results = existing_results or {}
    judge_enabled = bool(enable_judge and judge_api_key)
    qid_to_question = {q.qid: q for q in questions} if judge_enabled else {}
    qid_to_index = {q.qid: i for i, q in enumerate(questions)} if judge_enabled else {}

    essay_target_qids: set[str] = set()
    if judge_enabled:
        essay_qids = [q.qid for q in questions if q.qtype == "解答题"]
        if judge_sample > 0:
            essay_qids = essay_qids[:judge_sample]
        essay_target_qids = set(essay_qids)
        if essay_target_qids:
            print(f"[INFO] 启用流式 Judge：解答题最多 {len(essay_target_qids)} 道（{judge_model} @ {judge_api_base}）")

    def _judge_one(r: EvalResult) -> Dict[str, float]:
        q = qid_to_question.get(r.qid)
        if q is None:
            return {}
        return judge_reasoning(
            question=q.question,
            gold_answer=q.gold_answer,
            gold_solve=q.gold_solve,
            model_response=r.model_raw_response,
            api_base=judge_api_base,
            api_key=judge_api_key,
            judge_model=judge_model,
            judge_max_chars=judge_max_chars,
            timeout=timeout,
        )

    def _judge_fill_one(r: EvalResult) -> Dict[str, float]:
        q = qid_to_question.get(r.qid)
        if q is None:
            return {}
        return judge_fill_blank(
            question=q.question,
            gold_answer=q.gold_answer,
            model_answer=r.model_extracted_answer,
            model_response=r.model_raw_response,
            api_base=judge_api_base,
            api_key=judge_api_key,
            judge_model=judge_model,
            judge_max_chars=judge_max_chars,
            timeout=timeout,
        )

    judge_workers = max(1, concurrency // 2)
    judge_futures: Dict[Any, Tuple[str, str]] = {}
    essay_submitted = 0
    fill_submitted = 0
    judge_completed = 0

    active_rag_clients = [c for c in (rag_clients or []) if c is not None]
    if not active_rag_clients and rag_client is not None:
        active_rag_clients = [rag_client]

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        judge_pool = ThreadPoolExecutor(max_workers=judge_workers) if judge_enabled else None
        try:
            pending: List[Tuple[int, Question]] = []
            for i, q in enumerate(questions):
                existed = existing_results.get(q.qid)
                if existed is not None:
                    results[i] = existed
                else:
                    pending.append((i, q))

            submitted_essay_qids: set[str] = set()
            submitted_fill_qids: set[str] = set()
            model_completed = len(existing_results)
            step_bucket = MetricBucket()
            for r in results:
                if r is not None:
                    step_bucket.update(r)

            def _print_step_metrics(tag: str) -> None:
                if log_step <= 0:
                    return
                if step_bucket.total <= 0:
                    return
                msg = (
                    f"[STEP] {tag} | 已评测 {step_bucket.total}/{len(questions)} | "
                    f"准确率 {step_bucket.accuracy * 100:.2f}% ({step_bucket.correct}/{step_bucket.total}) | "
                    f"严格准确率 {step_bucket.strict_accuracy * 100:.2f}% | "
                    f"提取率 {step_bucket.extract_rate * 100:.2f}% | "
                    f"Judge回填 {judge_completed}/{len(judge_futures) + judge_completed}"
                )
                print(msg)
                if log_step_output_path is not None:
                    try:
                        payload = {
                            "ts": int(time.time()),
                            "tag": tag,
                            "evaluated": step_bucket.total,
                            "total": len(questions),
                            "judge_completed": judge_completed,
                            "judge_total_seen": len(judge_futures) + judge_completed,
                            "metrics": step_bucket.to_dict(),
                        }
                        with log_step_output_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    except Exception:
                        pass

            def _submit_judge_for_result(r: EvalResult) -> None:
                nonlocal essay_submitted, fill_submitted
                if judge_pool is None:
                    return
                # 解答题：按样本策略流式提交 Judge
                if (
                    r.qtype == "解答题"
                    and r.qid in essay_target_qids
                    and r.model_raw_response
                    and not r.error
                    and r.reasoning_score < 0
                    and r.qid not in submitted_essay_qids
                ):
                    jf = judge_pool.submit(_judge_one, r)
                    judge_futures[jf] = ("essay", r.qid)
                    essay_submitted += 1
                    submitted_essay_qids.add(r.qid)

                # 填空题：命中疑难条件时流式提交辅助 Judge
                if (
                    r.qtype == "填空题"
                    and r.model_raw_response
                    and not r.error
                    and r.extract_success
                    and r.blank_judge_score < 0
                    and r.qid not in submitted_fill_qids
                    and (
                        r.parse_confidence < 0.8
                        or r.slot_total <= 0
                        or (0.0 < r.slot_accuracy < 1.0)
                        or "fallback" in r.match_mode
                    )
                ):
                    jf = judge_pool.submit(_judge_fill_one, r)
                    judge_futures[jf] = ("fill", r.qid)
                    fill_submitted += 1
                    submitted_fill_qids.add(r.qid)

            def _apply_judge_result(jf: Any, kind: str, qid: str) -> None:
                nonlocal judge_completed
                scores = jf.result()
                idx = qid_to_index.get(qid)
                if idx is None:
                    return
                r = results[idx]
                if r is None:
                    return
                if kind == "essay":
                    if "综合评分" in scores:
                        r.reasoning_score = scores["综合评分"]
                        r.essay_judge_answer_correctness = float(scores.get("答案正确性", -1.0))
                        r.essay_judge_reasoning_completeness = float(scores.get("推理完整性", -1.0))
                        r.essay_judge_expression_norm = float(scores.get("表述规范性", -1.0))
                        r.essay_judge_subq_coverage = float(scores.get("子问覆盖率", -1.0))
                        r.essay_judge_subq_accuracy = float(scores.get("子问正确率", -1.0))
                        if (
                            judge_fallback_correct
                            and (not r.is_correct)
                            and r.essay_judge_answer_correctness >= essay_judge_correct_threshold
                        ):
                            r.is_correct = True
                            if r.match_mode:
                                r.match_mode = f"{r.match_mode}|judge_fallback_essay"
                            else:
                                r.match_mode = "judge_fallback_essay"
                else:
                    if "综合评分" in scores:
                        r.blank_judge_score = scores["综合评分"]
                        r.blank_judge_score_norm = round(normalize_judge_1_to_5(r.blank_judge_score), 4)
                        base_rule = r.fill_rule_score if r.fill_rule_score >= 0 else max(r.slot_accuracy, 0.0)
                        if base_rule >= 1.0:
                            r.fill_final_score = 1.0
                        else:
                            r.fill_final_score = round(0.8 * base_rule + 0.2 * r.blank_judge_score_norm, 4)
                        if (
                            judge_fallback_correct
                            and (not r.is_correct)
                            and r.blank_judge_score >= fill_judge_correct_threshold
                        ):
                            r.is_correct = True
                            if r.match_mode:
                                r.match_mode = f"{r.match_mode}|judge_fallback_fill"
                            else:
                                r.match_mode = "judge_fallback_fill"
                judge_completed += 1
                if on_result_persist is not None:
                    on_result_persist(r)

            def _drain_done_judges(non_blocking: bool) -> None:
                if judge_pool is None or not judge_futures:
                    return
                if non_blocking:
                    done_list = [jf for jf in list(judge_futures.keys()) if jf.done()]
                else:
                    wait(set(judge_futures.keys()), return_when=FIRST_COMPLETED)
                    done_list = [jf for jf in list(judge_futures.keys()) if jf.done()]
                for jf in done_list:
                    kind, qid = judge_futures.pop(jf)
                    _apply_judge_result(jf, kind, qid)

            # 先对历史结果补交 Judge（若还没评分）
            for r in results:
                if r is not None:
                    _submit_judge_for_result(r)

            fut_map = {}
            for i, q in pending:
                chosen_rag_client = (
                    active_rag_clients[i % len(active_rag_clients)]
                    if active_rag_clients
                    else None
                )
                fut = pool.submit(
                    evaluate_one,
                    q,
                    api_base,
                    api_key,
                    model,
                    temperature,
                    max_tokens,
                    timeout,
                    chosen_rag_client,
                )
                fut_map[fut] = i
            iterator = as_completed(fut_map)
            if use_tqdm:
                iterator = tqdm(iterator, total=len(fut_map), desc="模型推理", unit="题")

            for fut in iterator:
                idx = fut_map[fut]
                try:
                    results[idx] = fut.result()
                except Exception as e:
                    q = questions[idx]
                    results[idx] = EvalResult(
                        qid=q.qid, stage=q.stage, qtype=q.qtype,
                        question=q.question, gold_answer=q.gold_answer,
                        error=str(e),
                    )

                r = results[idx]
                if on_result_persist is not None:
                    on_result_persist(r)
                step_bucket.update(r)
                _submit_judge_for_result(r)
                model_completed += 1
                _drain_done_judges(non_blocking=True)
                if log_step > 0 and model_completed % log_step == 0:
                    _print_step_metrics(tag=f"step={model_completed}")

            if judge_pool is not None and judge_futures:
                if essay_submitted > 0:
                    print(f"[INFO] 流式 Judge 已提交解答题 {essay_submitted} 道")
                if fill_submitted > 0:
                    print(f"[INFO] 流式 Judge 已提交填空题辅助评分 {fill_submitted} 道")
                total_judge = len(judge_futures)
                if use_tqdm:
                    with tqdm(total=total_judge, desc="Judge评分", unit="题") as pbar:
                        while judge_futures:
                            before = len(judge_futures)
                            _drain_done_judges(non_blocking=False)
                            done_now = before - len(judge_futures)
                            if done_now > 0:
                                pbar.update(done_now)
                else:
                    while judge_futures:
                        _drain_done_judges(non_blocking=False)

            if log_step > 0:
                _print_step_metrics(tag=f"final={len(questions)}")
        finally:
            if judge_pool is not None:
                judge_pool.shutdown(wait=True)

    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="大模型数学推理能力评测流水线")
    p.add_argument("--dataset", type=str, default="outputs/sample_dataset.jsonl",
                    help="评测数据集路径（JSONL 格式）")
    p.add_argument("--stage-filter", type=str, default="",
                    help="仅评测指定学段（小学/初中/高中），为空表示不过滤")
    p.add_argument("--api-base", type=str, default=os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1"),
                    help="OpenAI 兼容 API base URL")
    p.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""),
                    help="API key")
    p.add_argument("--model", type=str, default="gpt-4o",
                    help="待评测模型名称")
    p.add_argument(
        "--infer-backend",
        type=str,
        default="openai",
        choices=["openai", "math_lightrag"],
        help="推理后端：openai=直接LLM调用，math_lightrag=接入query_math_lightrag",
    )
    p.add_argument(
        "--rag-mode",
        type=str,
        default="hybrid",
        choices=["local", "global", "hybrid", "naive", "mix"],
        help="infer-backend=math_lightrag 时的查询模式",
    )
    p.add_argument(
        "--rag-response-type",
        type=str,
        default="Multiple Paragraphs",
        help="infer-backend=math_lightrag 时的 QueryParam.response_type",
    )
    p.add_argument(
        "--rag-client-pool-size",
        type=int,
        default=1,
        help="infer-backend=math_lightrag 时每个评测进程内创建的 RAG 客户端数量（用于学段内并行）",
    )
    p.add_argument(
        "--rag-intent-routing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="infer-backend=math_lightrag 时是否启用意图路由",
    )
    p.add_argument(
        "--rag-trace",
        action="store_true",
        default=False,
        help="infer-backend=math_lightrag 时输出 LightRAG 查询链路追踪日志",
    )
    p.add_argument(
        "--rag-serialize-queries",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="infer-backend=math_lightrag 时是否串行执行查询（默认开启，更稳）",
    )
    p.add_argument(
        "--rag-eval",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="infer-backend=math_lightrag 时启用RAG测评提示词开关（开启=测评模板，关闭=正常问答）",
    )
    p.add_argument(
        "--rag-split-by-stage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="infer-backend=math_lightrag 时按学段路由到不同知识库（默认开启）",
    )
    p.add_argument(
        "--rag-stage-isolated-process",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="infer-backend=math_lightrag 且按学段路由时，是否为每学段启独立子进程（默认开启，最稳）",
    )
    p.add_argument(
        "--stage-workers",
        type=int,
        default=3,
        help="学段隔离子进程并行度（默认3，即小学/初中/高中可并行）",
    )
    p.add_argument(
        "--rag-stage-working-dir",
        type=str,
        default="",
        help="学段路由工作目录模板，默认从 math_rag.yaml 读取并自动按 primary/junior/senior 替换",
    )
    p.add_argument(
        "--rag-stage-doc-index",
        type=str,
        default="",
        help="学段路由文档索引模板，默认从 math_rag.yaml 读取并自动按 primary/junior/senior 替换",
    )
    p.add_argument(
        "--rag-stage-qa-index",
        type=str,
        default="",
        help="学段路由 QA 索引模板，默认从 math_rag.yaml 读取并自动按 primary/junior/senior 替换",
    )
    p.add_argument("--concurrency", type=int, default=8,
                    help="并发请求数")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--timeout", type=int, default=120,
                    help="单次 API 调用超时（秒）")
    p.add_argument("--enable-judge", action="store_true", default=False,
                    help="启用 LLM-Judge 对解答题推理质量评分")
    p.add_argument("--judge-api-base", type=str, default="",
                    help="Judge 模型 API base URL（默认与 --api-base 相同）")
    p.add_argument("--judge-api-key", type=str, default="",
                    help="Judge 模型 API key（默认与 --api-key 相同）")
    p.add_argument("--judge-model", type=str, default="",
                    help="Judge 模型名称（默认与待评测模型相同）")
    p.add_argument("--judge-sample", type=int, default=100,
                    help="Judge 评分的解答题抽样数（0 = 全部）")
    p.add_argument("--judge-max-chars", type=int, default=12000,
                    help="传给 Judge 的模型回答最大字符数（先过滤 think，再截断）")
    p.add_argument(
        "--judge-fallback-correct",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否允许 Judge 高置信将规则误判纠正为正确（默认关闭，保守）",
    )
    p.add_argument(
        "--essay-judge-correct-threshold",
        type=float,
        default=4.0,
        help="解答题 Judge 兜底改判阈值（答案正确性，1-5）",
    )
    p.add_argument(
        "--fill-judge-correct-threshold",
        type=float,
        default=4.5,
        help="填空题 Judge 兜底改判阈值（综合评分，1-5）",
    )
    p.add_argument("--max-samples", type=int, default=0,
                    help="仅评测前 N 题（0 = 全部，调试用）")
    p.add_argument("--sample-strategy", type=str, default="head", choices=["head", "random"],
                    help="max-samples 生效时的抽样策略：head=前N题，random=随机N题")
    p.add_argument("--sample-seed", type=int, default=42,
                    help="随机抽样种子（sample-strategy=random 时生效）")
    p.add_argument("--output-dir", type=str, default="outputs/eval_results",
                    help="评测结果输出目录")
    p.add_argument(
        "--stats-filter-errors",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否在统计报告中过滤错误样本（不影响 eval_details 全量落盘）",
    )
    p.add_argument(
        "--stats-filter-error-types",
        type=str,
        default="all",
        help=(
            "统计过滤类型，逗号分隔，默认 all。"
            "可选：empty_response,timeout,network,rate_limit,api_error,error_field,extract_fail"
        ),
    )
    p.add_argument("--show-progress", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--log-step", type=int, default=0,
                    help="每评测 N 道题打印一次阶段性指标（0=关闭）")
    p.add_argument("--dry-run", action="store_true", default=False,
                    help="仅加载数据、打印统计信息，不调用 API")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"[ERROR] 数据集不存在: {dataset_path}", file=sys.stderr)
        sys.exit(1)

    questions = load_dataset(dataset_path)
    if args.stage_filter:
        before = len(questions)
        questions = [q for q in questions if q.stage == args.stage_filter]
        print(f"[INFO] 已按学段过滤: {args.stage_filter}，保留 {len(questions)}/{before} 道题")

    if args.max_samples > 0:
        if args.sample_strategy == "random":
            sample_n = min(args.max_samples, len(questions))
            rng = random.Random(args.sample_seed)
            questions = rng.sample(questions, sample_n)
            print(f"[INFO] 已随机抽样 {sample_n} 道题（sample-seed={args.sample_seed}）")
        else:
            questions = questions[:args.max_samples]

    print(f"[INFO] 已加载 {len(questions)} 道题目")
    stage_counts: Dict[str, int] = defaultdict(int)
    type_counts: Dict[str, int] = defaultdict(int)
    for q in questions:
        stage_counts[q.stage] += 1
        type_counts[q.qtype] += 1
    print(f"[INFO] 学段分布: {dict(stage_counts)}")
    print(f"[INFO] 题型分布: {dict(type_counts)}")

    if not questions:
        print("[ERROR] 当前筛选条件下无可评测题目。", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        print("[DRY-RUN] 仅打印数据统计，不调用 API。")
        return

    if args.infer_backend == "openai" and not args.api_key:
        print("[ERROR] 未提供 --api-key 或 OPENAI_API_KEY 环境变量。", file=sys.stderr)
        print("  提示: 设置环境变量 OPENAI_API_KEY 或传入 --api-key 参数", file=sys.stderr)
        sys.exit(1)

    yaml_defaults = _load_math_rag_yaml_defaults()
    _normalize_rag_runtime_args(args, yaml_defaults)

    judge_model = args.judge_model or args.model
    judge_api_base = args.judge_api_base or args.api_base
    judge_api_key = args.judge_api_key or args.api_key
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    step_log_path: Optional[Path] = None
    if args.log_step > 0:
        step_log_path = output_dir / "eval_step_metrics.jsonl"
        if step_log_path.exists():
            try:
                step_log_path.unlink()
            except Exception:
                pass
        print(f"[INFO] log-step 指标将写入: {step_log_path}")

    try:
        if _should_use_stage_isolated_process(args):
            print(
                "[INFO] 启用学段隔离子进程评测："
                f"每学段独立进程初始化/关闭 RAG 客户端，stage_workers={args.stage_workers}"
            )
            t0 = time.time()
            results = run_isolated_stage_evaluation(args, questions, output_dir)
            total_time = time.time() - t0

            detail_path, json_report_path, md_report_path, md_report = _save_eval_outputs(
                output_dir=output_dir,
                model_name=args.model,
                dataset_path=dataset_path,
                total_questions=len(questions),
                total_time=total_time,
                results=results,
                stats_filter_errors=args.stats_filter_errors,
                stats_filter_error_types=args.stats_filter_error_types,
            )

            state_path = output_dir / "eval_run_meta.json"
            signature = build_run_signature(args, dataset_path, questions)
            write_run_meta(
                state_path,
                signature=signature,
                model_name=args.model,
                total_questions=len(questions),
                completed_count=len(results),
            )

            _print_eval_summary(
                md_report=md_report,
                detail_path=detail_path,
                json_report_path=json_report_path,
                md_report_path=md_report_path,
                state_path=state_path,
            )
            return

        state_path = output_dir / "eval_run_meta.json"
        signature = build_run_signature(args, dataset_path, questions)
        existing_results: Dict[str, EvalResult] = {}
        print("[INFO] 当前模式已禁用逐题断点续跑：由父进程学段级复用策略负责续跑")

        run_eval_kwargs = dict(
            api_base=args.api_base,
            api_key=args.api_key,
            model=args.model,
            concurrency=args.concurrency,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            enable_judge=args.enable_judge,
            judge_api_base=judge_api_base,
            judge_api_key=judge_api_key,
            judge_model=judge_model,
            judge_sample=args.judge_sample,
            judge_max_chars=args.judge_max_chars,
            judge_fallback_correct=args.judge_fallback_correct,
            essay_judge_correct_threshold=args.essay_judge_correct_threshold,
            fill_judge_correct_threshold=args.fill_judge_correct_threshold,
            show_progress=args.show_progress,
            log_step=args.log_step,
            log_step_output_path=step_log_path,
            existing_results=existing_results,
            on_result_persist=None,
        )

        t0 = time.time()
        if args.infer_backend != "math_lightrag":
            results = run_evaluation(
                questions=questions,
                **run_eval_kwargs,
                rag_client=None,
            )
        else:
            results = _run_rag_backend_evaluation(
                args=args,
                questions=questions,
                run_eval_kwargs=run_eval_kwargs,
                existing_results=existing_results,
            )
        total_time = time.time() - t0

        detail_path, json_report_path, md_report_path, md_report = _save_eval_outputs(
            output_dir=output_dir,
            model_name=args.model,
            dataset_path=dataset_path,
            total_questions=len(questions),
            total_time=total_time,
            results=results,
            stats_filter_errors=args.stats_filter_errors,
            stats_filter_error_types=args.stats_filter_error_types,
        )

        write_run_meta(
            state_path,
            signature=signature,
            model_name=args.model,
            total_questions=len(questions),
            completed_count=len(questions),
        )

        _print_eval_summary(
            md_report=md_report,
            detail_path=detail_path,
            json_report_path=json_report_path,
            md_report_path=md_report_path,
            state_path=state_path,
        )
    except KeyboardInterrupt:
        print("\n[WARN] 收到 Ctrl+C，已停止评测并完成子进程清理。")
        sys.exit(130)


if __name__ == "__main__":
    main()
