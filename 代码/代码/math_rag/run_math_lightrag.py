"""
数学领域 LightRAG 构建脚本

功能：
- 使用数学领域专用提示词构建数学知识图谱
- 支持数学实体类型（统一 13 种实体类型）
- 支持批量插入加速
- 支持 vLLM + Ollama 本地推理
- 支持自动文档加载（递归扫描目录）
- 自动过滤 Markdown 图片链接

使用说明：
    1. 运行此脚本构建知识图谱：python run_math_lightrag.py
    2. 构建完成后使用 query_math_lightrag.py 进行查询测试
"""

import os
import re
import asyncio
import sys
import json
import networkx as nx
import numpy as np
from pathlib import Path
from functools import lru_cache

import yaml

_lightrag_local = str(Path(__file__).resolve().parents[1] / "LightRAG-main")
if _lightrag_local not in sys.path:
    sys.path.insert(0, _lightrag_local)

from lightrag import LightRAG
from lightrag import prompt
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.operate import chunking_by_token_size
from lightrag.utils import wrap_embedding_func_with_attrs, compute_mdhash_id
from math_prompt import (
    MATH_PROMPTS,
    MATH_ENTITIES,
)
import entity_merge_pipeline as merge_pipeline
from modular_naive_rag import ModularNaiveRAG, build_chunk_records, recursive_chunk_text

_LOCAL_EMBED_TOKENIZER = None
_LOCAL_EMBED_MODEL = None
_LOCAL_EMBED_DEVICE = ""


# ==============================================================================
# 配置加载：math_rag.yaml + 环境变量覆盖
# ==============================================================================
def _load_yaml_config() -> dict:
    """加载 math_rag.yaml 配置文件，返回原始 dict。"""
    cfg_path = Path(__file__).parent / "math_rag.yaml"
    if cfg_path.is_file():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _cfg(section: dict | None, key: str, default):
    """从 YAML section 中取值。"""
    if section is None:
        return default
    return section.get(key, default)

def _env(env_key: str, yaml_val, *, cast=str):
    """优先取环境变量，否则回退到 yaml_val。统一做类型转换。"""
    raw = os.environ.get(env_key)
    if raw is not None:
        if cast is bool:
            return raw.strip().lower() == "true"
        return cast(raw)
    if cast is bool:
        if isinstance(yaml_val, bool):
            return yaml_val
        return str(yaml_val).strip().lower() == "true"
    return cast(yaml_val) if yaml_val is not None else cast()


def _normalize_split_logic(raw, default: list[str]) -> list[str]:
    """将 YAML/环境变量中的分割逻辑归一化为字符串列表。"""
    def _clean_one(item) -> str:
        # 保留分隔符原样（如 "\n# "、". "、" "），仅去除两端引号包裹
        s = str(item)
        if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
            s = s[1:-1]
        return s

    def _is_empty_separator(s: str) -> bool:
        # 仅把真正空字符串视为无效；单个空格 " " 是合法分隔符
        return s == ""

    if raw is None:
        return list(default)
    if isinstance(raw, (list, tuple)):
        cleaned = [_clean_one(x) for x in raw]
        cleaned = [x for x in cleaned if not _is_empty_separator(x)]
        return cleaned or list(default)

    text = str(raw).strip()
    if not text:
        return list(default)

    # 优先支持 JSON 数组字符串
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                cleaned = [_clean_one(x) for x in parsed]
                cleaned = [x for x in cleaned if not _is_empty_separator(x)]
                if cleaned:
                    return cleaned
        except Exception:
            pass

    # 其次支持使用 || 分隔
    parts = [_clean_one(p) for p in text.split("||")]
    parts = [p for p in parts if not _is_empty_separator(p)]
    return parts or list(default)


def _normalize_storage_name(raw: str, *, max_len: int = 48) -> str:
    """标准化模型/路径名称，用于目录名与索引名拼接。"""
    text = str(raw or "").strip().lower()
    if not text:
        return "unknown"
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        return "unknown"
    return text[:max_len]


def _ensure_suffix(base_name: str, suffix: str) -> str:
    """确保 base_name 仅追加一次 suffix。"""
    normalized_base = str(base_name or "").strip()
    normalized_suffix = str(suffix or "").strip()
    if not normalized_base:
        return normalized_suffix
    if not normalized_suffix:
        return normalized_base
    end_tag = f"__{normalized_suffix}"
    if normalized_base.endswith(end_tag):
        return normalized_base

    # 兼容用户将“已带历史后缀”的完整索引名写入 *_INDEX_NAME 的场景：
    # 例如 math_rag_chunks__oldtag -> 切换为 math_rag_chunks__newtag
    # 避免出现 math_rag_chunks__oldtag__newtag 的后缀叠加。
    base_part, sep, old_suffix = normalized_base.rpartition("__")
    if sep and base_part and re.fullmatch(r"[a-z0-9_]+", old_suffix):
        normalized_base = base_part

    return f"{normalized_base}{end_tag}"

_YAML = _load_yaml_config()
_paths   = _YAML.get("paths", {})
_llm     = _YAML.get("llm", {})
_intent_llm = _YAML.get("intent_llm", {})
_rag_answer_llm = _YAML.get("rag_answer_llm", {})
_summary = _YAML.get("summary", {})
_chunk   = _YAML.get("chunking", {})
_emb     = _YAML.get("embedding", {})
_query   = _YAML.get("query", {})
_perf    = _YAML.get("performance", {})
_merge   = _YAML.get("entity_merge", {})
_mod     = _YAML.get("modular_naive", {})
_os_conn = _mod.get("opensearch", {})
_vec     = _mod.get("vector", {})
_ret     = _mod.get("retrieval", {})
_rerank  = _mod.get("reranker", {})
_subchk  = _mod.get("sub_chunking", {})
_s2b     = _mod.get("small2big", {})
_qa      = _mod.get("qa", {})
_chunk_recursive = _chunk.get("recursive_chunking", {})
_mod_recursive = _mod.get("recursive_chunking", {})

# ==============================================================================
# 配置参数（从 math_rag.yaml 加载，环境变量可覆盖）
# ==============================================================================

# --- Embedding ---
EMBEDDING_MODE               = _env("EMBEDDING_MODE",           _cfg(_emb, "mode", "/home/beau/train_embedding/merged_qwen3_embedding_sft")).strip()
OLLAMA_HOST                  = _env("OLLAMA_HOST",              _cfg(_emb, "ollama_host", "http://localhost:11434"))
OLLAMA_EMBEDDING_MODEL       = _env("OLLAMA_EMBEDDING_MODEL",   _cfg(_emb, "ollama_model", "qwen3-embedding:0.6b"))
LOCAL_EMBEDDING_DEVICE       = _env("LOCAL_EMBEDDING_DEVICE",    _cfg(_emb, "local_device", "auto"))
MAX_EMBED_TOKENS             = _env("MAX_EMBED_TOKENS",         _cfg(_emb, "max_embed_tokens", 512), cast=int)
LOCAL_EMBEDDING_MAX_LENGTH   = _env("LOCAL_EMBEDDING_MAX_LENGTH", _cfg(_emb, "local_max_length", MAX_EMBED_TOKENS), cast=int)
LOCAL_EMBEDDING_EFFECTIVE_MAX_LENGTH = min(LOCAL_EMBEDDING_MAX_LENGTH, MAX_EMBED_TOKENS)
LOCAL_EMBEDDING_PATH         = str(Path(EMBEDDING_MODE).expanduser()) if EMBEDDING_MODE.lower() != "ollama" else ""
EMBEDDING_MODEL_NAME         = OLLAMA_EMBEDDING_MODEL if EMBEDDING_MODE.lower() == "ollama" else LOCAL_EMBEDDING_PATH
EMBEDDING_DIM                = _env("EMBEDDING_DIM",             _cfg(_emb, "dim", 1024),                   cast=int)
USE_CUSTOM_DIMENSIONS        = _env("USE_CUSTOM_DIMENSIONS",     _cfg(_emb, "use_custom_dimensions", True), cast=bool)
EMBEDDING_BATCH_SIZE         = _env("EMBEDDING_BATCH_SIZE",      _cfg(_emb, "batch_size", 10),               cast=int)


_embedding_identity_source = OLLAMA_EMBEDDING_MODEL if EMBEDDING_MODE.lower() == "ollama" else Path(LOCAL_EMBEDDING_PATH).name
EMBEDDING_STORAGE_TAG = _normalize_storage_name(
    f"{_embedding_identity_source}_{EMBEDDING_DIM}"
)

BASE_WORKING_DIR = _env("WORKING_DIR", _cfg(_paths, "working_dir", "/home/beau/lightrag/test_rag/test_kg"))
WORKING_DIR = BASE_WORKING_DIR
EMBEDDING_WORKSPACE = EMBEDDING_STORAGE_TAG
GRAPH_PATH = _env("GRAPH_PATH", f"{WORKING_DIR}/graph_chunk_entity_relation.graphml")
EMBEDDING_STORAGE_LOG_PATH = _env(
    "EMBEDDING_STORAGE_LOG_PATH",
    str(Path(WORKING_DIR).expanduser() / "embedding_storage_registry.jsonl"),
)

SELECTED_ENTITY_TYPES = MATH_ENTITIES
DOCUMENTS_DIR    = _env("DOCUMENTS_DIR",     _cfg(_paths, "documents_dir", "/home/beau/lightrag/test_rag"))
DOCUMENT_PATTERN = _env("DOCUMENT_PATTERN",  _cfg(_paths, "document_pattern", "*.txt"))

VLLM_API_BASE   = _env("VLLM_API_BASE",   _cfg(_llm, "api_base",   "http://localhost:8000/v1"))
VLLM_API_KEY    = _env("VLLM_API_KEY",     _cfg(_llm, "api_key",    "token-abcd"))
VLLM_MODEL_NAME = _env("VLLM_MODEL_NAME",  _cfg(_llm, "model_name", "qwen3-14b-fp8"))

MAX_TOKENS      = _env("MAX_TOKENS",       _cfg(_llm, "max_tokens", 12000), cast=int)
LLM_TEMPERATURE = _env("LLM_TEMPERATURE",  _cfg(_llm, "temperature", 0.3),  cast=float)
LLM_TIMEOUT     = _env("LLM_TIMEOUT",      _cfg(_llm, "timeout", 300),      cast=int)

# --- 查询阶段专用 LLM ---
INTENT_LLM_API_BASE   = _env("INTENT_LLM_API_BASE",   _cfg(_intent_llm, "api_base",   VLLM_API_BASE))
INTENT_LLM_API_KEY    = _env("INTENT_LLM_API_KEY",    _cfg(_intent_llm, "api_key",    VLLM_API_KEY))
INTENT_LLM_MODEL_NAME = _env("INTENT_LLM_MODEL_NAME", _cfg(_intent_llm, "model_name", VLLM_MODEL_NAME))
INTENT_MAX_TOKENS     = _env("INTENT_MAX_TOKENS",     _cfg(_intent_llm, "max_tokens", MAX_TOKENS), cast=int)
INTENT_TEMPERATURE    = _env("INTENT_TEMPERATURE",    _cfg(_intent_llm, "temperature", 0.0),        cast=float)
INTENT_TIMEOUT        = _env("INTENT_TIMEOUT",        _cfg(_intent_llm, "timeout",     LLM_TIMEOUT), cast=int)

RAG_ANSWER_LLM_API_BASE   = _env("RAG_ANSWER_LLM_API_BASE",   _cfg(_rag_answer_llm, "api_base",   VLLM_API_BASE))
RAG_ANSWER_LLM_API_KEY    = _env("RAG_ANSWER_LLM_API_KEY",    _cfg(_rag_answer_llm, "api_key",    VLLM_API_KEY))
RAG_ANSWER_LLM_MODEL_NAME = _env("RAG_ANSWER_LLM_MODEL_NAME", _cfg(_rag_answer_llm, "model_name", VLLM_MODEL_NAME))
RAG_ANSWER_MAX_TOKENS     = _env("RAG_ANSWER_MAX_TOKENS",     _cfg(_rag_answer_llm, "max_tokens", MAX_TOKENS), cast=int)
RAG_ANSWER_TEMPERATURE    = _env("RAG_ANSWER_TEMPERATURE",    _cfg(_rag_answer_llm, "temperature", LLM_TEMPERATURE), cast=float)
RAG_ANSWER_TIMEOUT        = _env("RAG_ANSWER_TIMEOUT",        _cfg(_rag_answer_llm, "timeout",     LLM_TIMEOUT), cast=int)

# --- Summary ---
SUMMARY_MAX_TOKENS         = _env("SUMMARY_MAX_TOKENS",         _cfg(_summary, "max_tokens", 500),         cast=int)
SUMMARY_LENGTH_RECOMMENDED = _env("SUMMARY_LENGTH_RECOMMENDED", _cfg(_summary, "length_recommended", 400), cast=int)
SUMMARY_CONTEXT_SIZE       = _env("SUMMARY_CONTEXT_SIZE",       _cfg(_summary, "context_size", 12000),     cast=int)

# --- 文本分块 ---
CHUNK_TOKEN_SIZE            = _env("CHUNK_TOKEN_SIZE",            _cfg(_chunk, "chunk_token_size", 1200),            cast=int)
CHUNK_OVERLAP_TOKEN_SIZE    = _env("CHUNK_OVERLAP_TOKEN_SIZE",    _cfg(_chunk, "chunk_overlap_token_size", 100),     cast=int)
SHARED_CHUNK_INDEX_ENABLED  = _env("SHARED_CHUNK_INDEX_ENABLED", _cfg(_chunk, "shared_chunk_index_enabled", False), cast=bool)
DEFAULT_RECURSIVE_SPLIT_LOGIC = [
    "\n\n",
    "\n",
    "。 ",
    "。",
    "；",
    "，",
    ". ",
    "; ",
    ", ",
    " ",
]
RECURSIVE_CHUNKING_ENABLED = _env(
    "RECURSIVE_CHUNKING_ENABLED",
    _cfg(_chunk_recursive, "enabled", False),
    cast=bool,
)
RECURSIVE_CHUNK_MAX_SIZE = _env(
    "RECURSIVE_CHUNK_MAX_SIZE",
    _cfg(_chunk_recursive, "max_chunk_size", CHUNK_TOKEN_SIZE),
    cast=int,
)
RECURSIVE_CHUNK_MIN_SIZE = _env(
    "RECURSIVE_CHUNK_MIN_SIZE",
    _cfg(_chunk_recursive, "min_chunk_size", max(1, CHUNK_TOKEN_SIZE // 4)),
    cast=int,
)
RECURSIVE_CHUNK_MAX_DEPTH = _env(
    "RECURSIVE_CHUNK_MAX_DEPTH",
    _cfg(_chunk_recursive, "max_depth", 8),
    cast=int,
)
RECURSIVE_CHUNK_LONG_DOC_THRESHOLD_TOKENS = _env(
    "RECURSIVE_CHUNK_LONG_DOC_THRESHOLD_TOKENS",
    _cfg(_chunk_recursive, "long_doc_threshold_tokens", 16000),
    cast=int,
)
RECURSIVE_CHUNK_LONG_DOC_WINDOW_TOKENS = _env(
    "RECURSIVE_CHUNK_LONG_DOC_WINDOW_TOKENS",
    _cfg(_chunk_recursive, "long_doc_window_tokens", 4000),
    cast=int,
)
RECURSIVE_CHUNK_LONG_DOC_OVERLAP_TOKENS = _env(
    "RECURSIVE_CHUNK_LONG_DOC_OVERLAP_TOKENS",
    _cfg(_chunk_recursive, "long_doc_overlap_tokens", 200),
    cast=int,
)
RECURSIVE_CHUNK_SPLIT_LOGIC = _normalize_split_logic(
    os.environ.get("RECURSIVE_CHUNK_SPLIT_LOGIC", _cfg(_chunk_recursive, "split_logic", None)),
    DEFAULT_RECURSIVE_SPLIT_LOGIC,
)

# --- Query ---
TOP_K              = _env("TOP_K",              _cfg(_query, "top_k", 60),              cast=int)
CHUNK_TOP_K        = _env("CHUNK_TOP_K",        _cfg(_query, "chunk_top_k", 16),        cast=int)
KG_CHUNK_RERANK_TOP_K = _env(
    "KG_CHUNK_RERANK_TOP_K",
    _cfg(_query, "kg_chunk_rerank_top_k", 0),
    cast=int,
)
KG_CHUNK_MIN_RERANK_SCORE = _env(
    "KG_CHUNK_MIN_RERANK_SCORE",
    _cfg(_query, "kg_chunk_min_rerank_score", 0.0),
    cast=float,
)
KG_CHUNK_EMBEDDING_SCORE_THRESHOLD = _env(
    "KG_CHUNK_EMBEDDING_SCORE_THRESHOLD",
    _cfg(_query, "kg_chunk_embedding_score_threshold", 0.0),
    cast=float,
)
ENTITY_EMBEDDING_SCORE_THRESHOLD = _env(
    "ENTITY_EMBEDDING_SCORE_THRESHOLD",
    _cfg(_query, "entity_embedding_score_threshold", 0.0),
    cast=float,
)
MAX_ENTITY_TOKENS  = _env("MAX_ENTITY_TOKENS",  _cfg(_query, "max_entity_tokens", 5000),  cast=int)
MAX_RELATION_TOKENS = _env("MAX_RELATION_TOKENS", _cfg(_query, "max_relation_tokens", 6000), cast=int)
MAX_TOTAL_TOKENS   = _env("MAX_TOTAL_TOKENS",   _cfg(_query, "max_total_tokens", 20000),  cast=int)
KG_RERANK_TOP_K    = _env("KG_RERANK_TOP_K",    _cfg(_query, "kg_rerank_top_k", 0),       cast=int)
KG_MIN_RERANK_SCORE = _env(
    "KG_MIN_RERANK_SCORE",
    _cfg(_query, "kg_min_rerank_score", 0.0),
    cast=float,
)

# --- 性能 ---
MAX_PARALLEL_INSERT         = _env("MAX_PARALLEL_INSERT",         _cfg(_perf, "max_parallel_insert", 8),         cast=int)
ENTITY_EXTRACT_MAX_RETRIES  = _env("ENTITY_EXTRACT_MAX_RETRIES", _cfg(_perf, "entity_extract_max_retries", 0),  cast=int)

# --- 实体融合 ---
ENTITY_MERGE_METHOD = _env("ENTITY_MERGE_METHOD", _cfg(_merge, "method", "native_merge")).strip().lower()
if ENTITY_MERGE_METHOD not in {"native_merge", "embedding_merge"}:
    print(f"⚠️ ENTITY_MERGE_METHOD={ENTITY_MERGE_METHOD} 非法，回退为 native_merge")
    ENTITY_MERGE_METHOD = "native_merge"
if os.getenv("AUTO_ENTITY_MERGE_AFTER_BUILD", "false").lower() == "true":
    ENTITY_MERGE_METHOD = "embedding_merge"
AUTO_REBUILD_AFTER_MERGE = _env("AUTO_REBUILD_AFTER_MERGE", _cfg(_merge, "auto_rebuild_after_merge", True), cast=bool)
MERGE_OUTPUT_DIR = _env("MERGE_OUTPUT_DIR", _cfg(_merge, "merge_output_dir", f"{WORKING_DIR}/merge_outputs"))

# --- Modular Naive RAG ---
MODULAR_NAIVE_ENABLED       = _env("MODULAR_NAIVE_ENABLED",       _cfg(_mod, "enabled", True),              cast=bool)
MODULAR_QUERY_REWRITE_ENABLED = _env("MODULAR_QUERY_REWRITE_ENABLED", _cfg(_mod, "query_rewrite_enabled", True), cast=bool)
MODULAR_QUERY_HOOK_ENABLED  = _env("MODULAR_QUERY_HOOK_ENABLED",  _cfg(_mod, "query_hook_enabled", True),   cast=bool)
MODULAR_NAIVE_STRICT_INIT   = _env("MODULAR_NAIVE_STRICT_INIT",   _cfg(_mod, "strict_init", False),         cast=bool)
EMBEDDING_SWITCH_MODE       = _env("EMBEDDING_SWITCH_MODE", _cfg(_mod, "embedding_switch_mode", False), cast=bool)
REBUILD_CONFIRM_ENABLED     = _env("REBUILD_CONFIRM_ENABLED", _cfg(_mod, "rebuild_confirm_enabled", True), cast=bool)
REBUILD_CONFIRM_KEYWORD     = _env("REBUILD_CONFIRM_KEYWORD", _cfg(_mod, "rebuild_confirm_keyword", "YES")).strip() or "YES"
REBUILD_CONFIRM_TIMEOUT_SECONDS = _env(
    "REBUILD_CONFIRM_TIMEOUT_SECONDS",
    _cfg(_mod, "rebuild_confirm_timeout_seconds", 0),
    cast=int,
)
AUTO_REBUILD_ON_MISS_NON_INTERACTIVE = _env(
    "AUTO_REBUILD_ON_MISS_NON_INTERACTIVE",
    _cfg(_mod, "auto_rebuild_on_miss_non_interactive", False),
    cast=bool,
)

# OpenSearch 连接
OPENSEARCH_HOST       = _env("OPENSEARCH_HOST",       _cfg(_os_conn, "host", "127.0.0.1"))
OPENSEARCH_PORT       = _env("OPENSEARCH_PORT",       _cfg(_os_conn, "port", 9200),      cast=int)
OPENSEARCH_USER       = _env("OPENSEARCH_USER",       _cfg(_os_conn, "user", "admin"))
OPENSEARCH_PASSWORD   = _env("OPENSEARCH_PASSWORD",   _cfg(_os_conn, "password", "admin"))
OPENSEARCH_INDEX_BASE = _env("OPENSEARCH_INDEX_NAME", _cfg(_os_conn, "index_name", "math_rag_chunks"))
OPENSEARCH_INDEX_NAME = _ensure_suffix(OPENSEARCH_INDEX_BASE, EMBEDDING_STORAGE_TAG)

# HNSW ANN 向量索引
OPENSEARCH_VECTOR_METHOD     = _env("OPENSEARCH_VECTOR_METHOD",     _cfg(_vec, "method", "hnsw")).strip().lower()
OPENSEARCH_VECTOR_ENGINE     = _env("OPENSEARCH_VECTOR_ENGINE",     _cfg(_vec, "engine", "nmslib")).strip().lower()
OPENSEARCH_VECTOR_SPACE_TYPE = _env("OPENSEARCH_VECTOR_SPACE_TYPE", _cfg(_vec, "space_type", "cosinesimil")).strip().lower()
OPENSEARCH_HNSW_M            = _env("OPENSEARCH_HNSW_M",            _cfg(_vec, "hnsw_m", 24),              cast=int)
OPENSEARCH_HNSW_EF_CONSTRUCTION = _env("OPENSEARCH_HNSW_EF_CONSTRUCTION", _cfg(_vec, "hnsw_ef_construction", 128), cast=int)
OPENSEARCH_HNSW_EF_SEARCH    = _env("OPENSEARCH_HNSW_EF_SEARCH",   _cfg(_vec, "hnsw_ef_search", 128),     cast=int)

# 检索模式
MODULAR_RETRIEVAL_MODE            = _env("MODULAR_RETRIEVAL_MODE",            _cfg(_ret, "mode", "hybrid"))
MODULAR_FULLTEXT_TOP_N            = _env("MODULAR_FULLTEXT_TOP_N",            _cfg(_ret, "fulltext_top_n", 20),            cast=int)
MODULAR_EMBEDDING_TOP_N           = _env("MODULAR_EMBEDDING_TOP_N",           _cfg(_ret, "embedding_top_n", 20),           cast=int)
MODULAR_EMBEDDING_SCORE_THRESHOLD = _env("MODULAR_EMBEDDING_SCORE_THRESHOLD", _cfg(_ret, "embedding_score_threshold", 0.25), cast=float)
MODULAR_RRF_K                     = _env("MODULAR_RRF_K",                     _cfg(_ret, "rrf_k", 60),                     cast=int)
MODULAR_COARSE_TOP_N              = _env("MODULAR_COARSE_TOP_N",              _cfg(_ret, "coarse_top_n", 20),              cast=int)

# Reranker
RERANKER_ENABLED         = _env("RERANKER_ENABLED",         _cfg(_rerank, "enabled", False),                cast=bool)
RERANKER_BACKEND         = _env("RERANKER_BACKEND",         _cfg(_rerank, "backend", "legacy_http"))
RERANKER_URL             = _env("RERANKER_URL",             _cfg(_rerank, "url", ""))
RERANKER_API_KEY         = _env("RERANKER_API_KEY",         _cfg(_rerank, "api_key", ""))
RERANKER_MODEL           = _env("RERANKER_MODEL",           _cfg(_rerank, "model", "bge-reranker-v2-m3"))
RERANKER_TOKENIZER       = _env("RERANKER_TOKENIZER",       _cfg(_rerank, "tokenizer", ""))
RERANKER_INSTRUCTION     = _env(
    "RERANKER_INSTRUCTION",
    _cfg(
        _rerank,
        "instruction",
        "Given a web search query, retrieve relevant passages that answer the query",
    ),
)
RERANKER_TOP_N           = _env("RERANKER_TOP_N",           _cfg(_rerank, "top_n", 10),                    cast=int)
RERANKER_SCORE_THRESHOLD = _env("RERANKER_SCORE_THRESHOLD", _cfg(_rerank, "score_threshold", 0.1),         cast=float)
RERANKER_MAX_LENGTH      = _env("RERANKER_MAX_LENGTH",      _cfg(_rerank, "max_length", 1024),             cast=int)
RERANKER_TIMEOUT         = _env("RERANKER_TIMEOUT",         _cfg(_rerank, "timeout", 10),                  cast=int)

# 二次切块
MODULAR_NAIVE_CHUNK_TOKEN_SIZE         = _env("MODULAR_NAIVE_CHUNK_TOKEN_SIZE",         _cfg(_subchk, "chunk_token_size", 300),         cast=int)
MODULAR_NAIVE_CHUNK_OVERLAP_TOKEN_SIZE = _env("MODULAR_NAIVE_CHUNK_OVERLAP_TOKEN_SIZE", _cfg(_subchk, "chunk_overlap_token_size", 50),  cast=int)
_MODULAR_RECURSIVE_CHUNKING_RAW = _env(
    "MODULAR_RECURSIVE_CHUNKING_ENABLED",
    _cfg(_mod_recursive, "enabled", RECURSIVE_CHUNKING_ENABLED),
    cast=bool,
)
MODULAR_RECURSIVE_CHUNKING_ENABLED = RECURSIVE_CHUNKING_ENABLED or _MODULAR_RECURSIVE_CHUNKING_RAW
MODULAR_RECURSIVE_CHUNK_MAX_SIZE = _env(
    "MODULAR_RECURSIVE_CHUNK_MAX_SIZE",
    _cfg(
        _mod_recursive,
        "max_chunk_size",
        MODULAR_NAIVE_CHUNK_TOKEN_SIZE if MODULAR_NAIVE_CHUNK_TOKEN_SIZE > 0 else CHUNK_TOKEN_SIZE,
    ),
    cast=int,
)
MODULAR_RECURSIVE_CHUNK_MIN_SIZE = _env(
    "MODULAR_RECURSIVE_CHUNK_MIN_SIZE",
    _cfg(_mod_recursive, "min_chunk_size", max(1, MODULAR_RECURSIVE_CHUNK_MAX_SIZE // 4)),
    cast=int,
)
MODULAR_RECURSIVE_CHUNK_MAX_DEPTH = _env(
    "MODULAR_RECURSIVE_CHUNK_MAX_DEPTH",
    _cfg(_mod_recursive, "max_depth", RECURSIVE_CHUNK_MAX_DEPTH),
    cast=int,
)
MODULAR_RECURSIVE_CHUNK_LONG_DOC_THRESHOLD_TOKENS = _env(
    "MODULAR_RECURSIVE_CHUNK_LONG_DOC_THRESHOLD_TOKENS",
    _cfg(
        _mod_recursive,
        "long_doc_threshold_tokens",
        RECURSIVE_CHUNK_LONG_DOC_THRESHOLD_TOKENS,
    ),
    cast=int,
)
MODULAR_RECURSIVE_CHUNK_LONG_DOC_WINDOW_TOKENS = _env(
    "MODULAR_RECURSIVE_CHUNK_LONG_DOC_WINDOW_TOKENS",
    _cfg(_mod_recursive, "long_doc_window_tokens", RECURSIVE_CHUNK_LONG_DOC_WINDOW_TOKENS),
    cast=int,
)
MODULAR_RECURSIVE_CHUNK_LONG_DOC_OVERLAP_TOKENS = _env(
    "MODULAR_RECURSIVE_CHUNK_LONG_DOC_OVERLAP_TOKENS",
    _cfg(_mod_recursive, "long_doc_overlap_tokens", RECURSIVE_CHUNK_LONG_DOC_OVERLAP_TOKENS),
    cast=int,
)
MODULAR_RECURSIVE_CHUNK_SPLIT_LOGIC = _normalize_split_logic(
    os.environ.get(
        "MODULAR_RECURSIVE_CHUNK_SPLIT_LOGIC",
        _cfg(_mod_recursive, "split_logic", RECURSIVE_CHUNK_SPLIT_LOGIC),
    ),
    RECURSIVE_CHUNK_SPLIT_LOGIC,
)

# Small2Big
MODULAR_ENABLE_SMALL2BIG = _env("MODULAR_ENABLE_SMALL2BIG", _cfg(_s2b, "enabled", True), cast=bool)
MODULAR_SMALL2BIG_PREV   = _env("MODULAR_SMALL2BIG_PREV",   _cfg(_s2b, "prev", 1),      cast=int)
MODULAR_SMALL2BIG_NEXT   = _env("MODULAR_SMALL2BIG_NEXT",   _cfg(_s2b, "next", 1),      cast=int)

# 上下文格式
MODULAR_CONTEXT_FORMAT = _env("MODULAR_CONTEXT_FORMAT", _cfg(_mod, "context_format", "simple"))

# QA 例题库
MODULAR_QA_ENABLED        = _env("MODULAR_QA_ENABLED",        _cfg(_qa, "enabled", False),          cast=bool)
OPENSEARCH_QA_INDEX_BASE  = _env("OPENSEARCH_QA_INDEX_NAME",  _cfg(_qa, "index_name", "math_rag_qa"))
OPENSEARCH_QA_INDEX_NAME  = _ensure_suffix(OPENSEARCH_QA_INDEX_BASE, EMBEDDING_STORAGE_TAG)
MODULAR_QA_TOP_N          = _env("MODULAR_QA_TOP_N",          _cfg(_qa, "top_n", 3),                cast=int)
MODULAR_QA_RETRIEVAL_MODE = _env("MODULAR_QA_RETRIEVAL_MODE", _cfg(_qa, "retrieval_mode", MODULAR_RETRIEVAL_MODE))
MODULAR_QA_DATA_PATH      = _env("MODULAR_QA_DATA_PATH",      _cfg(_qa, "data_path", ""))

# ==============================================================================
# vLLM LLM 函数（OpenAI 兼容接口）
# ==============================================================================

async def llm_model_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list | None = None,
    keyword_extraction: bool = False,
    **kwargs
) -> str:
    """
    vLLM 模型调用函数（OpenAI 兼容接口）
    
    参考官方实现：直接返回 openai_complete_if_cache 的结果
    
    参数：
        prompt: 用户提示词
        system_prompt: 系统提示词
        history_messages: 历史消息
        keyword_extraction: 是否进行关键词提取（可选，未使用）
        **kwargs: 其他参数
    
    返回：
        LLM 生成的文本
    """
    return await llm_model_func_with_profile(
        prompt,
        model_name=VLLM_MODEL_NAME,
        api_key=VLLM_API_KEY,
        base_url=VLLM_API_BASE,
        max_tokens=MAX_TOKENS,
        default_temperature=LLM_TEMPERATURE,
        system_prompt=system_prompt,
        history_messages=history_messages,
        keyword_extraction=keyword_extraction,
        **kwargs
    )


async def llm_model_func_with_profile(
    prompt: str,
    *,
    model_name: str,
    api_key: str,
    base_url: str,
    max_tokens: int,
    default_temperature: float,
    system_prompt: str | None = None,
    history_messages: list | None = None,
    keyword_extraction: bool = False,
    **kwargs,
) -> str:
    """
    按指定 profile 调用 OpenAI 兼容接口。
    用于在不同阶段切换不同 LLM 参数（如意图识别/回答生成）。
    """
    temperature = kwargs.pop("temperature", default_temperature)
    _ = keyword_extraction
    return await openai_complete_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=api_key,
        base_url=base_url,
        max_tokens=max_tokens,
        temperature=temperature,
        **kwargs
    )


async def modular_naive_query_rewrite(
    query: str, query_param=None, global_config=None
) -> str:
    """
    仅用于 LightRAG 内部 naive 分支的检索改写。
    """
    if not MODULAR_QUERY_REWRITE_ENABLED:
        return query
    system_prompt = str(
        MATH_PROMPTS.get("modular_naive_query_rewrite_system_prompt", "")
    ).strip()
    user_prompt_tpl = str(
        MATH_PROMPTS.get("modular_naive_query_rewrite_user_prompt", "")
    ).strip()
    if not system_prompt or not user_prompt_tpl:
        return query
    try:
        user_prompt = user_prompt_tpl.format(query=query)
    except Exception:
        return query
    try:
        rewritten = await llm_model_func(
            user_prompt,
            system_prompt=system_prompt,
            history_messages=[],
            temperature=0.0,
        )
    except Exception:
        return query
    result = str(rewritten or "").strip()
    return result or query


def _build_lightrag_rerank_model_func():
    """
    构建 LightRAG 可用的异步 rerank 函数。
    复用 modular_rag 的 RerankerService 配置，统一 naive 与 KG 的精排行为。
    """
    if not (RERANKER_ENABLED and str(RERANKER_URL).strip()):
        return None

    try:
        from modular_rag.models import RerankerService  # type: ignore
    except Exception as e:
        print(f"⚠️ 无法加载 RerankerService，LightRAG rerank 将禁用: {e}")
        return None

    reranker_cfg = {
        "enabled": RERANKER_ENABLED,
        "backend": RERANKER_BACKEND,
        "url": RERANKER_URL,
        "api_key": RERANKER_API_KEY,
        "model": RERANKER_MODEL,
        "tokenizer": RERANKER_TOKENIZER,
        "instruction": RERANKER_INSTRUCTION,
        "top_n": RERANKER_TOP_N,
        "score_threshold": RERANKER_SCORE_THRESHOLD,
        "max_length": RERANKER_MAX_LENGTH,
        "timeout": RERANKER_TIMEOUT,
    }
    service = RerankerService(reranker_cfg)

    async def _rerank_model_func(
        query: str, documents: list[str], top_n: int | None = None, **kwargs
    ) -> list[dict]:
        if not query or not documents:
            return []

        max_length = int(kwargs.get("max_length", RERANKER_MAX_LENGTH))
        scored = await asyncio.to_thread(service.predict, query, documents, max_length)
        if not isinstance(scored, list):
            return []

        scored = sorted(
            [s for s in scored if isinstance(s, dict) and "index" in s],
            key=lambda x: float(x.get("relevance_score", 0.0)),
            reverse=True,
        )
        keep_n = int(top_n) if top_n is not None else int(RERANKER_TOP_N)
        if keep_n > 0:
            scored = scored[:keep_n]
        return scored

    return _rerank_model_func


# ==============================================================================
# Embedding 函数（支持 Ollama / 本地 SFT 模型）
# ==============================================================================

@wrap_embedding_func_with_attrs(
    embedding_dim=EMBEDDING_DIM,
    max_token_size=MAX_EMBED_TOKENS,
    model_name=EMBEDDING_MODEL_NAME
)
async def embedding_func(texts: list[str]) -> np.ndarray:
    """
    Embedding 函数（批量处理 + 自定义维度支持）
    
    参考官方实现：使用装饰器 @wrap_embedding_func_with_attrs 添加元数据
    
    功能：
    1. 批量处理：将大量文本分批处理，避免单次请求过大
    2. 双模式支持：Ollama HTTP API 或本地路径模型推理
    3. 自定义维度：按配置裁剪维度（若启用）
    4. 自动验证：验证返回的向量数量和维度
    
    支持自定义维度的模型：
    - qwen3-embedding:0.6b (128-1024，推荐 512)
    - qwen3-embedding:0.3b (128-1024)
    
    固定维度模型（不支持自定义）：
    - bge-m3:latest (1024)
    - nomic-embed-text (768)
    - mxbai-embed-large (1024)
    
    参数：
        texts: 要 embed 的文本列表
        
    返回：
        numpy 数组，形状为 (len(texts), embedding_dim)
    """
    mode = EMBEDDING_MODE.lower()
    if mode == "ollama":
        return await _embedding_via_ollama(texts)

    # 其余情况按本地模型路径处理
    return await _embedding_via_local_model(texts)


@lru_cache(maxsize=1)
def _load_local_embedding_model(model_path: str):
    """惰性加载本地 embedding 模型，仅初始化一次。"""
    global _LOCAL_EMBED_TOKENIZER, _LOCAL_EMBED_MODEL, _LOCAL_EMBED_DEVICE
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as e:
        raise ImportError(
            "本地 embedding 模式需要安装依赖：pip install torch transformers"
        ) from e

    resolved_path = str(Path(model_path).expanduser())
    if not Path(resolved_path).exists():
        raise FileNotFoundError(f"本地 embedding 模型路径不存在: {resolved_path}")

    # 兼容部分 tokenizer 的 regex 问题（如 Mistral 家族）
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            resolved_path,
            trust_remote_code=True,
            fix_mistral_regex=True,
        )
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(
            resolved_path,
            trust_remote_code=True
        )
    model = AutoModel.from_pretrained(
        resolved_path,
        trust_remote_code=True
    )

    # 设备选择：优先使用用户指定，其次自动检测
    if LOCAL_EMBEDDING_DEVICE == "auto":
        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability()
            capability_tag = f"sm_{capability[0]}{capability[1]}"
            supported_arch = set(torch.cuda.get_arch_list())
            if capability_tag in supported_arch:
                device = "cuda"
            else:
                print(
                    f"⚠️ 检测到 GPU 架构 {capability_tag}，当前 PyTorch CUDA 构建不支持；自动回退到 CPU 推理。"
                )
                print(
                    "   如需 GPU 推理，请升级到支持当前显卡架构的 PyTorch 版本。"
                )
                device = "cpu"
        else:
            device = "cpu"
    else:
        device = LOCAL_EMBEDDING_DEVICE

    model = model.to(device)
    model.eval()
    _LOCAL_EMBED_TOKENIZER = tokenizer
    _LOCAL_EMBED_MODEL = model
    _LOCAL_EMBED_DEVICE = device
    return tokenizer, model, device


def release_local_embedding_resources(*, verbose: bool = False) -> None:
    """释放本地 embedding 模型与 CUDA 缓存，便于长流程结束后回收显存。"""
    global _LOCAL_EMBED_TOKENIZER, _LOCAL_EMBED_MODEL, _LOCAL_EMBED_DEVICE
    if EMBEDDING_MODE.lower() == "ollama":
        return

    try:
        if _LOCAL_EMBED_MODEL is not None:
            try:
                _LOCAL_EMBED_MODEL.to("cpu")
            except Exception:
                pass

        _LOCAL_EMBED_TOKENIZER = None
        _LOCAL_EMBED_MODEL = None
        _LOCAL_EMBED_DEVICE = ""
        _load_local_embedding_model.cache_clear()

        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass

        if verbose:
            print("✓ 本地 embedding 资源已释放（模型卸载 + CUDA cache 清理）")
    except Exception as e:
        if verbose:
            print(f"[warn] 本地 embedding 资源释放失败: {e}")


def _mean_pooling(last_hidden_state, attention_mask):
    """按 attention_mask 做 mean pooling。"""
    import torch

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked_embeddings = last_hidden_state * mask
    sum_embeddings = torch.sum(masked_embeddings, dim=1)
    sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


async def _embedding_via_local_model(texts: list[str]) -> np.ndarray:
    """本地路径模型推理（SFT embedding 模型）。"""
    import torch
    import torch.nn.functional as F

    all_embeddings = []
    total_texts = len(texts)
    batch_size = EMBEDDING_BATCH_SIZE
    model_path = str(Path(EMBEDDING_MODE).expanduser())

    tokenizer, embed_model, device = _load_local_embedding_model(model_path)

    # 显示配置信息（仅首次调用时）
    if not hasattr(embedding_func, "_config_shown"):
        print(f"\n📊 Local Embedding 配置:")
        print(f"  - 模式: local_path")
        print(f"  - 路径: {model_path}")
        print(f"  - 设备: {device}")
        print(f"  - 最大长度(配置): {LOCAL_EMBEDDING_MAX_LENGTH}")
        print(f"  - 最大长度(实际): {LOCAL_EMBEDDING_EFFECTIVE_MAX_LENGTH}")
        print(f"  - 维度: {EMBEDDING_DIM}")
        print(f"  - 自定义维度: {'启用' if USE_CUSTOM_DIMENSIONS else '禁用'}")
        print(f"  - 批量大小: {batch_size}")
        embedding_func._config_shown = True

    try:
        for batch_idx, i in enumerate(range(0, total_texts, batch_size)):
            batch_texts = texts[i:i + batch_size]
            batch_num = batch_idx + 1
            total_batches = (total_texts + batch_size - 1) // batch_size

            if total_batches > 1:
                print(f"  Embedding 批次 {batch_num}/{total_batches}: {len(batch_texts)} 个文本")

            encoded = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=LOCAL_EMBEDDING_EFFECTIVE_MAX_LENGTH,
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}

            # 推理模式，避免梯度与额外显存开销
            with torch.inference_mode():
                outputs = embed_model(**encoded)
                # 兼容常见 embedding 输出格式
                if hasattr(outputs, "sentence_embedding"):
                    embeddings = outputs.sentence_embedding
                elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                    embeddings = outputs.pooler_output
                elif hasattr(outputs, "last_hidden_state"):
                    embeddings = _mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
                else:
                    raise ValueError("本地 embedding 模型输出缺少可用向量字段（sentence_embedding/pooler_output/last_hidden_state）")

                embeddings = F.normalize(embeddings, p=2, dim=1)

            if USE_CUSTOM_DIMENSIONS:
                if embeddings.shape[1] < EMBEDDING_DIM:
                    raise ValueError(
                        f"模型原始维度 {embeddings.shape[1]} 小于 EMBEDDING_DIM={EMBEDDING_DIM}，无法裁剪到目标维度"
                    )
                embeddings = embeddings[:, :EMBEDDING_DIM]

            all_embeddings.append(embeddings.detach().cpu().numpy().astype(np.float32))

        result = np.vstack(all_embeddings) if all_embeddings else np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        actual_count = result.shape[0]
        if actual_count != len(texts):
            raise ValueError(f"向量数量不匹配: 期望 {len(texts)}，实际 {actual_count}")
        if USE_CUSTOM_DIMENSIONS and result.shape[1] != EMBEDDING_DIM:
            raise ValueError(f"维度不匹配: 期望 {EMBEDDING_DIM}，实际 {result.shape[1]}")
        return result
    except Exception as e:
        print(f"\n❌ 本地 embedding 错误: {e}")
        print(f"   输入文本数量: {len(texts)}")
        print(f"   配置信息:")
        print(f"     - 模式: local_path")
        print(f"     - 路径: {model_path}")
        print(f"     - 设备: {device}")
        print(f"     - 最大长度(配置): {LOCAL_EMBEDDING_MAX_LENGTH}")
        print(f"     - 最大长度(实际): {LOCAL_EMBEDDING_EFFECTIVE_MAX_LENGTH}")
        print(f"     - 维度: {EMBEDDING_DIM}")
        print(f"     - 自定义维度: {USE_CUSTOM_DIMENSIONS}")
        print(f"\n   建议:")
        print("   1. 检查模型路径是否包含 tokenizer/model 配置文件")
        print("   2. 安装依赖: pip install torch transformers")
        print("   3. 如显存不足，设置 LOCAL_EMBEDDING_DEVICE=cpu")
        raise


async def _embedding_via_ollama(texts: list[str]) -> np.ndarray:
    """Ollama API embedding。"""
    import aiohttp

    all_embeddings = []
    total_texts = len(texts)
    batch_size = EMBEDDING_BATCH_SIZE  # 使用全局配置

    # 与本地 embedding 分支保持一致：空输入返回二维空数组
    if total_texts == 0:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    # 显示配置信息（仅首次调用时）
    if not hasattr(embedding_func, "_config_shown"):
        print(f"\n📊 Ollama Embedding 配置:")
        print(f"  - 模式: ollama")
        print(f"  - 模型: {OLLAMA_EMBEDDING_MODEL}")
        print(f"  - 维度: {EMBEDDING_DIM}")
        print(f"  - 自定义维度: {'启用' if USE_CUSTOM_DIMENSIONS else '禁用'}")
        print(f"  - 批量大小: {batch_size}")
        print(f"  - 主机: {OLLAMA_HOST}")
        embedding_func._config_shown = True
    
    try:
        # 分批处理
        for batch_idx, i in enumerate(range(0, total_texts, batch_size)):
            batch_texts = texts[i:i + batch_size]
            batch_num = batch_idx + 1
            total_batches = (total_texts + batch_size - 1) // batch_size
            
            # 如果有多批，显示进度
            if total_batches > 1:
                print(f"  Embedding 批次 {batch_num}/{total_batches}: {len(batch_texts)} 个文本")
            
            # 构建请求 payload
            payload = {
                "model": OLLAMA_EMBEDDING_MODEL,
                "input": batch_texts
            }
            
            # 如果启用自定义维度，添加 dimensions 参数
            if USE_CUSTOM_DIMENSIONS:
                payload["dimensions"] = EMBEDDING_DIM
            
            # 调用 Ollama API
            url = f"{OLLAMA_HOST}/api/embed"
            
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=60)) as response:
                    if response.status == 200:
                        data = await response.json()
                        batch_embeddings = data["embeddings"]
                        all_embeddings.extend(batch_embeddings)
                    else:
                        error_text = await response.text()
                        raise ValueError(
                            f"Ollama API 请求失败 (状态码 {response.status}): {error_text[:200]}"
                        )
        
        # 转换为 numpy 数组
        result = np.array(all_embeddings, dtype=np.float32)
        
        # 验证返回的向量数量和维度
        if len(result.shape) == 2:
            actual_count = result.shape[0]
            actual_dim = result.shape[1]
            expected_count = len(texts)
            
            # 验证向量数量
            if actual_count != expected_count:
                raise ValueError(
                    f"向量数量不匹配: 期望 {expected_count}，实际 {actual_count}"
                )
            
            # 验证维度（如果使用自定义维度）
            if USE_CUSTOM_DIMENSIONS and actual_dim != EMBEDDING_DIM:
                raise ValueError(
                    f"维度不匹配: 期望 {EMBEDDING_DIM}，实际 {actual_dim}"
                )
        else:
            raise ValueError(
                f"Ollama 返回向量格式异常，期望二维数组，实际 shape={result.shape}"
            )
        
        return result
        
    except Exception as e:
        print(f"\n❌ Ollama embedding 错误: {e}")
        print(f"   输入文本数量: {len(texts)}")
        print(f"   配置信息:")
        print(f"     - 模式: ollama")
        print(f"     - 模型: {OLLAMA_EMBEDDING_MODEL}")
        print(f"     - 维度: {EMBEDDING_DIM}")
        print(f"     - 自定义维度: {USE_CUSTOM_DIMENSIONS}")
        print(f"     - 批量大小: {batch_size}")
        print(f"\n   建议:")
        print(f"   1. 检查 Ollama 服务: curl {OLLAMA_HOST}/api/version")
        print(f"   2. 检查模型: ollama list | grep {OLLAMA_EMBEDDING_MODEL}")
        print(f"   3. 测试模型: python diagnose_ollama_api.py")
        print(f"   4. 如果使用不支持自定义维度的模型，设置 USE_CUSTOM_DIMENSIONS=false")
        raise


# ==============================================================================
# 初始化 LightRAG
# ==============================================================================

async def initialize_rag():
    """
    初始化 LightRAG 实例（异步函数）
    
    配置说明：
        - LLM 推理：vLLM 本地在线推理（OpenAI 兼容接口）
        - Embedding：Ollama 或本地路径模型推理
        - 上下文窗口：36K 优化配置（max-model-len=36864）
    
    ⚠️ 注意：
        - 这是一个异步函数，必须使用 await 调用
        - 会自动调用 rag.initialize_storages() 初始化存储
    
    返回：
        配置好并已初始化的 LightRAG 实例
    
    使用示例：
        import asyncio
        from run_math_lightrag import initialize_rag
        
        async def my_app():
            rag = await initialize_rag()
            rag.insert(["文本内容..."])
            result = rag.query("问题")
            return result
        
        asyncio.run(my_app())
    """
    print(f"\n{'='*70}")
    print(f"初始化 Math LightRAG")
    print(f"{'='*70}")
    
    # 显示配置信息
    print(f"\n📊 模型配置:")
    print(f"  - LLM 推理: vLLM 本地服务")
    print(f"    └─ 地址: {VLLM_API_BASE}")
    print(f"    └─ 模型: {VLLM_MODEL_NAME}")
    print(f"    └─ 上下文窗口: 36864 tokens (优化配置: {MAX_TOKENS})")
    print(f"    └─ 温度系数: {LLM_TEMPERATURE}")
    
    if EMBEDDING_MODE.lower() == "ollama":
        print(f"\n  - Embedding: Ollama 本地服务")
        print(f"    └─ 模式: {EMBEDDING_MODE}")
        print(f"    └─ 地址: {OLLAMA_HOST}")
        print(f"    └─ 模型: {OLLAMA_EMBEDDING_MODEL}")
        print(f"    └─ 维度: {EMBEDDING_DIM}")
    else:
        print(f"\n  - Embedding: 本地路径模型推理")
        print(f"    └─ 模式: {EMBEDDING_MODE}")
        print(f"    └─ 路径: {LOCAL_EMBEDDING_PATH}")
        print(f"    └─ 设备: {LOCAL_EMBEDDING_DEVICE}")
        print(f"    └─ 最大长度(配置): {LOCAL_EMBEDDING_MAX_LENGTH}")
        print(f"    └─ 最大长度(实际): {LOCAL_EMBEDDING_EFFECTIVE_MAX_LENGTH}")
        print(f"    └─ 维度: {EMBEDDING_DIM}")
        if LOCAL_EMBEDDING_PATH and not Path(LOCAL_EMBEDDING_PATH).exists():
            print(f"    ⚠️ 路径不存在: {LOCAL_EMBEDDING_PATH}")
    
    # 确保存储目录存在
    Path(WORKING_DIR).mkdir(parents=True, exist_ok=True)

    # 记录 embedding -> 存储映射，便于多模型并存追踪
    try:
        registry_path = Path(EMBEDDING_STORAGE_LOG_PATH).expanduser()
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        registry_record = {
            "embedding_mode": EMBEDDING_MODE,
            "embedding_model_name": EMBEDDING_MODEL_NAME,
            "embedding_dim": EMBEDDING_DIM,
            "storage_tag": EMBEDDING_STORAGE_TAG,
            "workspace": EMBEDDING_WORKSPACE,
            "working_dir": WORKING_DIR,
            "graph_path": GRAPH_PATH,
            "opensearch_doc_index": OPENSEARCH_INDEX_NAME,
            "opensearch_qa_index": OPENSEARCH_QA_INDEX_NAME,
        }
        with open(registry_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(registry_record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"⚠️ embedding 存储映射日志写入失败: {e}")
    
    # 数学提示词已内置实体类型说明
    print(f"✓ 使用数学领域提示词（实体类型说明已内置）")
    prompt.PROMPTS.update(MATH_PROMPTS)
    
    # 配置 vLLM OpenAI 兼容接口（用于 LLM 推理）
    os.environ["OPENAI_API_KEY"] = VLLM_API_KEY
    os.environ["OPENAI_BASE_URL"] = VLLM_API_BASE
    
    def _math_chunking_func(
        tokenizer,
        content: str,
        split_by_character: str | None = None,
        split_by_character_only: bool = False,
        chunk_overlap_token_size: int = 100,
        chunk_token_size: int = 1200,
    ) -> list[dict]:
        if not RECURSIVE_CHUNKING_ENABLED:
            return chunking_by_token_size(
                tokenizer,
                content,
                split_by_character,
                split_by_character_only,
                chunk_overlap_token_size,
                chunk_token_size,
            )

        # 保留 LightRAG 兼容路径：若显式要求字符切分，沿用原逻辑
        if split_by_character or split_by_character_only:
            return chunking_by_token_size(
                tokenizer,
                content,
                split_by_character,
                split_by_character_only,
                chunk_overlap_token_size,
                chunk_token_size,
            )

        effective_max = max(1, min(RECURSIVE_CHUNK_MAX_SIZE, int(chunk_token_size)))
        effective_min = max(1, min(RECURSIVE_CHUNK_MIN_SIZE, effective_max))
        pieces = recursive_chunk_text(
            content,
            max_chunk_size=effective_max,
            min_chunk_size=effective_min,
            separators=RECURSIVE_CHUNK_SPLIT_LOGIC,
            max_depth=max(1, RECURSIVE_CHUNK_MAX_DEPTH),
            long_doc_threshold_tokens=max(1, RECURSIVE_CHUNK_LONG_DOC_THRESHOLD_TOKENS),
            long_doc_window_tokens=max(1, RECURSIVE_CHUNK_LONG_DOC_WINDOW_TOKENS),
            long_doc_overlap_tokens=max(0, RECURSIVE_CHUNK_LONG_DOC_OVERLAP_TOKENS),
            fallback_overlap=max(0, int(chunk_overlap_token_size)),
        )

        chunks: list[dict] = []
        for idx, piece in enumerate(pieces):
            text = str(piece or "").strip()
            if not text:
                continue
            chunks.append(
                {
                    "tokens": len(tokenizer.encode(text)),
                    "content": text,
                    "chunk_order_index": idx,
                }
            )
        return chunks

    # 构建 LightRAG 可用 reranker（用于 chunk 以及 KG 实体/关系候选精排）
    lightrag_rerank_model_func = _build_lightrag_rerank_model_func()

    # 初始化 LightRAG（参考官方实现）
    rag = LightRAG(
        working_dir=WORKING_DIR,
        workspace=EMBEDDING_WORKSPACE,
        # LLM 配置（vLLM 本地推理）
        llm_model_func=llm_model_func,  # 直接传递函数
        llm_model_max_async=MAX_PARALLEL_INSERT,
        # LLM 超时配置（Worker 超时 = llm_timeout × 2）
        default_llm_timeout=LLM_TIMEOUT,
        # 实体抽取异常重试（实体>0 但关系==0 时触发）
        entity_extract_max_retries=ENTITY_EXTRACT_MAX_RETRIES,
        # Summary 配置（36K 窗口优化）
        summary_max_tokens=SUMMARY_MAX_TOKENS,
        summary_length_recommended=SUMMARY_LENGTH_RECOMMENDED,
        summary_context_size=SUMMARY_CONTEXT_SIZE,
        # 文本分块配置
        chunk_token_size=CHUNK_TOKEN_SIZE,
        chunk_overlap_token_size=CHUNK_OVERLAP_TOKEN_SIZE,
        chunking_func=_math_chunking_func,
        # Embedding 配置（Ollama / 本地模型路径推理）
        embedding_func=embedding_func,  # 直接传递装饰后的函数
        # Rerank 配置（为空则保持 LightRAG 原生行为）
        rerank_model_func=lightrag_rerank_model_func,
        min_rerank_score=max(0.0, float(RERANKER_SCORE_THRESHOLD)),
        # 实体类型配置
        addon_params={
            "entity_types": SELECTED_ENTITY_TYPES,
            # KG chunk rerank top_n for merged chunk context (local/global/hybrid/mix)
            "kg_chunk_rerank_top_k": max(0, int(KG_CHUNK_RERANK_TOP_K)),
            # KG chunk rerank min score threshold for merged chunk context
            "kg_chunk_min_rerank_score": max(0.0, float(KG_CHUNK_MIN_RERANK_SCORE)),
            # KG chunk embedding score threshold (internal chunks_vdb retrieval)
            "kg_chunk_embedding_score_threshold": max(
                0.0, float(KG_CHUNK_EMBEDDING_SCORE_THRESHOLD)
            ),
            # KG entity embedding score threshold (entity retrieval only)
            "entity_embedding_score_threshold": max(
                0.0, float(ENTITY_EMBEDDING_SCORE_THRESHOLD)
            ),
            # KG 实体/关系检索专用 rerank 参数（与 modular_naive.reranker 解耦）
            "kg_rerank_top_k": max(0, int(KG_RERANK_TOP_K)),
            "kg_min_rerank_score": max(0.0, float(KG_MIN_RERANK_SCORE)),
        }
    )
    
    # ⚠️ 重要：初始化存储后端（必须在使用前调用）
    await rag.initialize_storages()
    
    # 显示完整配置信息
    stage_name = "统一数学实体类型"
    
    print(f"\n{'='*70}")
    print(f"✓ LightRAG 初始化完成")
    print(f"{'='*70}")
    
    print(f"\n📚 数学教育配置:")
    print(f"  - 实体类型方案: {stage_name}")
    print(f"  - 实体类型数量: {len(SELECTED_ENTITY_TYPES)}")
    print(f"  - 实体类型说明: 已内置")
    print(f"  - 工作目录: {WORKING_DIR}")
    print(f"  - Embedding Workspace: {EMBEDDING_WORKSPACE}")
    print(f"  - 存储映射日志: {EMBEDDING_STORAGE_LOG_PATH}")
    
    print(f"\n⚙️  36K 窗口优化配置:")
    print(f"  - LLM Max Tokens: {MAX_TOKENS}")
    print(f"  - LLM Temperature: {LLM_TEMPERATURE}")
    print(f"  - Summary Max Tokens: {SUMMARY_MAX_TOKENS}")
    print(f"  - Summary Length Recommended: {SUMMARY_LENGTH_RECOMMENDED}")
    print(f"  - Summary Context Size: {SUMMARY_CONTEXT_SIZE}")
    print(f"  - Query Max Entity Tokens: {MAX_ENTITY_TOKENS}")
    print(f"  - Query Max Relation Tokens: {MAX_RELATION_TOKENS}")
    print(f"  - Query Max Total Tokens: {MAX_TOTAL_TOKENS}")
    
    print(f"\n📄 文本分块配置:")
    if RECURSIVE_CHUNKING_ENABLED:
        print("  - 模式: 递归切块（KG 主切块）")
        print(f"  - 最大块: {RECURSIVE_CHUNK_MAX_SIZE} tokens")
        print(f"  - 最小块: {RECURSIVE_CHUNK_MIN_SIZE} tokens")
        print(f"  - 最大递归深度: {RECURSIVE_CHUNK_MAX_DEPTH}")
        print(
            f"  - 长文档保护: threshold={RECURSIVE_CHUNK_LONG_DOC_THRESHOLD_TOKENS}, "
            f"window={RECURSIVE_CHUNK_LONG_DOC_WINDOW_TOKENS}, "
            f"overlap={RECURSIVE_CHUNK_LONG_DOC_OVERLAP_TOKENS}"
        )
        print(f"  - 分割逻辑: {' | '.join(RECURSIVE_CHUNK_SPLIT_LOGIC)}")
    else:
        print("  - 模式: 固定窗口切块（默认）")
        print(f"  - Chunk Token Size: {CHUNK_TOKEN_SIZE} tokens/块")
        print(f"  - Chunk Overlap Size: {CHUNK_OVERLAP_TOKEN_SIZE} tokens 重叠")
        print(f"  - 重叠比例: {CHUNK_OVERLAP_TOKEN_SIZE/CHUNK_TOKEN_SIZE*100:.1f}%")
    
    print(f"\n🚀 性能配置:")
    print(f"  - 并行插入数: {MAX_PARALLEL_INSERT}")
    print(f"  - LLM 超时: {LLM_TIMEOUT}s (Worker: {LLM_TIMEOUT * 2}s)")
    print(f"  - 抽取异常重试: {ENTITY_EXTRACT_MAX_RETRIES} 次 (实体>0 关系==0 时触发)")
    print(f"  - Top K: {TOP_K}")
    print(f"  - Chunk Top K: {CHUNK_TOP_K}")
    print(
        f"  - KG Chunk Rerank Top K: "
        f"{KG_CHUNK_RERANK_TOP_K if KG_CHUNK_RERANK_TOP_K > 0 else 'follow chunk_top_k'}"
    )
    print(
        f"  - KG Chunk Min Rerank Score: {KG_CHUNK_MIN_RERANK_SCORE}"
    )
    print(
        f"  - KG Chunk Embedding Score Threshold: {KG_CHUNK_EMBEDDING_SCORE_THRESHOLD}"
    )
    print(
        f"  - Entity Embedding Score Threshold: {ENTITY_EMBEDDING_SCORE_THRESHOLD}"
    )
    print(f"  - KG Rerank Top K: {KG_RERANK_TOP_K if KG_RERANK_TOP_K > 0 else 'follow top_k'}")
    print(f"  - KG Min Rerank Score: {KG_MIN_RERANK_SCORE}")
    
    print(f"\n📂 文档加载配置:")
    print(f"  - 文档目录: {DOCUMENTS_DIR}")
    print(f"  - 文件类型: {DOCUMENT_PATTERN}")
    print(f"\n🗂️  OpenSearch 索引配置:")
    print(f"  - doc index base: {OPENSEARCH_INDEX_BASE}")
    print(f"  - qa  index base: {OPENSEARCH_QA_INDEX_BASE}")
    print(f"  - doc index: {OPENSEARCH_INDEX_NAME}")
    print(f"  - qa  index: {OPENSEARCH_QA_INDEX_NAME}")
    
    print(f"\n{'='*70}\n")
    
    return rag


# ==============================================================================
# Modular Naive RAG 初始化
# ==============================================================================


def _load_qa_data(path: str) -> list[dict]:
    """从 JSONL 文件加载 QA 数据。每行一个 JSON 对象 {"question": ..., "answer": ..., "category": ...}"""
    import json as _json
    records: list[dict] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = _json.loads(line)
                if obj.get("question"):
                    records.append(obj)
    except Exception as e:
        print(f"  [QA] Failed to load QA data from {path}: {e}")
    return records


def _build_qa_context_hook(mnr: ModularNaiveRAG):
    """创建 QA 上下文 hook 函数（闭包），挂载到 LightRAG 实例。

    返回的 async 函数签名: async (query: str) -> str
    在 operate.py 的 naive_query / kg_query 中被调用，将检索到的
    QA 例题格式化后追加到 LLM 上下文。
    """
    from math_prompt import MATH_PROMPTS

    section_tpl = MATH_PROMPTS["qa_context_section"]
    item_tpl = MATH_PROMPTS["qa_example_item"]

    async def _qa_context_func(query: str) -> str:
        hits = await mnr.retrieve_qa(query)
        if not hits:
            return ""
        items: list[str] = []
        for i, hit in enumerate(hits):
            src = hit.get("_source", {})
            question = str(src.get("knowledge_content", "")).strip()
            answer = str(src.get("answer", "")).strip()
            if not question:
                continue
            items.append(
                item_tpl.format(index=i + 1, question=question, answer=answer)
            )
        if not items:
            return ""
        return section_tpl.format(qa_examples="\n".join(items)).strip()

    return _qa_context_func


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


async def _ensure_embedding_rebuild_if_miss(
    rag: LightRAG, mnr: ModularNaiveRAG | None, *, vector_only: bool = False
) -> dict:
    """检查当前 embedding 是否命中；未命中时重建当前 embedding 的索引入口。"""
    lightrag_chunk_count = _count_lightrag_text_chunks(rag)
    lightrag_hit = lightrag_chunk_count > 0

    modular_hit = True
    modular_doc_count = -1
    doc_index_exists = False
    qa_index_exists = False
    qa_doc_count = -1
    if mnr is not None:
        status = mnr.get_status()
        modular_doc_count = int(status.get("doc_count", 0))
        modular_hit = modular_doc_count > 0
        try:
            doc_index_exists = bool(mnr.os_service.index_exists(OPENSEARCH_INDEX_NAME))
            qa_index_exists = bool(
                mnr.os_service.index_exists(OPENSEARCH_QA_INDEX_NAME)
            )
            if MODULAR_QA_ENABLED and qa_index_exists:
                qa_doc_count = int(mnr.os_service.count(OPENSEARCH_QA_INDEX_NAME))
        except Exception:
            pass

    print("\n🧭 Embedding 命中检查：")
    print(f"  - mode={EMBEDDING_MODE}")
    print(f"  - model={EMBEDDING_MODEL_NAME}")
    print(f"  - dim={EMBEDDING_DIM}")
    print(f"  - workspace={EMBEDDING_WORKSPACE}")
    print(f"  - storage_tag={EMBEDDING_STORAGE_TAG}")
    print(f"  - working_dir={WORKING_DIR}")
    print(f"  - graph_path={GRAPH_PATH}")
    print(f"  - os_doc_index={OPENSEARCH_INDEX_NAME} (exists={doc_index_exists}, docs={modular_doc_count if modular_doc_count >= 0 else 'n/a'})")
    if MODULAR_QA_ENABLED:
        print(
            f"  - os_qa_index={OPENSEARCH_QA_INDEX_NAME} "
            f"(exists={qa_index_exists}, docs={qa_doc_count if qa_doc_count >= 0 else 'n/a'})"
        )
    print(f"  - lightrag_text_chunks={lightrag_chunk_count}")

    if vector_only:
        # 仅切换 embedding 向量模式下，命中判断以目标 embedding 的向量索引为准
        embedding_hit = modular_hit if mnr is not None else lightrag_hit
    else:
        embedding_hit = lightrag_hit and modular_hit
    miss_reasons: list[str] = []
    if not vector_only and not lightrag_hit:
        miss_reasons.append("当前 workspace 的 LightRAG text_chunks 为空")
    if not modular_hit:
        miss_reasons.append("当前 embedding 对应的 OpenSearch doc 索引为空")

    if embedding_hit:
        return {
            "embedding_hit": True,
            "lightrag_chunk_count": lightrag_chunk_count,
            "modular_doc_count": modular_doc_count,
            "miss_reasons": miss_reasons,
            "rebuild_allowed": True,
        }

    print("\n⚠️ 当前 embedding 未命中现有向量数据库，准备重建当前 embedding 索引...")
    if miss_reasons:
        print("  - 未命中原因：")
        for reason in miss_reasons:
            print(f"    * {reason}")

    rebuild_allowed = True
    if REBUILD_CONFIRM_ENABLED:
        prompt = (
            "\n⚠️ 二次确认：将为当前 embedding 追加/构建新数据库内容，"
            "不会删除任何已有数据库。\n"
            f"请输入 '{REBUILD_CONFIRM_KEYWORD}' 继续，其他任意输入取消："
        )
        if sys.stdin is not None and sys.stdin.isatty():
            user_input = ""
            timeout_seconds = max(0, int(REBUILD_CONFIRM_TIMEOUT_SECONDS))
            if timeout_seconds > 0:
                print(
                    f"\n⏳ 等待确认输入（{timeout_seconds}s 超时，超时默认取消本次构建）"
                )
                try:
                    user_input = await asyncio.wait_for(
                        asyncio.to_thread(input, prompt),
                        timeout=timeout_seconds,
                    )
                except asyncio.TimeoutError:
                    print("\n⚠️ 二次确认输入超时，默认取消本次构建。")
                except EOFError:
                    print("\n⚠️ 终端输入不可用，默认取消本次构建。")
            else:
                try:
                    user_input = input(prompt)
                except EOFError:
                    print("\n⚠️ 终端输入不可用，默认取消本次构建。")
            rebuild_allowed = str(user_input).strip() == REBUILD_CONFIRM_KEYWORD
        else:
            rebuild_allowed = AUTO_REBUILD_ON_MISS_NON_INTERACTIVE
            print(
                "\n⚠️ 检测到非交互终端，"
                f"{'已按配置自动继续' if rebuild_allowed else '默认取消自动构建'} "
                f"(AUTO_REBUILD_ON_MISS_NON_INTERACTIVE={AUTO_REBUILD_ON_MISS_NON_INTERACTIVE})"
            )

    if not rebuild_allowed:
        return {
            "embedding_hit": False,
            "lightrag_chunk_count": lightrag_chunk_count,
            "modular_doc_count": modular_doc_count,
            "miss_reasons": miss_reasons,
            "rebuild_allowed": False,
        }

    # OpenSearch（doc/qa）按当前 embedding 模型增量构建（非破坏式，不删除旧索引）
    if mnr is not None:
        print("  - 非破坏式构建：保留所有历史索引，不执行 delete_index")
        await mnr.initialize(embedding_func)

        if MODULAR_QA_ENABLED:
            await mnr.initialize_qa()
            if MODULAR_QA_DATA_PATH:
                qa_records = _load_qa_data(MODULAR_QA_DATA_PATH)
                if qa_records:
                    indexed = await mnr.index_qa_records(
                        qa_records, batch_size=EMBEDDING_BATCH_SIZE
                    )
                    print(f"  - QA 索引重建并导入: {indexed} 条")

    return {
        "embedding_hit": False,
        "lightrag_chunk_count": lightrag_chunk_count,
        "modular_doc_count": modular_doc_count,
        "miss_reasons": miss_reasons,
        "rebuild_allowed": True,
    }


async def initialize_modular_naive(rag: LightRAG | None = None) -> ModularNaiveRAG | None:
    """
    初始化 ModularNaiveRAG 适配器（替代 LightRAG 原生 naive 检索）。
    
    使用 run_math_lightrag.py 中定义的所有超参数构建配置，
    并复用相同的 embedding 函数。
    
    返回：
        ModularNaiveRAG 实例（若禁用则返回 None）
    """
    if not MODULAR_NAIVE_ENABLED:
        print("\n  ModularNaiveRAG: disabled")
        return None

    config = {
        "opensearch": {
            "host": OPENSEARCH_HOST,
            "port": OPENSEARCH_PORT,
            "user": OPENSEARCH_USER,
            "password": OPENSEARCH_PASSWORD,
        },
        "vector_method": OPENSEARCH_VECTOR_METHOD,
        "vector_engine": OPENSEARCH_VECTOR_ENGINE,
        "vector_space_type": OPENSEARCH_VECTOR_SPACE_TYPE,
        "hnsw_m": OPENSEARCH_HNSW_M,
        "hnsw_ef_construction": OPENSEARCH_HNSW_EF_CONSTRUCTION,
        "hnsw_ef_search": OPENSEARCH_HNSW_EF_SEARCH,
        "index_name": OPENSEARCH_INDEX_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "embedding_field": f"embedding_{EMBEDDING_DIM}_vec",
        "segment_field": "knowledge_content_seg",
        "chunk_token_size": CHUNK_TOKEN_SIZE,
        "chunk_overlap_token_size": CHUNK_OVERLAP_TOKEN_SIZE,
        "naive_chunk_token_size": MODULAR_NAIVE_CHUNK_TOKEN_SIZE,
        "naive_chunk_overlap_token_size": MODULAR_NAIVE_CHUNK_OVERLAP_TOKEN_SIZE,
        "recursive_chunking_enabled": MODULAR_RECURSIVE_CHUNKING_ENABLED,
        "recursive_chunk_max": MODULAR_RECURSIVE_CHUNK_MAX_SIZE,
        "recursive_chunk_min": MODULAR_RECURSIVE_CHUNK_MIN_SIZE,
        "recursive_chunk_logic": MODULAR_RECURSIVE_CHUNK_SPLIT_LOGIC,
        "recursive_chunk_max_depth": MODULAR_RECURSIVE_CHUNK_MAX_DEPTH,
        "recursive_long_doc_threshold_tokens": MODULAR_RECURSIVE_CHUNK_LONG_DOC_THRESHOLD_TOKENS,
        "recursive_long_doc_window_tokens": MODULAR_RECURSIVE_CHUNK_LONG_DOC_WINDOW_TOKENS,
        "recursive_long_doc_overlap_tokens": MODULAR_RECURSIVE_CHUNK_LONG_DOC_OVERLAP_TOKENS,
        "retrieval": {
            "mode": MODULAR_RETRIEVAL_MODE,
            "fulltext_top_n": MODULAR_FULLTEXT_TOP_N,
            "embedding_top_n": MODULAR_EMBEDDING_TOP_N,
            "embedding_score_threshold": MODULAR_EMBEDDING_SCORE_THRESHOLD,
            "rrf_k": MODULAR_RRF_K,
            "coarse_top_n": MODULAR_COARSE_TOP_N,
        },
        "reranker": {
            "enabled": RERANKER_ENABLED,
            "backend": RERANKER_BACKEND,
            "url": RERANKER_URL,
            "api_key": RERANKER_API_KEY,
            "model": RERANKER_MODEL,
            "tokenizer": RERANKER_TOKENIZER,
            "instruction": RERANKER_INSTRUCTION,
            "top_n": RERANKER_TOP_N,
            "score_threshold": RERANKER_SCORE_THRESHOLD,
            "max_length": RERANKER_MAX_LENGTH,
            "timeout": RERANKER_TIMEOUT,
        },
        "pipeline": {
            "enable_small2big": MODULAR_ENABLE_SMALL2BIG,
            "small2big_prev": MODULAR_SMALL2BIG_PREV,
            "small2big_next": MODULAR_SMALL2BIG_NEXT,
        },
        "qa_index_name": OPENSEARCH_QA_INDEX_NAME if MODULAR_QA_ENABLED else None,
        "qa_top_n": MODULAR_QA_TOP_N,
        "qa_retrieval_mode": MODULAR_QA_RETRIEVAL_MODE,
    }

    try:
        mnr = ModularNaiveRAG(config)
        await mnr.initialize(embedding_func)

        # --- QA 例题索引初始化 + 数据加载 ---
        if MODULAR_QA_ENABLED:
            await mnr.initialize_qa()
            qa_status = mnr.get_status()
            if (
                int(qa_status.get("qa_doc_count", 0)) == 0
                and MODULAR_QA_DATA_PATH
            ):
                qa_records = _load_qa_data(MODULAR_QA_DATA_PATH)
                if qa_records:
                    indexed = await mnr.index_qa_records(
                        qa_records, batch_size=EMBEDDING_BATCH_SIZE
                    )
                    print(f"    QA data loaded: {indexed} pairs from {MODULAR_QA_DATA_PATH}")

        if rag is not None:
            # 挂载 external retriever 到 naive hook（naive 直连，mix 向量分支可复用）
            if MODULAR_QUERY_HOOK_ENABLED:
                rag.naive_external_retriever = mnr
                rag.naive_external_context_format = MODULAR_CONTEXT_FORMAT
                rag.naive_query_rewrite_func = (
                    modular_naive_query_rewrite if MODULAR_QUERY_REWRITE_ENABLED else None
                )
            else:
                rag.naive_external_retriever = None
                rag.naive_external_context_format = MODULAR_CONTEXT_FORMAT
                rag.naive_query_rewrite_func = None

            # 挂载 QA 上下文 hook（与 query_hook 解耦：只要 QA 可用就注入）
            if MODULAR_QA_ENABLED and mnr._qa_initialized:
                rag.naive_qa_context_func = _build_qa_context_hook(mnr)
            else:
                rag.naive_qa_context_func = None

            # 回填历史数据：仅在查询 hook 启用时执行，避免基线实验产生额外开销
            if MODULAR_QUERY_HOOK_ENABLED:
                status = mnr.get_status()
                if int(status.get("doc_count", 0)) == 0:
                    backfilled = await sync_existing_lightrag_chunks_to_modular(
                        rag, mnr, EMBEDDING_BATCH_SIZE
                    )
                    if backfilled > 0:
                        print(f"    historical backfill = {backfilled} chunks")
        sub_chunk_active = (
            MODULAR_NAIVE_CHUNK_TOKEN_SIZE > 0
            and MODULAR_NAIVE_CHUNK_TOKEN_SIZE < CHUNK_TOKEN_SIZE
        )
        print(f"\n  Modular Naive RAG config:")
        print(f"    retrieval_mode  = {MODULAR_RETRIEVAL_MODE}")
        print(
            f"    reranker        = "
            f"{'ON (' + RERANKER_BACKEND + ')' if RERANKER_ENABLED else 'OFF'}"
        )
        print(
            f"    vector_method   = {OPENSEARCH_VECTOR_METHOD}"
            f" ({OPENSEARCH_VECTOR_ENGINE}, {OPENSEARCH_VECTOR_SPACE_TYPE})"
        )
        print(
            f"    hnsw_params     = m={OPENSEARCH_HNSW_M}, "
            f"ef_construction={OPENSEARCH_HNSW_EF_CONSTRUCTION}, "
            f"ef_search={OPENSEARCH_HNSW_EF_SEARCH}"
        )
        print(f"    sub_chunking    = {'ON (' + str(MODULAR_NAIVE_CHUNK_TOKEN_SIZE) + ' tokens)' if sub_chunk_active else 'OFF (using parent ' + str(CHUNK_TOKEN_SIZE) + ' tokens)'}")
        if MODULAR_RECURSIVE_CHUNKING_ENABLED:
            print(
                "    recursive_chunk = "
                f"ON (max={MODULAR_RECURSIVE_CHUNK_MAX_SIZE}, min={MODULAR_RECURSIVE_CHUNK_MIN_SIZE}, "
                f"depth={MODULAR_RECURSIVE_CHUNK_MAX_DEPTH})"
            )
            if RECURSIVE_CHUNKING_ENABLED and not _MODULAR_RECURSIVE_CHUNKING_RAW:
                print("    recursive_link  = inherit from KG recursive_chunking")
            print(
                "    recursive_logic = "
                + " | ".join(MODULAR_RECURSIVE_CHUNK_SPLIT_LOGIC)
            )
        else:
            print("    recursive_chunk = OFF (fallback fixed window)")
        print(f"    small2big       = {'ON' if MODULAR_ENABLE_SMALL2BIG else 'OFF'}")
        print(f"    query_rewrite   = {'ON' if MODULAR_QUERY_REWRITE_ENABLED else 'OFF'}")
        print(f"    context_format  = {MODULAR_CONTEXT_FORMAT}")
        print(f"    query_hook      = {'ON' if MODULAR_QUERY_HOOK_ENABLED else 'OFF'}")
        print(
            f"    qa_examples     = "
            f"{'ON (index=' + OPENSEARCH_QA_INDEX_NAME + ', top_n=' + str(MODULAR_QA_TOP_N) + ')' if MODULAR_QA_ENABLED else 'OFF'}"
        )
        return mnr
    except Exception as e:
        print(f"\n  ModularNaiveRAG initialization failed: {e}")
        print(f"  Falling back to LightRAG native naive mode")
        if MODULAR_NAIVE_STRICT_INIT:
            raise RuntimeError(
                "MODULAR_NAIVE_STRICT_INIT=true 且 ModularNaiveRAG 初始化失败，已终止。"
            ) from e
        return None


# ==============================================================================
# 实用工具函数
# ==============================================================================

def load_texts_from_file(file_path: str) -> list[str]:
    """
    从文件加载文本（每行一个文本）
    
    参数：
        file_path: 文件路径
        
    返回：
        文本列表
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        texts = [line.strip() for line in f if line.strip()]
    return texts


async def sync_existing_lightrag_chunks_to_modular(
    rag: LightRAG, mnr: ModularNaiveRAG, batch_size: int
) -> int:
    """
    将 LightRAG 历史 text_chunks 回填到 OpenSearch。

    用于“已构建过 LightRAG，但 OpenSearch 为空”的补偿场景。
    """
    from lightrag.utils import load_json

    text_chunks_store = getattr(rag, "text_chunks", None)
    if text_chunks_store is None:
        return 0

    kv_data: dict | None = None
    json_path = getattr(text_chunks_store, "_file_name", None)
    if json_path and os.path.isfile(json_path):
        kv_data = load_json(json_path)
    if not kv_data:
        raw = getattr(text_chunks_store, "_data", None)
        if raw and hasattr(raw, "items"):
            try:
                kv_data = dict(raw)
            except Exception:
                pass
    if not kv_data:
        return 0

    records = _build_chunk_records_from_kv_data(kv_data)
    if not records:
        return 0

    print(f"\n检测到历史 LightRAG chunks，开始回填 OpenSearch：{len(records)} chunks")
    return await mnr.index_chunk_records(records, batch_size=batch_size)


def _build_chunk_records_from_kv_data(kv_data: dict) -> list[dict]:
    """将 LightRAG kv_store_text_chunks.json 数据转换为 modular 索引 records。"""
    items = list((kv_data or {}).items())
    grouped: dict[str, list[dict]] = {}
    for chunk_key, chunk in items:
        if not isinstance(chunk, dict):
            continue
        content = str(chunk.get("content", "")).strip()
        if not content:
            continue
        full_doc_id = str(chunk.get("full_doc_id", "")).strip()
        # 与 LightRAG 内部文档维度对齐：优先 full_doc_id 分组
        group_key = full_doc_id or f"chunk:{chunk_key}"
        grouped.setdefault(group_key, []).append({"key": chunk_key, "data": chunk})

    if not grouped:
        return []

    def _safe_chunk_order(item: dict) -> int:
        """稳健解析 chunk_order_index，异常值回退到 0，避免历史脏数据中断回填。"""
        try:
            return int(item.get("data", {}).get("chunk_order_index", 0))
        except (TypeError, ValueError):
            return 0

    records: list[dict] = []
    for group_key, chunks in grouped.items():
        chunks.sort(key=_safe_chunk_order)
        chunk_cnt = len(chunks)
        for idx, item in enumerate(chunks, 1):
            data = item["data"]
            reference = str(data.get("file_path", "unknown_source") or "unknown_source")
            file_id = group_key
            records.append(
                {
                    "content": str(data.get("content", "")),
                    "reference": reference,
                    "file_id": file_id,
                    "chunk_id": str(idx),
                    "chunk_cnt": str(chunk_cnt),
                    "chunk_uid": f"{file_id}:{idx}",
                }
            )
    return records


def _select_existing_chunk_store_for_embedding_switch(base_working_dir: str) -> dict:
    """
    在 WORKING_DIR 下选择一个已有 chunk store 作为“仅切换 embedding 向量”模式的数据来源。
    选择策略：优先 chunk 数最多的 kv_store_text_chunks.json。
    """
    from lightrag.utils import load_json

    base = Path(base_working_dir).expanduser()
    if not base.exists():
        return {"has_source": False}

    candidates = sorted(base.rglob("kv_store_text_chunks.json"))
    best: dict | None = None
    for path in candidates:
        try:
            data = load_json(str(path)) or {}
            count = int(len(data))
        except Exception:
            continue
        if count <= 0:
            continue
        graph_path = path.parent / "graph_chunk_entity_relation.graphml"
        record = {
            "kv_path": str(path),
            "workspace_dir": str(path.parent),
            "graph_path": str(graph_path),
            "graph_exists": graph_path.exists(),
            "chunk_count": count,
        }
        if best is None or count > int(best["chunk_count"]):
            best = record

    if best is None:
        return {"has_source": False}
    return {"has_source": True, **best}


async def sync_chunk_store_file_to_modular(
    chunk_store_path: str, mnr: ModularNaiveRAG, batch_size: int
) -> int:
    """从指定 kv_store_text_chunks.json 回填向量索引（用于 embedding 切换模式）。"""
    from lightrag.utils import load_json

    kv_data = load_json(chunk_store_path) or {}
    records = _build_chunk_records_from_kv_data(kv_data)
    if not records:
        return 0
    print(
        f"\n检测到历史 LightRAG chunks（来源: {chunk_store_path}），"
        f"开始为当前 embedding 构建 OpenSearch：{len(records)} chunks"
    )
    return await mnr.index_chunk_records(records, batch_size=batch_size)


async def _upsert_payload_in_batches(
    storage, payload: dict[str, dict], batch_size: int, storage_name: str
) -> int:
    """按批次写入向量，避免一次性 upsert 过大触发内存抖动。"""
    if not payload:
        return 0

    items = list(payload.items())
    size = max(1, int(batch_size))
    written = 0
    for i in range(0, len(items), size):
        batch = dict(items[i : i + size])
        await storage.upsert(batch)
        written += len(batch)
    print(f"  - {storage_name} 向量重建: {written} 条")
    return written


async def _rebuild_lightrag_vectors_from_existing_data(
    rag: LightRAG, chunk_store_path: str, batch_size: int, source_graph_path: str | None = None
) -> dict[str, int]:
    """
    基于已抽取完成的图谱与 chunks 重建 LightRAG 向量库。
    不执行文档插入和实体关系重抽取，避免 LLM 抽取随机性。
    """
    from lightrag.utils import load_json

    kv_data = load_json(chunk_store_path) or {}
    if not kv_data:
        raise RuntimeError(
            f"未读取到可用 chunks 数据: {chunk_store_path}，无法执行向量重建。"
        )

    print("\n🧹 开始清理当前 embedding 的 LightRAG 向量库（entities/relationships/chunks）...")
    await rag.entities_vdb.drop()
    await rag.relationships_vdb.drop()
    await rag.chunks_vdb.drop()

    # 1) chunks 向量：由已有 text_chunks 回填，支持 naive 小块自动派生
    vector_chunks = await rag._prepare_chunks_for_vector_db(kv_data)
    chunk_count = await _upsert_payload_in_batches(
        rag.chunks_vdb, vector_chunks, batch_size, "chunks"
    )
    await rag.chunks_vdb.index_done_callback()

    # 2) entity/relation 向量：优先由“历史抽取图谱”回填，确保不受新 workspace 初始空图影响
    graph_nodes: dict[str, dict] = {}
    graph_edges: list[dict] = []
    source_graph_loaded = False
    if source_graph_path:
        graph_file = Path(source_graph_path).expanduser()
        if graph_file.is_file():
            try:
                g = nx.read_graphml(str(graph_file))
                for node_id, data in g.nodes(data=True):
                    graph_nodes[str(node_id)] = dict(data or {})
                for src, tgt, data in g.edges(data=True):
                    edge_data = dict(data or {})
                    edge_data["source"] = str(src)
                    edge_data["target"] = str(tgt)
                    graph_edges.append(edge_data)
                source_graph_loaded = True
                print(
                    f"  - 历史图谱加载成功: {graph_file} "
                    f"(entities={len(graph_nodes)}, relations={len(graph_edges)})"
                )
            except Exception as e:
                print(f"  - [warn] 历史图谱读取失败，回退当前 workspace 图谱: {e}")

    if not source_graph_loaded:
        labels = await rag.chunk_entity_relation_graph.get_all_labels()
        node_map = (
            await rag.chunk_entity_relation_graph.get_nodes_batch(labels) if labels else {}
        )
        graph_nodes = {str(k): dict(v or {}) for k, v in node_map.items()}
        graph_edges = await rag.chunk_entity_relation_graph.get_all_edges()
        print(
            f"  - 使用当前 workspace 图谱: "
            f"entities={len(graph_nodes)}, relations={len(graph_edges)}"
        )

    entity_payload: dict[str, dict] = {}
    for entity_name, node in graph_nodes.items():
        description = str(node.get("description", "") or "")
        entity_payload[compute_mdhash_id(entity_name, prefix="ent-")] = {
            "content": f"{entity_name}\n{description}",
            "entity_name": entity_name,
            "source_id": str(node.get("source_id", "") or ""),
            "description": description,
            "entity_type": str(node.get("entity_type", "") or ""),
            "file_path": str(node.get("file_path", "unknown_source") or "unknown_source"),
        }
    entity_count = await _upsert_payload_in_batches(
        rag.entities_vdb, entity_payload, batch_size, "entities"
    )
    await rag.entities_vdb.index_done_callback()

    # 3) relation 向量：由现有图边回填
    relation_payload: dict[str, dict] = {}
    for edge in graph_edges:
        src = str(edge.get("source", "") or "").strip()
        tgt = str(edge.get("target", "") or "").strip()
        if not src or not tgt:
            continue
        keywords = str(edge.get("keywords", "") or "")
        description = str(edge.get("description", "") or "")
        relation_payload[compute_mdhash_id(src + tgt, prefix="rel-")] = {
            "src_id": src,
            "tgt_id": tgt,
            "source_id": str(edge.get("source_id", "") or ""),
            "content": f"{keywords}\t{src}\n{tgt}\n{description}",
            "keywords": keywords,
            "description": description,
            "weight": edge.get("weight", 1.0),
            "file_path": str(edge.get("file_path", "unknown_source") or "unknown_source"),
        }
    relation_count = await _upsert_payload_in_batches(
        rag.relationships_vdb, relation_payload, batch_size, "relationships"
    )
    await rag.relationships_vdb.index_done_callback()

    return {
        "chunks": chunk_count,
        "entities": entity_count,
        "relations": relation_count,
    }


async def filter_graph_entities_by_allowed_types(
    rag: LightRAG, allowed_types: list[str]
) -> dict:
    """
    过滤实体类型不在白名单中的节点，同步清理图、向量库和关系向量库。

    通过 LightRAG 存储 API 操作，确保 graphml、entities_vdb、
    relationships_vdb 三端一致。
    """
    graph_storage = rag.chunk_entity_relation_graph
    all_labels = await graph_storage.get_all_labels()
    if not all_labels:
        return {"graph_exists": False, "total_nodes": 0, "removed_nodes": 0, "kept_nodes": 0}

    allow = set(allowed_types)
    to_remove: list[str] = []
    entity_node_count = 0

    nodes = await graph_storage.get_nodes_batch(all_labels)
    for node_name, data in nodes.items():
        if not data or "entity_type" not in data:
            continue
        entity_node_count += 1
        entity_type = str(data.get("entity_type", "") or "").strip()
        if entity_type not in allow:
            to_remove.append(node_name)

    if to_remove:
        for entity_name in to_remove:
            try:
                await graph_storage.delete_node(entity_name)
            except Exception as e:
                print(f"    [warn] graph delete_node({entity_name}): {e}")
            try:
                await rag.entities_vdb.delete_entity(entity_name)
            except Exception as e:
                print(f"    [warn] entities_vdb delete_entity({entity_name}): {e}")
            try:
                await rag.relationships_vdb.delete_entity_relation(entity_name)
            except Exception as e:
                print(f"    [warn] relationships_vdb delete_entity_relation({entity_name}): {e}")

        await graph_storage.index_done_callback()
        await rag.entities_vdb.index_done_callback()
        await rag.relationships_vdb.index_done_callback()

    total_nodes = len(all_labels)
    return {
        "graph_exists": True,
        "total_nodes": total_nodes,
        "entity_nodes": entity_node_count,
        "removed_nodes": len(to_remove),
        "kept_entity_nodes": entity_node_count - len(to_remove),
        "kept_nodes": total_nodes - len(to_remove),
    }


def remove_image_links(text: str) -> str:
    """
    使用正则表达式过滤掉 Markdown 图片链接
    
    支持的图片格式：
        - ![](images/xxx.jpg)
        - ![alt text](images/xxx.png)
        - ![描述](path/to/image.gif)
        - 支持 jpg, jpeg, png, gif, bmp, webp, svg 等常见图片格式
    
    参数：
        text: 原始文本
        
    返回：
        过滤掉图片链接后的文本
    """
    # 正则表达式匹配 Markdown 图片语法：![]() 或 ![alt]()
    # 匹配常见图片格式：jpg, jpeg, png, gif, bmp, webp, svg
    image_pattern = r'!\[([^\]]*)\]\([^\)]*\.(jpg|jpeg|png|gif|bmp|webp|svg|JPG|JPEG|PNG|GIF|BMP|WEBP|SVG)\)'
    
    # 删除所有匹配的图片链接
    cleaned_text = re.sub(image_pattern, '', text)
    
    return cleaned_text


def load_texts_from_directory(dir_path: str, pattern: str = "*.md") -> list[str]:
    """
    递归加载目录及其所有子目录中匹配的文本文件
    
    参数：
        dir_path: 目录路径
        pattern: 文件匹配模式（默认 "*.md"，也支持 "*.txt" 等）
        
    返回：
        文本列表（已过滤图片链接）
        
    功能：
        - 递归扫描所有子目录
        - 自动过滤 Markdown 图片链接
        - 跳过空文件
        - 显示加载进度
    """
    texts = []
    file_count = 0
    total_images_removed = 0
    
    print(f"\n正在递归扫描目录: {dir_path}")
    print(f"匹配模式: {pattern}")
    
    # 使用 rglob 递归搜索所有子目录
    for file_path in Path(dir_path).rglob(pattern):
        try:
            if file_path.is_file():  # 确保是文件而不是目录
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    
                    # 统计图片数量（用于显示）
                    image_count = len(re.findall(
                        r'!\[([^\]]*)\]\([^\)]*\.(jpg|jpeg|png|gif|bmp|webp|svg|JPG|JPEG|PNG|GIF|BMP|WEBP|SVG)\)',
                        content
                    ))
                    
                    # 过滤图片链接
                    cleaned_content = remove_image_links(content)
                    
                    if cleaned_content.strip():  # 跳过空文件
                        texts.append(cleaned_content)
                        file_count += 1
                        total_images_removed += image_count
                        
                        # 显示加载信息
                        image_info = f" (过滤 {image_count} 张图片)" if image_count > 0 else ""
                        print(f"  ✓ 加载: {file_path.relative_to(dir_path)} "
                              f"({len(cleaned_content)} 字符{image_info})")
        except Exception as e:
            print(f"  ✗ 跳过: {file_path.relative_to(dir_path)} (错误: {e})")
    
    print(f"\n✓ 共加载 {file_count} 个文件")
    print(f"  - 总字符数: {sum(len(t) for t in texts)}")
    if total_images_removed > 0:
        print(f"  - 过滤图片: {total_images_removed} 张")
    
    return texts


def load_texts_and_references_from_directory(
    dir_path: str, pattern: str = "*.md"
) -> tuple[list[str], list[str]]:
    """
    递归加载文本并返回一一对应的 reference 路径列表。

    说明：
        - 与 load_texts_from_directory 使用同样的清洗逻辑
        - references 仅包含成功读取且非空文本的文件
    """
    texts: list[str] = []
    refs: list[str] = []
    root = Path(dir_path)
    for file_path in sorted(root.rglob(pattern)):
        try:
            if not file_path.is_file():
                continue
            with open(file_path, "r", encoding="utf-8") as f:
                cleaned = remove_image_links(f.read())
            if not cleaned.strip():
                continue
            texts.append(cleaned)
            refs.append(str(file_path))
        except Exception:
            continue
    return texts, refs


async def insert_from_file(rag: LightRAG, file_path: str):
    """
    从文件批量插入文本（异步函数）
    
    参数：
        rag: LightRAG 实例
        file_path: 文件路径
    
    说明：
        - 这是一个异步函数，必须使用 await 调用
        - 使用 ainsert() 进行异步插入
    """
    print(f"从文件加载文本：{file_path}")
    texts = load_texts_from_file(file_path)
    print(f"加载了 {len(texts)} 条文本")
    print("开始批量插入...")
    await rag.ainsert(texts)  # 使用异步插入
    print("✓ 插入完成！")


async def insert_from_directory(rag: LightRAG, dir_path: str, pattern: str = "*.md"):
    """
    递归从目录及其所有子目录批量插入文本文件（异步函数）
    
    参数：
        rag: LightRAG 实例
        dir_path: 目录路径
        pattern: 文件匹配模式（默认 "*.md"，也支持 "*.txt" 等）
    
    说明：
        - 这是一个异步函数，必须使用 await 调用
        - 会递归扫描目录下的所有子目录
        - 自动过滤 Markdown 图片链接
        - 自动跳过空文件和读取失败的文件
        - 显示加载进度和文件统计
        - 使用 ainsert() 进行异步批量插入
    """
    print(f"\n{'='*60}")
    print(f"从目录批量插入文本文件")
    print(f"{'='*60}")
    
    texts = load_texts_from_directory(dir_path, pattern)
    
    if not texts:
        print("\n⚠️ 未找到任何匹配的文件")
        return
    
    print(f"\n开始批量插入 {len(texts)} 个文件...")
    await rag.ainsert(texts)  # 使用异步插入
    print(f"\n{'='*60}")
    print(f"✓ 插入完成！")
    print(f"{'='*60}")


# ==============================================================================
# 主函数
# ==============================================================================

async def main():
    """
    主函数：初始化 LightRAG 并构建知识图谱
    
    功能：
        1. 初始化 LightRAG（vLLM + Ollama 配置）
        2. 自动加载 DOCUMENTS_DIR 目录的文档
        3. 执行文档插入（实体抽取 + 知识图谱构建）
    
    使用方法：
        python run_math_lightrag.py
    
    环境变量配置：
        export VLLM_API_BASE="http://localhost:8000/v1"
        export VLLM_MODEL_NAME="qwen3-14b-fp8"
        export LLM_TEMPERATURE="0.0"
        export DOCUMENTS_DIR="./my_documents"
        export DOCUMENT_PATTERN="*.txt"
    """
    rag = None
    modular_naive = None
    try:
        # 初始化 LightRAG（异步初始化）
        rag = await initialize_rag()

        # 初始化 Modular Naive RAG（替代原生 naive 检索）
        modular_naive = await initialize_modular_naive(rag)

        if EMBEDDING_SWITCH_MODE:
            print(
                "\n🔁 当前运行模式：EMBEDDING_SWITCH_MODE=true（仅切换/构建向量库，不重新抽取实体关系）"
            )
            source_info = _select_existing_chunk_store_for_embedding_switch(WORKING_DIR)
            if not source_info.get("has_source"):
                print(
                    "\n⛔ 未在当前 WORKING_DIR 下找到可复用的历史知识图谱 chunks "
                    "(kv_store_text_chunks.json 非空)。"
                )
                print(
                    "   请先执行一次默认构建模式（EMBEDDING_SWITCH_MODE=false）完成知识图谱抽取。"
                )
                return
            print(
                "   - 历史数据来源："
                f"{source_info.get('workspace_dir')} "
                f"(chunks={source_info.get('chunk_count')}, "
                f"graph_exists={source_info.get('graph_exists')})"
            )

        rebuild_probe = await _ensure_embedding_rebuild_if_miss(
            rag, modular_naive, vector_only=EMBEDDING_SWITCH_MODE
        )
        if rebuild_probe["embedding_hit"]:
            print(
                "\n✅ 当前 embedding 已命中现有数据库："
                f" workspace={EMBEDDING_WORKSPACE}, "
                f"lightrag_chunks={rebuild_probe['lightrag_chunk_count']}, "
                f"modular_docs={rebuild_probe['modular_doc_count']}"
            )
        else:
            miss_reasons = rebuild_probe.get("miss_reasons") or []
            if rebuild_probe.get("rebuild_allowed", True):
                print(
                    "\n♻️ 已完成当前 embedding 的索引重建准备，"
                    "后续将通过文档插入流程重建并写入向量数据。"
                )
                if miss_reasons:
                    print("  - 触发重建原因:")
                    for reason in miss_reasons:
                        print(f"    * {reason}")
            else:
                print("\n⛔ 已取消本次未命中重建（旧数据库未做任何修改）。")
                print("   如需继续，请重新运行并在二次确认时输入确认关键字。")
                return

        if EMBEDDING_SWITCH_MODE:
            if rebuild_probe["embedding_hit"]:
                print("   当前目标 embedding 向量库已完整命中，跳过重建。")
                return

            if modular_naive is None:
                print("\n⛔ 仅切换向量模式需要 ModularNaiveRAG，可用性检查失败。")
                print("   请检查 OpenSearch 配置，或关闭该模式后执行默认构建。")
                return

            source_info = _select_existing_chunk_store_for_embedding_switch(WORKING_DIR)
            if not source_info.get("has_source"):
                print("\n⛔ 未找到可复用的历史 chunks，无法执行当前 embedding 的向量构建。")
                return

            rebuild_stats = await _rebuild_lightrag_vectors_from_existing_data(
                rag,
                source_info["kv_path"],
                EMBEDDING_BATCH_SIZE,
                source_info.get("graph_path"),
            )
            print(
                "\n✅ 已基于既有抽取结果完成 LightRAG 向量重建："
                f" chunks={rebuild_stats['chunks']}, "
                f"entities={rebuild_stats['entities']}, "
                f"relations={rebuild_stats['relations']}"
            )

            indexed = await sync_chunk_store_file_to_modular(
                source_info["kv_path"], modular_naive, EMBEDDING_BATCH_SIZE
            )
            print(
                "\n✅ 已完成当前 embedding 向量切换构建："
                f" indexed_chunks={indexed}, "
                f"target_index={OPENSEARCH_INDEX_NAME}, workspace={EMBEDDING_WORKSPACE}"
            )
            print("   本次模式不会重新执行文档插入、实体抽取和图谱重建，仅重建向量层。")
            return

        if modular_naive is not None:
            print("\n📌 查询模式后端映射：")
            print("  - local  -> LightRAG native")
            print("  - global -> LightRAG native")
            print("  - hybrid -> LightRAG native")
            if MODULAR_QUERY_HOOK_ENABLED:
                print("  - mix    -> KG(native) + vector(ModularNaiveRAG 优先, fallback native)")
                print("  - naive  -> ModularNaiveRAG (external hook)")
            else:
                print("  - mix    -> LightRAG native")
                print("  - naive  -> LightRAG native")
        else:
            print("\n📌 查询模式后端映射：全部使用 LightRAG native")

        # 冲突检测：共享分块仅在 external hook 开启时与自动同步互斥
        if (
            SHARED_CHUNK_INDEX_ENABLED
            and modular_naive is not None
            and MODULAR_QUERY_HOOK_ENABLED
        ):
            print(
                "\n⚠️  SHARED_CHUNK_INDEX_ENABLED=true 与 ModularNaiveRAG hook 同步冲突，"
                "已自动关闭共享分块模式（hook 机制会正确保留文档分组）"
            )
            # 运行时覆盖，不修改全局常量，仅在本次 main 中降级
            shared_chunk_enabled = False
        else:
            shared_chunk_enabled = SHARED_CHUNK_INDEX_ENABLED

        # 检查文档目录是否存在
        if Path(DOCUMENTS_DIR).exists():
            print(f"\n{'='*70}")
            print(f"发现文档目录，开始自动加载文档")
            print(f"{'='*70}")

            # 加载文档（始终收集 file_paths 用于文档溯源）
            texts, refs = load_texts_and_references_from_directory(
                DOCUMENTS_DIR, DOCUMENT_PATTERN
            )
            if shared_chunk_enabled:
                print(f"\n✓ 共加载 {len(texts)} 个文件（共享分块模式）")
                print(f"  - 总字符数: {sum(len(t) for t in texts)}")
            else:
                print(f"\n✓ 共加载 {len(texts)} 个文件")
                print(f"  - 总字符数: {sum(len(t) for t in texts)}")
            if texts:
                rag_insert_payload = texts
                shared_chunks: list[dict] | None = None

                if shared_chunk_enabled:
                    shared_chunks = build_chunk_records(
                        texts=texts,
                        references=refs,
                        chunk_size=CHUNK_TOKEN_SIZE,
                        overlap=CHUNK_OVERLAP_TOKEN_SIZE,
                        recursive_enabled=RECURSIVE_CHUNKING_ENABLED,
                        recursive_max_chunk_size=RECURSIVE_CHUNK_MAX_SIZE,
                        recursive_min_chunk_size=RECURSIVE_CHUNK_MIN_SIZE,
                        recursive_separators=RECURSIVE_CHUNK_SPLIT_LOGIC,
                        recursive_max_depth=RECURSIVE_CHUNK_MAX_DEPTH,
                        recursive_long_doc_threshold_tokens=RECURSIVE_CHUNK_LONG_DOC_THRESHOLD_TOKENS,
                        recursive_long_doc_window_tokens=RECURSIVE_CHUNK_LONG_DOC_WINDOW_TOKENS,
                        recursive_long_doc_overlap_tokens=RECURSIVE_CHUNK_LONG_DOC_OVERLAP_TOKENS,
                    )
                    rag_insert_payload = [c["content"] for c in shared_chunks]
                    print(
                        f"\n共享分块模式已开启：{len(texts)} 个文档 -> "
                        f"{len(shared_chunks)} 个统一 chunk"
                    )

                # 插入 LightRAG（实体抽取 + 知识图谱构建）
                # file_paths 确保文档溯源传递到 KG 和 OpenSearch（hook 中的 reference 字段）
                print(f"\n开始批量插入 {len(rag_insert_payload)} 条文本到 LightRAG...")
                insert_file_paths = refs if not shared_chunk_enabled else None
                await rag.ainsert(rag_insert_payload, file_paths=insert_file_paths)
                print(f"LightRAG 插入完成")

                # OpenSearch 同步已下沉到 LightRAG 内部 naive hook（插入阶段自动同步）
                if modular_naive is not None and MODULAR_QUERY_HOOK_ENABLED:
                    print(
                        "\nModularNaiveRAG 已挂载到 LightRAG naive 内部链路，"
                        "文档插入阶段会自动同步 OpenSearch。"
                    )

            print(f"\n🔎 执行实体类型白名单过滤（13类）...")
            filter_stats = await filter_graph_entities_by_allowed_types(
                rag, SELECTED_ENTITY_TYPES
            )
            if not filter_stats["graph_exists"]:
                print(f"  - 图谱为空，跳过过滤")
            else:
                print(
                    f"  - 图节点总数: {filter_stats['total_nodes']} | "
                    f"实体节点: {filter_stats['entity_nodes']} | "
                    f"保留实体: {filter_stats['kept_entity_nodes']} | "
                    f"移除实体: {filter_stats['removed_nodes']}"
                )

            if ENTITY_MERGE_METHOD == "embedding_merge":
                print(f"\n🔁 实体融合策略：embedding_merge（LLM 严格判别）")
                # 同步配置到 entity_merge_pipeline（保持 embedding mode 一致）
                os.environ["WORKING_DIR"] = WORKING_DIR
                os.environ["GRAPH_PATH"] = GRAPH_PATH
                os.environ["MERGE_OUTPUT_DIR"] = MERGE_OUTPUT_DIR
                os.environ["EMBEDDING_MODE"] = EMBEDDING_MODE
                os.environ["OLLAMA_HOST"] = OLLAMA_HOST
                os.environ["OLLAMA_EMBEDDING_MODEL"] = OLLAMA_EMBEDDING_MODEL
                os.environ["LOCAL_EMBEDDING_DEVICE"] = LOCAL_EMBEDDING_DEVICE
                os.environ["MAX_EMBED_TOKENS"] = str(MAX_EMBED_TOKENS)
                os.environ["LOCAL_EMBEDDING_MAX_LENGTH"] = str(LOCAL_EMBEDDING_MAX_LENGTH)
                os.environ["EMBEDDING_DIM"] = str(EMBEDDING_DIM)
                os.environ["USE_CUSTOM_DIMENSIONS"] = str(USE_CUSTOM_DIMENSIONS).lower()
                os.environ["EMBEDDING_BATCH_SIZE"] = str(EMBEDDING_BATCH_SIZE)
                merge_pipeline.WORKING_DIR = WORKING_DIR
                merge_pipeline.GRAPH_PATH = GRAPH_PATH
                merge_pipeline.OUTPUT_DIR = MERGE_OUTPUT_DIR
                merge_pipeline.EMBEDDING_MODE = EMBEDDING_MODE
                merge_pipeline.OLLAMA_HOST = OLLAMA_HOST
                merge_pipeline.OLLAMA_EMBEDDING_MODEL = OLLAMA_EMBEDDING_MODEL
                merge_pipeline.LOCAL_EMBEDDING_DEVICE = LOCAL_EMBEDDING_DEVICE
                merge_pipeline.MAX_EMBED_TOKENS = MAX_EMBED_TOKENS
                merge_pipeline.LOCAL_EMBEDDING_MAX_LENGTH = LOCAL_EMBEDDING_MAX_LENGTH
                merge_pipeline.LOCAL_EMBEDDING_EFFECTIVE_MAX_LENGTH = (
                    LOCAL_EMBEDDING_EFFECTIVE_MAX_LENGTH
                )
                merge_pipeline.EMBEDDING_DIM = EMBEDDING_DIM
                merge_pipeline.USE_CUSTOM_DIMENSIONS = USE_CUSTOM_DIMENSIONS
                merge_pipeline.EMBEDDING_BATCH_SIZE = EMBEDDING_BATCH_SIZE
                await merge_pipeline.main()

                if AUTO_REBUILD_AFTER_MERGE:
                    print(f"\n🛠️ 开始原位重构 work_dir（图谱 + 向量库）...")
                    rebuild_summary = await merge_pipeline.rebuild_workdir_from_merge_outputs(
                        working_dir=WORKING_DIR,
                        output_dir=MERGE_OUTPUT_DIR,
                        embedding_func=embedding_func,
                    )
                    print(
                        "  - 重构完成："
                        f"nodes {rebuild_summary['graph_nodes_before']} -> {rebuild_summary['graph_nodes_after']}, "
                        f"edges {rebuild_summary['graph_edges_before']} -> {rebuild_summary['graph_edges_after']}"
                    )
            else:
                print(f"\n🔁 实体融合策略：native_merge（不执行 embedding_merge pipeline）")
            
            print(f"\n{'='*70}")
            print(f"✓ 知识图谱构建完成！")
            print(f"{'='*70}")
            print(f"\n💡 使用 query_math_lightrag.py 进行查询测试：")
            print(f"   python query_math_lightrag.py")
        else:
            print(f"\n{'='*70}")
            print(f"⚠️  文档目录不存在: {DOCUMENTS_DIR}")
            print(f"{'='*70}")
            print(f"\n请执行以下操作之一：")
            print(f"  1. 创建文档目录并添加文档：")
            print(f"     mkdir -p {DOCUMENTS_DIR}")
            print(f"     # 将文档文件放入 {DOCUMENTS_DIR} 目录")
            print(f"  ")
            print(f"  2. 指定其他文档目录：")
            print(f"     export DOCUMENTS_DIR='/path/to/your/documents'")
            print(f"     python run_math_lightrag.py")
            print(f"\n{'='*70}\n")
    
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 清理资源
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
    """
    直接运行此脚本：构建数学知识图谱
    
    使用方法：
    --------
    # 方式 1：直接运行（推荐）
    python run_math_lightrag.py
    
    # 方式 2：设置环境变量
    export VLLM_MODEL_NAME="qwen3-14b-fp8"
    export LLM_TEMPERATURE="0.0"
    export DOCUMENTS_DIR="./my_documents"
    python run_math_lightrag.py
    
    构建完成后，使用 query_math_lightrag.py 进行查询测试。
    """
    asyncio.run(main())
