"""
ModularNaiveRAG - 模块化 Naive RAG 适配器

将 modular_rag 的 OpenSearch 混合检索（BM25 + HNSW ANN + RRF + Rerank）
整合到 LightRAG 框架中，替代原生 naive RAG 的文本块检索。

架构:
    run_math_lightrag.py 定义所有超参数
        -> ModularNaiveRAG 构建检索管线
            -> OpenSearch（BM25 全文 + HNSW ANN 向量）
            -> RRF 融合 + 可选 Rerank
            -> Small2Big 上下文扩展
        -> 返回上下文给 LightRAG 的 LLM 生成答案

特点:
    - 使用 OpenSearch 实现 BM25 + HNSW ANN 混合检索
    - 复用 run_math_lightrag.py 的 embedding 模型（异步预计算 → 同步检索）
    - 所有超参数由 run_math_lightrag.py 统一控制
    - 对 LightRAG 源码零侵入
"""

import asyncio
import hashlib
import datetime
import json
import sys
import re
import time
from collections import defaultdict
import numpy as np
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_modular_rag_pkg = str(Path(__file__).parent / "modular_rag")
if _modular_rag_pkg not in sys.path:
    sys.path.insert(0, _modular_rag_pkg)

from modular_rag.stores import OpenSearchService
from modular_rag.models import SegmentService, RerankerService
from modular_rag.retrieval import (
    FullTextRetriever,
    EmbeddingRetriever,
    HybridRetriever,
)
from modular_rag.pipeline import Small2BigRetriever, KnowledgeFormatter


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _agent_debug_log(run_id: str, hypothesis_id: str, location: str, message: str, data: dict) -> None:
    # region agent log
    try:
        now_ms = int(time.time() * 1000)
        payload = {
            "id": f"log_{now_ms}_{hypothesis_id}",
            "runId": run_id,
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data,
            "timestamp": now_ms,
        }
        with open("/home/beau/lightrag/.cursor/debug.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass
    # endregion

def _md5_int(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)


def _chunk_text_by_tokens(
    text: str, chunk_size: int, overlap: int
) -> list[str]:
    """基于 token 的文本分块，使用 tiktoken cl100k_base 编码。"""
    if chunk_size <= 0:
        return [text] if text.strip() else []
    overlap = min(overlap, chunk_size - 1)
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
    except ImportError:
        char_size = int(chunk_size * 1.5)
        char_overlap = int(overlap * 1.5)
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + char_size
            seg = text[start:end]
            if seg.strip():
                chunks.append(seg)
            if end >= len(text):
                break
            start += char_size - char_overlap
        return chunks

    tokens = enc.encode(text)
    if not tokens:
        return []
    if len(tokens) <= chunk_size:
        return [text] if text.strip() else []

    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        seg = enc.decode(tokens[start:end])
        if seg.strip():
            chunks.append(seg)
        if end >= len(tokens):
            break
        start += chunk_size - overlap
    return chunks


def _approx_token_count(text: str) -> int:
    if not text:
        return 0
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except ImportError:
        # 中文场景经验近似：1 token ~ 1.5 字符
        return max(1, int(len(text) / 1.5))


def _merge_small_chunks(
    chunks: list[str], min_chunk_size: int, max_chunk_size: Optional[int] = None
) -> list[str]:
    if not chunks or min_chunk_size <= 0:
        return [c for c in chunks if c and c.strip()]

    safe_max = int(max_chunk_size or 0)

    merged: list[str] = []
    buffer = ""
    for item in chunks:
        text = str(item or "")
        if not text.strip():
            continue
        if not buffer:
            buffer = text
            continue
        candidate = buffer + ("\n" if not buffer.endswith("\n") else "") + text
        can_merge = _approx_token_count(buffer) < min_chunk_size
        if can_merge and (safe_max <= 0 or _approx_token_count(candidate) <= safe_max):
            buffer = candidate
            continue
        merged.append(buffer)
        buffer = text
    if buffer:
        candidate = (
            merged[-1] + ("\n" if not merged[-1].endswith("\n") else "") + buffer
            if merged
            else buffer
        )
        if (
            merged
            and _approx_token_count(buffer) < min_chunk_size
            and (safe_max <= 0 or _approx_token_count(candidate) <= safe_max)
        ):
            merged[-1] = candidate
        else:
            merged.append(buffer)
    return merged


def _recursive_split_once(text: str, separator: str) -> list[str]:
    if not separator:
        return [text]
    if separator.startswith("re:"):
        try:
            parts = re.split(separator[3:], text)
            return [p for p in parts if p and p.strip()]
        except re.error:
            return [text]
    parts = text.split(separator)
    return [p for p in parts if p and p.strip()]


def _recursive_chunk_text(
    text: str,
    *,
    max_chunk_size: int,
    min_chunk_size: int,
    separators: Optional[list[str]] = None,
    max_depth: int = 8,
    fallback_overlap: int = 0,
) -> list[str]:
    """
    递归切块：优先按分隔符语义切分，超限时逐级下钻，最终回退固定窗口切块。
    """
    content = str(text or "")
    if not content.strip():
        return []

    if max_chunk_size <= 0:
        return [content]
    min_chunk_size = max(1, min(min_chunk_size, max_chunk_size))
    separators = separators or ["\n\n", "\n", "。", "；", "，", " "]

    if _approx_token_count(content) <= max_chunk_size:
        return [content]

    result: list[str] = []

    def _walk(piece: str, sep_idx: int, depth: int) -> None:
        piece = str(piece or "")
        if not piece.strip():
            return
        if _approx_token_count(piece) <= max_chunk_size:
            result.append(piece)
            return
        if depth >= max_depth:
            result.extend(_chunk_text_by_tokens(piece, max_chunk_size, fallback_overlap))
            return
        if sep_idx >= len(separators):
            result.extend(_chunk_text_by_tokens(piece, max_chunk_size, fallback_overlap))
            return

        separator = separators[sep_idx]
        parts = _recursive_split_once(piece, separator)
        if len(parts) <= 1:
            _walk(piece, sep_idx + 1, depth + 1)
            return

        joiner = "" if str(separator).startswith("re:") else str(separator)
        current = ""
        for part in parts:
            candidate = (current + joiner + part) if current else part
            if _approx_token_count(candidate) <= max_chunk_size:
                current = candidate
            else:
                if current:
                    _walk(current, sep_idx + 1, depth + 1)
                if _approx_token_count(part) > max_chunk_size:
                    _walk(part, sep_idx + 1, depth + 1)
                    current = ""
                else:
                    current = part
        if current:
            _walk(current, sep_idx + 1, depth + 1)

    _walk(content, 0, 0)
    return _merge_small_chunks(result, min_chunk_size, max_chunk_size=max_chunk_size)


def _chunk_text_recursive_with_long_doc_guard(
    text: str,
    *,
    max_chunk_size: int,
    min_chunk_size: int,
    separators: Optional[list[str]] = None,
    max_depth: int = 8,
    long_doc_threshold_tokens: int = 16000,
    long_doc_window_tokens: int = 4000,
    long_doc_overlap_tokens: int = 200,
    fallback_overlap: int = 0,
) -> list[str]:
    """
    长文档保护：
    1) 文档超长时先按固定窗口分段，避免递归深度过深
    2) 每个分段内再做递归切块
    """
    content = str(text or "")
    if not content.strip():
        return []

    token_count = _approx_token_count(content)
    if token_count <= long_doc_threshold_tokens:
        return _recursive_chunk_text(
            content,
            max_chunk_size=max_chunk_size,
            min_chunk_size=min_chunk_size,
            separators=separators,
            max_depth=max_depth,
            fallback_overlap=fallback_overlap,
        )

    pre_segments = _chunk_text_by_tokens(
        content,
        max(1, long_doc_window_tokens),
        max(0, long_doc_overlap_tokens),
    )
    final_chunks: list[str] = []
    for seg in pre_segments:
        final_chunks.extend(
            _recursive_chunk_text(
                seg,
                max_chunk_size=max_chunk_size,
                min_chunk_size=min_chunk_size,
                separators=separators,
                max_depth=max_depth,
                fallback_overlap=fallback_overlap,
            )
        )
    return _merge_small_chunks(final_chunks, min_chunk_size, max_chunk_size=max_chunk_size)


def recursive_chunk_text(
    text: str,
    *,
    max_chunk_size: int,
    min_chunk_size: int,
    separators: Optional[list[str]] = None,
    max_depth: int = 8,
    long_doc_threshold_tokens: int = 16000,
    long_doc_window_tokens: int = 4000,
    long_doc_overlap_tokens: int = 200,
    fallback_overlap: int = 0,
) -> list[str]:
    """对外暴露的递归切块工具函数。"""
    return _chunk_text_recursive_with_long_doc_guard(
        text,
        max_chunk_size=max_chunk_size,
        min_chunk_size=min_chunk_size,
        separators=separators,
        max_depth=max_depth,
        long_doc_threshold_tokens=long_doc_threshold_tokens,
        long_doc_window_tokens=long_doc_window_tokens,
        long_doc_overlap_tokens=long_doc_overlap_tokens,
        fallback_overlap=fallback_overlap,
    )


def build_chunk_records(
    texts: list[str],
    references: Optional[list[str]],
    chunk_size: int,
    overlap: int,
    recursive_enabled: bool = False,
    recursive_max_chunk_size: Optional[int] = None,
    recursive_min_chunk_size: Optional[int] = None,
    recursive_separators: Optional[list[str]] = None,
    recursive_max_depth: int = 8,
    recursive_long_doc_threshold_tokens: int = 16000,
    recursive_long_doc_window_tokens: int = 4000,
    recursive_long_doc_overlap_tokens: int = 200,
) -> list[dict]:
    """
    统一分块与索引 ID 生成逻辑，供 LightRAG 与 ModularNaiveRAG 复用。

    返回字段：
        - content/reference/file_id/chunk_id/chunk_cnt/chunk_uid
    """
    if references is None:
        references = [f"doc_{i}" for i in range(len(texts))]
    if len(references) != len(texts):
        raise ValueError("references 与 texts 数量不一致")

    all_chunks: list[dict] = []
    for text, ref in zip(texts, references):
        if recursive_enabled:
            max_sz = int(recursive_max_chunk_size or chunk_size)
            min_sz = int(
                recursive_min_chunk_size
                if recursive_min_chunk_size is not None
                else max(1, max_sz // 4)
            )
            pieces = _chunk_text_recursive_with_long_doc_guard(
                text,
                max_chunk_size=max_sz,
                min_chunk_size=min_sz,
                separators=recursive_separators,
                max_depth=max(1, int(recursive_max_depth)),
                long_doc_threshold_tokens=max(1, int(recursive_long_doc_threshold_tokens)),
                long_doc_window_tokens=max(1, int(recursive_long_doc_window_tokens)),
                long_doc_overlap_tokens=max(0, int(recursive_long_doc_overlap_tokens)),
                fallback_overlap=max(0, int(overlap)),
            )
        else:
            pieces = _chunk_text_by_tokens(text, chunk_size, overlap)
        file_id = str(_md5_int(ref))
        cnt = len(pieces)
        for idx, piece in enumerate(pieces):
            chunk_id = str(idx + 1)
            chunk_uid = f"{file_id}:{chunk_id}"
            all_chunks.append(
                {
                    "content": piece,
                    "reference": ref,
                    "file_id": file_id,
                    "chunk_id": chunk_id,
                    "chunk_cnt": str(cnt),
                    "chunk_uid": chunk_uid,
                }
            )
    return all_chunks


# ---------------------------------------------------------------------------
# ModularNaiveRAG
# ---------------------------------------------------------------------------

class ModularNaiveRAG:
    """
    模块化 Naive RAG 适配器。

    职责:
        1. 文档分块 + OpenSearch 索引（insert 阶段）
        2. BM25 + HNSW ANN 混合检索 + RRF 融合 + 可选 Rerank（query 阶段）
        3. Small2Big 上下文扩展
        4. 上下文格式化（供 LightRAG LLM 使用）

    Parameters (config dict)
    ------------------------
    opensearch : dict         -- {host, port, user, password}
    index_name : str          -- OpenSearch 索引名
    embedding_dim : int       -- 向量维度
    embedding_field : str     -- OpenSearch 向量字段名
    segment_field : str       -- 分词字段名
    chunk_token_size : int    -- 分块 token 大小
    chunk_overlap_token_size : int
    retrieval : dict          -- 检索超参（mode, fulltext_top_n, embedding_top_n, ...）
    reranker : dict           -- Reranker HTTP 服务配置
    pipeline : dict           -- 管线开关（enable_small2big, ...）
    """

    def __init__(self, config: dict):
        self.config = config
        self.index_name = config["index_name"]
        self.embedding_dim = config["embedding_dim"]
        self.embedding_field = config.get(
            "embedding_field", f"embedding_{config['embedding_dim']}_vec"
        )
        self.segment_field = config.get("segment_field", "knowledge_content_seg")
        self.chunk_token_size = config.get("chunk_token_size", 1200)
        self.chunk_overlap_token_size = config.get("chunk_overlap_token_size", 100)
        self.naive_chunk_token_size = config.get("naive_chunk_token_size", 0)
        self.naive_chunk_overlap_token_size = config.get("naive_chunk_overlap_token_size", 50)
        self.recursive_chunking_enabled = bool(config.get("recursive_chunking_enabled", False))
        self.recursive_chunk_max = int(
            config.get("recursive_chunk_max", self.chunk_token_size)
        )
        self.recursive_chunk_min = int(
            config.get("recursive_chunk_min", max(1, self.recursive_chunk_max // 4))
        )
        self.recursive_chunk_logic = config.get("recursive_chunk_logic") or [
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
        self.recursive_chunk_max_depth = int(config.get("recursive_chunk_max_depth", 8))
        self.recursive_long_doc_threshold_tokens = int(
            config.get("recursive_long_doc_threshold_tokens", 16000)
        )
        self.recursive_long_doc_window_tokens = int(
            config.get("recursive_long_doc_window_tokens", 4000)
        )
        self.recursive_long_doc_overlap_tokens = int(
            config.get("recursive_long_doc_overlap_tokens", 200)
        )
        # Vector method (explicit ANN/HNSW config for OpenSearch)
        self.vector_method = str(config.get("vector_method", "hnsw")).strip().lower()
        self.vector_engine = str(config.get("vector_engine", "nmslib")).strip().lower()
        self.vector_space_type = str(
            config.get("vector_space_type", "cosinesimil")
        ).strip().lower()
        self.hnsw_m = int(config.get("hnsw_m", 24))
        self.hnsw_ef_construction = int(config.get("hnsw_ef_construction", 128))
        self.hnsw_ef_search = int(config.get("hnsw_ef_search", 128))

        self.async_embedding_func: Optional[Callable] = None

        # --- services ---
        self.os_service = OpenSearchService(config["opensearch"])
        self.segment_service = SegmentService(
            {"model": "jieba", "url": "local://jieba"}
        )

        # reranker（可选 HTTP 服务）
        reranker_cfg = config.get("reranker", {})
        self.reranker: Optional[RerankerService] = None
        if reranker_cfg.get("enabled") and reranker_cfg.get("url"):
            self.reranker = RerankerService(reranker_cfg)

        # --- retrieval pipeline ---
        ret_cfg = config.get("retrieval", {})
        self.retrieval_mode = ret_cfg.get("mode", "hybrid")

        self.fulltext_retriever = FullTextRetriever(
            self.os_service, self.segment_service, [self.segment_field]
        )
        self.embedding_retriever = EmbeddingRetriever(
            os_service=self.os_service,
            embedding_service=None,
            field_name=self.embedding_field,
            max_length=self.embedding_dim,
        )

        hybrid_config = {
            "fulltext": {"top_n": ret_cfg.get("fulltext_top_n", 20)},
            "embedding": {
                "top_n": ret_cfg.get("embedding_top_n", 20),
                "score_threshold": ret_cfg.get("embedding_score_threshold", 0.25),
            },
            "coarse": {
                "rrf_k": ret_cfg.get("rrf_k", 60),
                "top_n": ret_cfg.get("coarse_top_n", 20),
            },
            "reranker": {
                "max_length": reranker_cfg.get("max_length", 1024),
                "score_threshold": reranker_cfg.get("score_threshold", 0.1),
                "top_n": reranker_cfg.get("top_n", 10),
            },
        }
        self.hybrid_retriever = HybridRetriever(
            fulltext=self.fulltext_retriever,
            embedding=self.embedding_retriever,
            reranker=self.reranker if reranker_cfg.get("enabled") else None,
            config=hybrid_config,
        )

        # --- small2big ---
        pipeline_cfg = config.get("pipeline", {})
        self.enable_small2big = pipeline_cfg.get("enable_small2big", False)
        self.small2big = Small2BigRetriever(
            os_service=self.os_service,
            doc_field="file_id",
            chunk_field="chunk_id",
        )
        self.small2big_prev = pipeline_cfg.get("small2big_prev", 1)
        self.small2big_next = pipeline_cfg.get("small2big_next", 1)

        self.formatter = KnowledgeFormatter()
        self._initialized = False

        # --- QA 例题索引 ---
        self.qa_index_name: Optional[str] = config.get("qa_index_name")
        self.qa_top_n: int = int(config.get("qa_top_n", 3))
        self.qa_retrieval_mode: str = str(
            config.get("qa_retrieval_mode", self.retrieval_mode)
        )
        self._qa_initialized = False

    def _safe_int(self, value: Any, default: int) -> int:
        try:
            return int(str(value))
        except (TypeError, ValueError):
            return default

    def _trim_overlap_prefix(self, prev_text: str, curr_text: str) -> str:
        """
        文本层 overlap 裁剪：
        在 [min_len, max_len] 范围内搜索 prev 尾部与 curr 头部的最大重叠，
        找到后裁掉 curr 的重叠前缀。
        """
        if not prev_text or not curr_text:
            return curr_text

        # 保守阈值：避免误裁剪短公共子串（如“因此”“所以”）
        min_len = 20
        # 将 token overlap 转为字符探测上限（经验值，中文场景偏保守）
        max_len = max(64, int(self.chunk_overlap_token_size * 8))
        max_len = min(max_len, len(prev_text), len(curr_text))
        if max_len < min_len:
            return curr_text

        for n in range(max_len, min_len - 1, -1):
            if prev_text.endswith(curr_text[:n]):
                return curr_text[n:]
        return curr_text

    def _stitch_rows_with_overlap(self, rows: list[dict]) -> tuple[str, list[str]]:
        """
        将一个区间内的连续 chunk 按 chunk_id 拼接，并做文本 overlap 裁剪。
        返回：
            - stitched_text
            - 参与拼接的 chunk_id 列表
        """
        ordered = sorted(
            rows,
            key=lambda h: self._safe_int(h.get("_source", {}).get("chunk_id", "0"), 0),
        )
        pieces: list[str] = []
        chunk_ids: list[str] = []
        prev_text = ""

        for hit in ordered:
            src = hit.get("_source", {})
            raw = str(src.get("knowledge_content", "") or "")
            if not raw.strip():
                continue
            cid = str(src.get("chunk_id", "") or "")
            if cid:
                chunk_ids.append(cid)
            if not pieces:
                pieces.append(raw)
                prev_text = raw
                continue
            trimmed = self._trim_overlap_prefix(prev_text, raw)
            if trimmed:
                pieces.append(trimmed)
            prev_text = raw

        return "".join(pieces), chunk_ids

    def _build_small2big_merged_hits(self, hits: list[dict]) -> list[dict]:
        """
        真正 Small2Big：
        1) 命中块扩窗为区间
        2) 文档内区间合并（处理区间 overlap）
        3) 拉取区间 chunk 并拼接（处理文本 overlap）
        """
        intervals_by_doc: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
        for rank, hit in enumerate(hits):
            src = hit.get("_source", {})
            file_id = str(src.get("file_id", "") or "").strip()
            if not file_id:
                continue
            chunk_cnt = max(1, self._safe_int(src.get("chunk_cnt", "1"), 1))
            chunk_id = self._safe_int(src.get("chunk_id", "1"), 1)
            chunk_id = min(max(1, chunk_id), chunk_cnt)
            start = max(1, chunk_id - self.small2big_prev)
            end = min(chunk_cnt, chunk_id + self.small2big_next)
            intervals_by_doc[file_id].append((start, end, rank, chunk_cnt))

        if not intervals_by_doc:
            return hits

        merged_plan: list[dict[str, Any]] = []
        for file_id, spans in intervals_by_doc.items():
            spans.sort(key=lambda x: (x[0], x[1], x[2]))
            cur_start, cur_end, cur_rank, cur_cnt = spans[0]
            for start, end, rank, cnt in spans[1:]:
                # 区间层 overlap 处理：重叠或相邻直接合并
                if start <= cur_end + 1:
                    cur_end = max(cur_end, end)
                    cur_rank = min(cur_rank, rank)
                    cur_cnt = max(cur_cnt, cnt)
                else:
                    merged_plan.append(
                        {
                            "file_id": file_id,
                            "start": cur_start,
                            "end": cur_end,
                            "rank": cur_rank,
                            "chunk_cnt": cur_cnt,
                        }
                    )
                    cur_start, cur_end, cur_rank, cur_cnt = start, end, rank, cnt
            merged_plan.append(
                {
                    "file_id": file_id,
                    "start": cur_start,
                    "end": cur_end,
                    "rank": cur_rank,
                    "chunk_cnt": cur_cnt,
                }
            )

        merged_plan.sort(key=lambda x: (x["rank"], x["file_id"], x["start"]))
        merged_hits: list[dict] = []
        for item in merged_plan:
            span_rows = self.small2big.retrieve_context(
                index_name=self.index_name,
                doc_id=str(item["file_id"]),
                chunk_id=int(item["start"]),
                chunk_cnt=int(item["chunk_cnt"]),
                prev_num=0,
                next_num=max(0, int(item["end"]) - int(item["start"])),
            )
            if not span_rows:
                continue
            stitched, chunk_ids = self._stitch_rows_with_overlap(span_rows)
            if not stitched.strip():
                continue
            first_src = span_rows[0].get("_source", {})
            merged_hits.append(
                {
                    "_index": self.index_name,
                    "_id": f'{item["file_id"]}:{item["start"]}-{item["end"]}',
                    "_score": 1.0 / (1 + int(item["rank"])),
                    "_source": {
                        "knowledge_content": stitched,
                        "document": first_src.get("document", ""),
                        "file_id": str(item["file_id"]),
                        "chunk_id": str(item["start"]),
                        "chunk_cnt": str(item["chunk_cnt"]),
                        "chunk_uid": f'{item["file_id"]}:{item["start"]}-{item["end"]}',
                        "chunk_span": f'{item["start"]}-{item["end"]}',
                        "chunk_ids": chunk_ids,
                    },
                }
            )

        return merged_hits or hits

    # ------------------------------------------------------------------
    # Index mapping（根据 embedding_dim 动态生成）
    # ------------------------------------------------------------------

    def _generate_mapping(self) -> dict:
        vector_mapping: dict = {
            "type": "knn_vector",
            "dimension": self.embedding_dim,
        }
        # Explicitly set HNSW ANN method to avoid relying on cluster defaults.
        if self.vector_method == "hnsw":
            vector_mapping["method"] = {
                "name": "hnsw",
                "engine": self.vector_engine,
                "space_type": self.vector_space_type,
                "parameters": {
                    "m": self.hnsw_m,
                    "ef_construction": self.hnsw_ef_construction,
                },
            }

        return {
            "settings": {
                "index": {
                    "number_of_shards": 2,
                    "number_of_replicas": 0,
                    "refresh_interval": "10s",
                    "knn.algo_param.ef_search": self.hnsw_ef_search,
                    "similarity": {
                        "custom_bm25": {
                            "type": "BM25",
                            "k1": "1.2",
                            "b": "0.75",
                        }
                    },
                    "knn": True,
                }
            },
            "mappings": {
                "properties": {
                    "knowledge_content": {"type": "keyword", "index": False},
                    self.segment_field: {
                        "type": "text",
                        "analyzer": "whitespace",
                        "similarity": "custom_bm25",
                    },
                    self.embedding_field: vector_mapping,
                    "document": {"type": "keyword"},
                    "file_id": {"type": "keyword"},
                    "chunk_id": {"type": "keyword"},
                    "chunk_cnt": {"type": "keyword"},
                    "chunk_uid": {"type": "keyword"},
                    "upload_time": {"type": "keyword"},
                }
            },
        }

    def _generate_qa_mapping(self) -> dict:
        """为 QA 例题索引生成 OpenSearch mapping。

        结构与 doc 索引类似（复用相同的 BM25 + HNSW ANN 混合检索），
        但将 knowledge_content 存储 question、新增 answer 字段。
        """
        vector_mapping: dict = {
            "type": "knn_vector",
            "dimension": self.embedding_dim,
        }
        if self.vector_method == "hnsw":
            vector_mapping["method"] = {
                "name": "hnsw",
                "engine": self.vector_engine,
                "space_type": self.vector_space_type,
                "parameters": {
                    "m": self.hnsw_m,
                    "ef_construction": self.hnsw_ef_construction,
                },
            }

        return {
            "settings": {
                "index": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                    "refresh_interval": "10s",
                    "knn.algo_param.ef_search": self.hnsw_ef_search,
                    "similarity": {
                        "custom_bm25": {
                            "type": "BM25",
                            "k1": "1.2",
                            "b": "0.75",
                        }
                    },
                    "knn": True,
                }
            },
            "mappings": {
                "properties": {
                    "knowledge_content": {"type": "keyword", "index": False},
                    "answer": {"type": "keyword", "index": False},
                    self.segment_field: {
                        "type": "text",
                        "analyzer": "whitespace",
                        "similarity": "custom_bm25",
                    },
                    self.embedding_field: vector_mapping,
                    "category": {"type": "keyword"},
                    "upload_time": {"type": "keyword"},
                }
            },
        }

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    async def initialize(self, async_embedding_func: Callable) -> None:
        """
        初始化适配器。

        Args:
            async_embedding_func: run_math_lightrag.py 中的异步 embedding 函数，
                                  签名 async (texts: list[str]) -> np.ndarray
        """
        self.async_embedding_func = async_embedding_func
        mapping = self._generate_mapping()
        self.os_service.ensure_index(self.index_name, mapping)
        count = self.os_service.count(self.index_name)
        self._initialized = True
        print(f"  ModularNaiveRAG initialized (index={self.index_name}, docs={count})")

    async def initialize_qa(self) -> None:
        """初始化 QA 例题索引（需在 initialize 之后调用）。"""
        if not self.qa_index_name:
            return
        if not self._initialized:
            raise RuntimeError("Call initialize() before initialize_qa()")
        mapping = self._generate_qa_mapping()
        self.os_service.ensure_index(self.qa_index_name, mapping)
        count = self.os_service.count(self.qa_index_name)
        self._qa_initialized = True
        print(f"  ModularNaiveRAG QA initialized (index={self.qa_index_name}, docs={count})")

    # ------------------------------------------------------------------
    # 二次切块：大块 → 小块（提高向量检索细粒度，配合 Small2Big）
    # ------------------------------------------------------------------

    def _sub_chunk_records(self, chunk_records: list[dict]) -> list[dict]:
        """
        将 LightRAG 的大块进一步切成小块用于细粒度向量检索。

        LightRAG 使用大块（如 1200 tokens）做实体/关系抽取，
        这里将大块二次切分为小块（如 300 tokens）索引到 OpenSearch，
        配合 Small2Big 在检索命中后回溯相邻小块恢复上下文。

        若 naive_chunk_token_size <= 0 或 >= chunk_token_size 则原样返回。
        """
        sub_chunk_enabled = (
            self.naive_chunk_token_size > 0
            and self.naive_chunk_token_size < self.chunk_token_size
        )
        if not self.recursive_chunking_enabled and not sub_chunk_enabled:
            return chunk_records

        grouped: dict[str, list[dict]] = {}
        for rec in chunk_records:
            grouped.setdefault(rec["file_id"], []).append(rec)

        result: list[dict] = []
        for fid, recs in grouped.items():
            recs.sort(key=lambda x: int(x["chunk_id"]))
            reference = recs[0].get("reference", "unknown_source")

            sub_chunks: list[dict] = []
            for rec in recs:
                if self.recursive_chunking_enabled:
                    pieces = _chunk_text_recursive_with_long_doc_guard(
                        rec["content"],
                        max_chunk_size=max(1, self.recursive_chunk_max),
                        min_chunk_size=max(
                            1, min(self.recursive_chunk_min, self.recursive_chunk_max)
                        ),
                        separators=self.recursive_chunk_logic,
                        max_depth=max(1, self.recursive_chunk_max_depth),
                        long_doc_threshold_tokens=max(
                            1, self.recursive_long_doc_threshold_tokens
                        ),
                        long_doc_window_tokens=max(1, self.recursive_long_doc_window_tokens),
                        long_doc_overlap_tokens=max(
                            0, self.recursive_long_doc_overlap_tokens
                        ),
                        fallback_overlap=max(0, self.naive_chunk_overlap_token_size),
                    )
                else:
                    pieces = _chunk_text_by_tokens(
                        rec["content"],
                        self.naive_chunk_token_size,
                        self.naive_chunk_overlap_token_size,
                    )
                if not pieces:
                    pieces = [rec["content"]]
                for piece in pieces:
                    sub_chunks.append(
                        {"content": piece, "reference": reference, "file_id": fid}
                    )

            cnt = len(sub_chunks)
            for idx, sc in enumerate(sub_chunks, 1):
                sc["chunk_id"] = str(idx)
                sc["chunk_cnt"] = str(cnt)
                sc["chunk_uid"] = f"{fid}:{idx}"
            result.extend(sub_chunks)

        return result

    # ------------------------------------------------------------------
    # 文档索引
    # ------------------------------------------------------------------

    async def index_documents(
        self,
        texts: list[str],
        references: Optional[list[str]] = None,
        chunk_records: Optional[list[dict]] = None,
        batch_size: int = 10,
    ) -> int:
        """
        对原始文档进行分块、embedding、分词后索引到 OpenSearch。

        Args:
            texts: 原始文档列表（与 LightRAG ainsert 的输入相同）
            references: 文档引用名（与 texts 一一对应，默认 doc_0, doc_1, ...）
            chunk_records: 预分块记录（若提供则跳过本地分块，直接索引）
            batch_size: embedding 批处理大小

        Returns:
            索引的 chunk 总数
        """
        if not self._initialized:
            raise RuntimeError("Call initialize() first")
        all_chunks = chunk_records or build_chunk_records(
            texts=texts,
            references=references,
            chunk_size=self.chunk_token_size,
            overlap=self.chunk_overlap_token_size,
            recursive_enabled=self.recursive_chunking_enabled,
            recursive_max_chunk_size=self.recursive_chunk_max,
            recursive_min_chunk_size=self.recursive_chunk_min,
            recursive_separators=self.recursive_chunk_logic,
            recursive_max_depth=self.recursive_chunk_max_depth,
            recursive_long_doc_threshold_tokens=self.recursive_long_doc_threshold_tokens,
            recursive_long_doc_window_tokens=self.recursive_long_doc_window_tokens,
            recursive_long_doc_overlap_tokens=self.recursive_long_doc_overlap_tokens,
        )
        return await self.index_chunk_records(all_chunks, batch_size=batch_size)

    async def index_chunk_records(
        self, chunk_records: list[dict], batch_size: int = 10
    ) -> int:
        """
        直接索引外部已分块的 chunk 记录（用于与 LightRAG 内部分块复用）。
        必填字段：content/reference/file_id/chunk_id/chunk_cnt（chunk_uid 可选）
        """
        if not self._initialized:
            raise RuntimeError("Call initialize() first")
        if not chunk_records:
            return 0

        normalized_chunks: list[dict] = []
        for item in chunk_records:
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            reference = str(item.get("reference", "unknown_source"))
            file_id = str(item.get("file_id", _md5_int(reference)))
            chunk_id = str(item.get("chunk_id", "1"))
            chunk_cnt = str(item.get("chunk_cnt", "1"))
            chunk_uid = str(item.get("chunk_uid", f"{file_id}:{chunk_id}"))
            normalized_chunks.append(
                {
                    "content": content,
                    "reference": reference,
                    "file_id": file_id,
                    "chunk_id": chunk_id,
                    "chunk_cnt": chunk_cnt,
                    "chunk_uid": chunk_uid,
                }
            )

        if not normalized_chunks:
            return 0

        parent_count = len(normalized_chunks)
        normalized_chunks = self._sub_chunk_records(normalized_chunks)

        unique_docs = len({chunk["file_id"] for chunk in normalized_chunks})
        if len(normalized_chunks) != parent_count:
            print(
                f"\n  ModularNaiveRAG: sub-chunked {parent_count} parent chunks "
                f"-> {len(normalized_chunks)} small chunks "
                f"({self.naive_chunk_token_size} tokens each) from {unique_docs} documents"
            )
        else:
            print(
                f"\n  ModularNaiveRAG: indexing {len(normalized_chunks)} chunks "
                f"from {unique_docs} documents"
            )

        total = 0
        num_batches = (len(normalized_chunks) + batch_size - 1) // batch_size
        for b_start in range(0, len(normalized_chunks), batch_size):
            batch = normalized_chunks[b_start : b_start + batch_size]
            batch_texts = [c["content"] for c in batch]

            embeddings = await self.async_embedding_func(batch_texts)
            segments = await asyncio.to_thread(
                lambda: [
                    self.segment_service.predict([t])[0]["segment"]
                    for t in batch_texts
                ]
            )

            docs: list[dict] = []
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for i, chunk in enumerate(batch):
                emb = embeddings[i]
                if isinstance(emb, np.ndarray):
                    emb = emb.tolist()
                elif hasattr(emb, "tolist"):
                    emb = emb.tolist()
                docs.append(
                    {
                        "id": _md5_int(f'{chunk["chunk_uid"]}:{chunk["content"]}'),
                        "data": {
                            "knowledge_content": chunk["content"],
                            self.embedding_field: emb,
                            self.segment_field: segments[i],
                            "document": chunk["reference"],
                            "file_id": chunk["file_id"],
                            "chunk_id": chunk["chunk_id"],
                            "chunk_cnt": chunk["chunk_cnt"],
                            "chunk_uid": chunk["chunk_uid"],
                            "upload_time": now,
                        },
                    }
                )

            await asyncio.to_thread(self.os_service.bulk, self.index_name, docs)
            total += len(docs)

            b_num = b_start // batch_size + 1
            if num_batches > 1:
                print(f"    batch {b_num}/{num_batches}: {len(docs)} chunks")

        count = await asyncio.to_thread(self.os_service.count, self.index_name)
        print(f"  ModularNaiveRAG: indexed {total} chunks (total in index: {count})")
        return total

    # ------------------------------------------------------------------
    # QA 例题索引
    # ------------------------------------------------------------------

    async def index_qa_records(
        self, qa_records: list[dict], batch_size: int = 20
    ) -> int:
        """
        将 QA 例题数据索引到 OpenSearch QA 索引。

        Args:
            qa_records: QA 记录列表，每条必须包含 question / answer，
                        可选 category。
            batch_size: embedding 批处理大小

        Returns:
            索引的 QA 总数
        """
        if not self._qa_initialized:
            raise RuntimeError("Call initialize_qa() first")
        if not qa_records:
            return 0

        total = 0
        num_batches = (len(qa_records) + batch_size - 1) // batch_size
        for b_start in range(0, len(qa_records), batch_size):
            batch = qa_records[b_start : b_start + batch_size]
            questions = [str(r.get("question", "")).strip() for r in batch]

            embeddings = await self.async_embedding_func(questions)
            segments = await asyncio.to_thread(
                lambda qs=questions: [
                    self.segment_service.predict([q])[0]["segment"] for q in qs
                ]
            )

            docs: list[dict] = []
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for i, rec in enumerate(batch):
                question = str(rec.get("question", "")).strip()
                answer = str(rec.get("answer", "")).strip()
                if not question:
                    continue
                emb = embeddings[i]
                if isinstance(emb, np.ndarray):
                    emb = emb.tolist()
                elif hasattr(emb, "tolist"):
                    emb = emb.tolist()
                doc_id = _md5_int(question)
                docs.append(
                    {
                        "id": doc_id,
                        "data": {
                            "knowledge_content": question,
                            "answer": answer,
                            self.embedding_field: emb,
                            self.segment_field: segments[i],
                            "category": str(rec.get("category", "")),
                            "upload_time": now,
                        },
                    }
                )

            if docs:
                await asyncio.to_thread(
                    self.os_service.bulk, self.qa_index_name, docs
                )
                total += len(docs)

            b_num = b_start // batch_size + 1
            if num_batches > 1:
                print(f"    QA batch {b_num}/{num_batches}: {len(docs)} pairs")

        count = await asyncio.to_thread(
            self.os_service.count, self.qa_index_name
        )
        print(
            f"  ModularNaiveRAG: indexed {total} QA pairs "
            f"(total in QA index: {count})"
        )
        return total

    # ------------------------------------------------------------------
    # QA 例题检索
    # ------------------------------------------------------------------

    async def retrieve_qa(
        self, query: str, top_n: Optional[int] = None
    ) -> list[dict]:
        """
        从 QA 索引检索与 query 最相关的数学例题。

        检索方式与 doc 索引相同（BM25 + HNSW ANN 混合检索），
        但搜索的目标是 question 字段。

        Returns:
            OpenSearch hit 列表，_source 中包含 knowledge_content (question)
            和 answer。
        """
        if not self._qa_initialized:
            return []

        effective_top_n = (
            top_n if isinstance(top_n, int) and top_n > 0 else self.qa_top_n
        )

        query_emb = await self.async_embedding_func([query])
        query_emb_list = query_emb[0]
        if isinstance(query_emb_list, np.ndarray):
            query_emb_list = query_emb_list.tolist()
        elif hasattr(query_emb_list, "tolist"):
            query_emb_list = query_emb_list.tolist()

        qa_mode = self.qa_retrieval_mode

        if qa_mode == "embedding_only":
            hits = await asyncio.to_thread(
                self.embedding_retriever.retrieve,
                query,
                [self.qa_index_name],
                top_n=effective_top_n,
                score_threshold=0.0,
                query_embedding=query_emb_list,
            )
        elif qa_mode == "fulltext_only":
            hits = await asyncio.to_thread(
                self.fulltext_retriever.retrieve,
                query,
                [self.qa_index_name],
                top_n=effective_top_n,
            )
        else:
            hits = await asyncio.to_thread(
                self.hybrid_retriever.retrieve,
                query,
                [self.qa_index_name],
                query_embedding=query_emb_list,
            )

        if len(hits) > effective_top_n:
            hits = hits[:effective_top_n]

        return hits

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------

    async def retrieve(self, query: str, top_n: Optional[int] = None) -> list[dict]:
        """
        从 OpenSearch 检索相关文本块（BM25 + HNSW ANN 混合检索）。

        Returns:
            OpenSearch hit 列表，每个元素包含 _source、_score 等字段。
        """
        if not self._initialized:
            raise RuntimeError("Call initialize() first")

        # region agent log
        _agent_debug_log(
            run_id="initial",
            hypothesis_id="H4",
            location="modular_naive_rag.py:1223",
            message="modular retrieve entered",
            data={
                "retrieval_mode": self.retrieval_mode,
                "top_n": top_n,
                "query_len": len(query or ""),
            },
        )
        # endregion

        query_emb = await self.async_embedding_func([query])
        query_emb_list = query_emb[0]
        if isinstance(query_emb_list, np.ndarray):
            query_emb_list = query_emb_list.tolist()
        elif hasattr(query_emb_list, "tolist"):
            query_emb_list = query_emb_list.tolist()

        # region agent log
        _agent_debug_log(
            run_id="initial",
            hypothesis_id="H4",
            location="modular_naive_rag.py:1243",
            message="query embedding prepared for retrieval",
            data={"embedding_dim": len(query_emb_list) if query_emb_list is not None else -1},
        )
        # endregion

        ret_cfg = self.config.get("retrieval", {})

        if self.retrieval_mode == "embedding_only":
            embedding_top_n = (
                top_n if isinstance(top_n, int) and top_n > 0 else ret_cfg.get("embedding_top_n", 20)
            )
            hits = await asyncio.to_thread(
                self.embedding_retriever.retrieve,
                query,
                [self.index_name],
                top_n=embedding_top_n,
                score_threshold=ret_cfg.get("embedding_score_threshold", 0.25),
                query_embedding=query_emb_list,
            )
        elif self.retrieval_mode == "fulltext_only":
            fulltext_top_n = (
                top_n if isinstance(top_n, int) and top_n > 0 else ret_cfg.get("fulltext_top_n", 20)
            )
            hits = await asyncio.to_thread(
                self.fulltext_retriever.retrieve,
                query,
                [self.index_name],
                top_n=fulltext_top_n,
            )
        else:
            hits = await asyncio.to_thread(
                self.hybrid_retriever.retrieve,
                query, [self.index_name], query_embedding=query_emb_list,
            )

        if self.enable_small2big and hits:
            hits = await asyncio.to_thread(self._build_small2big_merged_hits, hits)

        if isinstance(top_n, int) and top_n > 0 and len(hits) > top_n:
            hits = hits[:top_n]

        return hits

    # ------------------------------------------------------------------
    # 上下文构建
    # ------------------------------------------------------------------

    async def build_context(
        self, query: str, context_format: str = "simple", top_n: Optional[int] = None
    ) -> tuple[str, list[dict]]:
        """
        检索 + 上下文格式化。

        Args:
            query: 用户查询
            context_format: "simple" / "detailed" / "json"

        Returns:
            (context_string, raw_hits)
        """
        hits = await self.retrieve(query, top_n=top_n)
        if not hits:
            return "", []

        if context_format == "json":
            chunks = []
            for i, hit in enumerate(hits):
                src = hit.get("_source", {})
                chunks.append(
                    {
                        "reference_id": i + 1,
                        "content": src.get("knowledge_content", ""),
                        "reference": src.get("document", ""),
                    }
                )
            context = "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks)
        elif context_format == "detailed":
            parts = []
            for i, hit in enumerate(hits):
                src = hit.get("_source", {})
                content = src.get("knowledge_content", "")
                ref = src.get("document", "")
                parts.append(f"[{i + 1}] ({ref})\n{content}")
            context = "\n\n".join(parts)
        else:
            parts = []
            for i, hit in enumerate(hits):
                src = hit.get("_source", {})
                content = src.get("knowledge_content", "")
                parts.append(f"[{i + 1}] {content}")
            body = "\n\n".join(parts)
            context = f"---参考文档片段---\n\n{body}"

        return context, hits

    # ------------------------------------------------------------------
    # 完整查询
    # ------------------------------------------------------------------

    async def query(
        self,
        query_str: str,
        llm_func: Callable,
        *,
        retrieval_query: Optional[str] = None,
        system_prompt: Optional[str] = None,
        response_type: str = "Multiple Paragraphs",
        context_format: str = "simple",
        stream: bool = False,
    ) -> str:
        """
        完整的模块化 naive 查询: 检索 + 上下文 + LLM 生成。

        Args:
            query_str: 用户查询
            llm_func: 异步 LLM 函数（run_math_lightrag.py 的 llm_model_func）
            retrieval_query: 用于检索的查询（默认与 query_str 一致）
            system_prompt: 自定义系统提示词
            response_type: 响应格式
            context_format: 上下文格式化方式
            stream: 是否流式输出

        Returns:
            LLM 生成的回答
        """
        query_for_retrieval = retrieval_query or query_str
        context, hits = await self.build_context(query_for_retrieval, context_format)

        if not context:
            return "No relevant context found for the query."

        if system_prompt is None:
            system_prompt = (
                "---Role---\n\n"
                "You are a helpful assistant responding to user questions "
                "about the provided documents.\n\n"
                "---Goal---\n\n"
                "Generate a response of the target length and format that "
                "responds to the user's question, summarizing all information "
                "in the input data tables appropriate for the response length "
                "and format, and incorporating any relevant general knowledge.\n\n"
                "If you don't know the answer or if the input data tables do "
                "not contain sufficient information to provide an answer, just "
                "say so. Do not make anything up.\n\n"
                "Points supported by data should list their data references "
                "as follows:\n\n"
                '"This is an example sentence supported by multiple data '
                'references [Data: Chunks (1, 3, 5)]"\n\n'
                "Do not list more than 5 record ids in a single reference. "
                'Instead, list the top 5 most relevant record ids and add '
                '"+more" to indicate that there are more.\n\n'
                f"---Target response length and format---\n\n"
                f"{response_type}\n\n"
                f"---Documents---\n\n"
                f"{context}\n\n"
                "Add sections and commentary to the response as appropriate "
                "for the length and format. Style the response in markdown. "
                "Respond in the same language as the user's question."
            )

        response = await llm_func(
            query_str,
            system_prompt=system_prompt,
        )
        return response

    # ------------------------------------------------------------------
    # 状态
    # ------------------------------------------------------------------

    def get_status(self) -> dict:
        count = self.os_service.count(self.index_name) if self._initialized else 0
        sub_chunk_active = (
            self.naive_chunk_token_size > 0
            and self.naive_chunk_token_size < self.chunk_token_size
        )
        qa_count = (
            self.os_service.count(self.qa_index_name)
            if self._qa_initialized and self.qa_index_name
            else 0
        )
        return {
            "initialized": self._initialized,
            "index_name": self.index_name,
            "doc_count": count,
            "retrieval_mode": self.retrieval_mode,
            "reranker_enabled": self.reranker is not None,
            "small2big_enabled": self.enable_small2big,
            "sub_chunking_enabled": sub_chunk_active,
            "naive_chunk_token_size": self.naive_chunk_token_size if sub_chunk_active else self.chunk_token_size,
            "embedding_dim": self.embedding_dim,
            "qa_initialized": self._qa_initialized,
            "qa_index_name": self.qa_index_name or "",
            "qa_doc_count": qa_count,
        }
