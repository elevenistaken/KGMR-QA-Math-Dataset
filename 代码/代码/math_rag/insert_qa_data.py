#!/usr/bin/env python3
"""
数学 QA 例题数据导入工具

独立于 LightRAG 知识图谱构建流程，用于将数学问答对导入 OpenSearch QA 索引。
导入的 QA 例题在 naive/mix 模式查询时作为外挂参考上下文拼接到 LLM prompt。

用法:
    # 导入 QA 数据
    python insert_qa_data.py --data-path /path/to/math_qa.jsonl

    # 清空后重新导入
    python insert_qa_data.py --data-path /path/to/math_qa.jsonl --clear

    # 查看 QA 索引状态
    python insert_qa_data.py --status

    # 测试检索效果
    python insert_qa_data.py --test-query "求函数 f(x)=x²-2x+1 的最小值"

数据格式 (JSONL，每行一个 JSON 对象):
    1) 标准字段:
       {"question": "...", "answer": "...", "category": "..."}
    2) 数学例题字段（自动映射）:
       {"query": "...", "response": "...", "category": "..."}
    其中 category 为可选字段。
    也支持 .json 文件（包含一个 JSON 数组）。
"""

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

_script_dir = str(Path(__file__).resolve().parent)
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

_lightrag_local = str(Path(__file__).resolve().parents[1] / "LightRAG-main")
if _lightrag_local not in sys.path:
    sys.path.insert(0, _lightrag_local)

from run_math_lightrag import (
    embedding_func,
    OPENSEARCH_HOST,
    OPENSEARCH_PORT,
    OPENSEARCH_USER,
    OPENSEARCH_PASSWORD,
    OPENSEARCH_INDEX_NAME,
    OPENSEARCH_QA_INDEX_NAME,
    OPENSEARCH_VECTOR_METHOD,
    OPENSEARCH_VECTOR_ENGINE,
    OPENSEARCH_VECTOR_SPACE_TYPE,
    OPENSEARCH_HNSW_M,
    OPENSEARCH_HNSW_EF_CONSTRUCTION,
    OPENSEARCH_HNSW_EF_SEARCH,
    EMBEDDING_DIM,
    EMBEDDING_BATCH_SIZE,
    MODULAR_RETRIEVAL_MODE,
    MODULAR_QA_RETRIEVAL_MODE,
    MODULAR_QA_TOP_N,
    CHUNK_TOKEN_SIZE,
    CHUNK_OVERLAP_TOKEN_SIZE,
    MODULAR_NAIVE_CHUNK_TOKEN_SIZE,
    MODULAR_NAIVE_CHUNK_OVERLAP_TOKEN_SIZE,
)
from modular_naive_rag import ModularNaiveRAG

KNOWLEDGE_POINT_PATTERN = re.compile(r"题目知识点\s*：")


# ---------------------------------------------------------------------------
# QA 数据加载
# ---------------------------------------------------------------------------

def _pick_text(obj: dict, keys: list[str]) -> str:
    """按候选字段顺序提取文本，并清理首尾空白。"""
    for key in keys:
        value = obj.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _normalize_qa_record(obj: dict) -> dict | None:
    """将不同字段风格统一为 question/answer/category。"""
    if not isinstance(obj, dict):
        return None

    # 兼容两类主字段：
    # - 标准：question / answer
    # - 数学例题：query / response
    question = _pick_text(obj, ["question", "query", "q"])
    answer = _pick_text(obj, ["answer", "response", "a"])
    if not question:
        return None
    # 过滤带“题目知识点：”说明段的答案，避免进入 QA 例题库。
    if answer and KNOWLEDGE_POINT_PATTERN.search(answer):
        return None

    category = _pick_text(obj, ["category", "subject", "topic", "grade"])

    normalized = {
        "question": question,
        "answer": answer,
    }
    if category:
        normalized["category"] = category
    return normalized


def load_qa_data(path: str) -> list[dict]:
    """从 JSONL 或 JSON 文件加载 QA 数据并规范字段。"""
    records: list[dict] = []
    ext = os.path.splitext(path)[1].lower()

    with open(path, "r", encoding="utf-8") as f:
        if ext == ".json":
            data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    normalized = _normalize_qa_record(item)
                    if normalized:
                        records.append(normalized)
            elif isinstance(data, dict):
                normalized = _normalize_qa_record(data)
                if normalized:
                    records = [normalized]
        else:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    normalized = _normalize_qa_record(obj)
                    if normalized:
                        records.append(normalized)
                except json.JSONDecodeError:
                    continue

    return records


# ---------------------------------------------------------------------------
# ModularNaiveRAG 配置构建（仅用于 QA 索引操作）
# ---------------------------------------------------------------------------

def _build_config() -> dict:
    return {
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
        "retrieval": {"mode": MODULAR_RETRIEVAL_MODE},
        "qa_index_name": OPENSEARCH_QA_INDEX_NAME,
        "qa_top_n": MODULAR_QA_TOP_N,
        "qa_retrieval_mode": MODULAR_QA_RETRIEVAL_MODE,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(
        description="数学 QA 例题数据导入工具（独立于 LightRAG 知识图谱构建流程）"
    )
    parser.add_argument(
        "--data-path", default="", help="QA 数据文件路径（JSONL/JSON）"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=EMBEDDING_BATCH_SIZE,
        help=f"embedding 批处理大小（默认 {EMBEDDING_BATCH_SIZE}）",
    )
    parser.add_argument(
        "--clear", action="store_true", help="清空 QA 索引后再导入"
    )
    parser.add_argument(
        "--status", action="store_true", help="仅查看 QA 索引状态"
    )
    parser.add_argument(
        "--test-query", default="", help="用给定查询测试 QA 检索效果"
    )
    args = parser.parse_args()

    if not args.status and not args.data_path and not args.test_query:
        parser.print_help()
        print("\n请指定 --data-path、--status 或 --test-query 之一。")
        sys.exit(1)

    # ---- 初始化 ----
    config = _build_config()
    mnr = ModularNaiveRAG(config)

    print(f"\n{'='*60}")
    print(f"  数学 QA 例题数据导入工具")
    print(f"{'='*60}")
    print(f"  OpenSearch : {OPENSEARCH_HOST}:{OPENSEARCH_PORT}")
    print(f"  QA 索引    : {OPENSEARCH_QA_INDEX_NAME}")
    print(f"  向量维度   : {EMBEDDING_DIM}")
    print(
        f"  HNSW       : m={OPENSEARCH_HNSW_M}, "
        f"ef_construction={OPENSEARCH_HNSW_EF_CONSTRUCTION}, "
        f"ef_search={OPENSEARCH_HNSW_EF_SEARCH}"
    )

    await mnr.initialize(embedding_func)
    await mnr.initialize_qa()

    try:
        status = mnr.get_status()
        print(f"\n  当前 QA 索引: {status['qa_doc_count']} 条记录")

        # ---- 仅查看状态 ----
        if args.status:
            print(f"    qa_initialized = {status['qa_initialized']}")
            print(f"    qa_index_name  = {status['qa_index_name']}")
            print(f"    doc_index      = {status['index_name']} ({status['doc_count']} docs)")
            return

        # ---- 清空 QA 索引 ----
        if args.clear:
            print(f"\n  正在清空 QA 索引: {OPENSEARCH_QA_INDEX_NAME} ...")
            mnr.os_service.delete_index(OPENSEARCH_QA_INDEX_NAME)
            await mnr.initialize_qa()
            print(f"  QA 索引已清空")

        # ---- 导入数据 ----
        if args.data_path:
            if not os.path.exists(args.data_path):
                print(f"\n  错误：文件不存在: {args.data_path}")
                sys.exit(1)

            print(f"\n  加载数据: {args.data_path}")
            records = load_qa_data(args.data_path)
            print(f"  共 {len(records)} 条有效 QA 记录")

            if not records:
                print(
                    "  警告：没有找到有效的 QA 记录（需要 question/query 字段）"
                )
            else:
                sample = records[0]
                q_preview = str(sample.get("question", ""))[:80]
                a_preview = str(sample.get("answer", ""))[:80]
                cat = sample.get("category", "")
                print(f"\n  数据预览（第 1 条）:")
                print(f"    Q: {q_preview}{'...' if len(str(sample.get('question',''))) > 80 else ''}")
                print(f"    A: {a_preview}{'...' if len(str(sample.get('answer',''))) > 80 else ''}")
                if cat:
                    print(f"    类别: {cat}")

                categories = {}
                for r in records:
                    c = r.get("category", "未分类")
                    categories[c] = categories.get(c, 0) + 1
                if len(categories) > 1 or "未分类" not in categories:
                    print(f"\n  类别分布:")
                    for c, cnt in sorted(
                        categories.items(), key=lambda x: -x[1]
                    ):
                        print(f"    {c}: {cnt} 条")

                print(f"\n  开始导入（batch_size={args.batch_size}）...")
                indexed = await mnr.index_qa_records(
                    records, batch_size=args.batch_size
                )
                print(f"\n  导入完成: {indexed} 条")

        # ---- 测试检索 ----
        if args.test_query:
            print(f"\n  测试检索: '{args.test_query}'")
            print(f"  检索 top_n={MODULAR_QA_TOP_N}, mode={MODULAR_QA_RETRIEVAL_MODE}")
            hits = await mnr.retrieve_qa(args.test_query)
            if not hits:
                print("  无结果（QA 索引可能为空或查询无匹配）")
            else:
                print(f"  命中 {len(hits)} 条:\n")
                for i, hit in enumerate(hits):
                    src = hit.get("_source", {})
                    question = str(src.get("knowledge_content", ""))
                    answer = str(src.get("answer", ""))
                    score = hit.get("_score", 0)
                    cat = src.get("category", "")
                    print(f"  [{i+1}] score={score:.4f}" + (f"  [{cat}]" if cat else ""))
                    print(f"      Q: {question[:120]}{'...' if len(question)>120 else ''}")
                    print(f"      A: {answer[:120]}{'...' if len(answer)>120 else ''}")
                    print()

        # ---- 最终状态 ----
        final = mnr.get_status()
        print(f"  最终 QA 索引状态: {final['qa_doc_count']} 条记录")

    finally:
        mnr.os_service.client.close()
        print(f"\n{'='*60}\n")


if __name__ == "__main__":
    asyncio.run(main())
