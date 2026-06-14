#!/usr/bin/env python3
"""
数学 RAG 召回评测（同源同库）

原则：
1) source_type=chunk   -> 仅用 chunks 库检索
2) source_type=qa      -> 仅用 qa 库检索
3) source_type=entity/relation -> 仅用 KG 检索链路（local/global/hybrid）

判定：
- StrictHit: 基于 ID/锚点严格命中（主指标）
- RerankerAssistHit: 严格未命中时，用 reranker 做辅助判定
- FinalHit = StrictHit OR RerankerAssistHit
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, *_a, **_kw):
        return iterable


STAGE_TO_TOKEN = {
    "小学": "primary",
    "初中": "junior",
    "高中": "senior",
    "primary": "primary",
    "junior": "junior",
    "senior": "senior",
}
DEFAULT_YAML = "/home/beau/lightrag/math_rag/math_rag.yaml"


@dataclass
class EvalRecord:
    qid: str
    stage: str
    source_type: str
    query_variant: str
    top_k: int
    query: str
    strict_hit: bool
    reranker_assist_hit: bool
    final_hit: bool
    strict_details: str
    reranker_score: float
    recall: float
    precise: float
    f1: float
    mrr: float
    latency_sec: float
    error: str = ""


def _replace_stage_token(base_value: str, target_token: str) -> str:
    # 使用“非字母数字”作为边界，确保 junior_kg / math_junior_rag_* 也能命中替换
    return re.sub(r"(?<![A-Za-z0-9])(primary|junior|senior)(?![A-Za-z0-9])", target_token, str(base_value or ""))


def _resolve_stage_token(stage_value: str) -> Optional[str]:
    stage_norm = str(stage_value or "").strip().lower()
    return STAGE_TO_TOKEN.get(stage_norm)


def _load_yaml(path: Path) -> dict:
    try:
        import yaml  # type: ignore
    except Exception as e:
        raise RuntimeError("请先安装 pyyaml: pip install pyyaml") from e
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_stage_templates(yaml_path: Path) -> Dict[str, str]:
    cfg = _load_yaml(yaml_path)
    wd = ((cfg.get("paths") or {}).get("working_dir")) or "/home/beau/lightrag/math_rag_final/junior_kg"
    mod = cfg.get("modular_naive") or {}
    doc = ((mod.get("opensearch") or {}).get("index_name")) or "math_junior_rag_chunks__qwen3_embedding_0_6b_1024"
    qa = ((mod.get("qa") or {}).get("index_name")) or "math_junior_rag_qa__qwen3_embedding_0_6b_1024"
    return {"working_dir": wd, "doc_index": doc, "qa_index": qa}


def set_stage_env(stage_cn: str, templates: Dict[str, str], args: argparse.Namespace):
    token = _resolve_stage_token(stage_cn)
    if not token:
        raise ValueError(f"未知学段: {stage_cn}")
    os.environ["WORKING_DIR"] = _replace_stage_token(templates["working_dir"], token)
    os.environ["OPENSEARCH_INDEX_NAME"] = _replace_stage_token(templates["doc_index"], token)
    os.environ["OPENSEARCH_QA_INDEX_NAME"] = _replace_stage_token(templates["qa_index"], token)
    # chunk / qa 各自检索模式可独立配置
    os.environ["MODULAR_RETRIEVAL_MODE"] = args.chunk_retrieval_mode
    os.environ["MODULAR_QA_RETRIEVAL_MODE"] = args.qa_retrieval_mode
    os.environ["MODULAR_QA_ENABLED"] = "true"
    os.environ["INTENT_ROUTING"] = "off"


def load_dataset(path: Path) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def choose_query_variants(row: dict, use_rewritten: bool) -> List[Tuple[str, str]]:
    out = []
    oq = str(row.get("original_query") or row.get("query") or "").strip()
    rq = str(row.get("rewritten_query") or "").strip()
    if oq:
        out.append(("original", oq))
    if use_rewritten and rq:
        out.append(("rewritten", rq))
    return out


def extract_chunk_ids_from_hit(hit: dict) -> List[str]:
    src = hit.get("_source", {}) if isinstance(hit, dict) else {}
    vals = []
    for k in ("chunk_uid", "chunk_id", "file_id", "document"):
        v = src.get(k)
        if v is not None:
            vals.append(str(v))
    # small2big / merged span 相关字段（OpenSearch chunk 检索常见）
    for k in ("parent_kg_chunk_id", "parent_chunk_id"):
        v = src.get(k)
        if v is not None:
            vals.append(str(v))
    hid = hit.get("_id")
    if hid is not None:
        vals.append(str(hid))
    file_id = src.get("file_id") or src.get("document")
    for ck in ("chunk_order_index", "chunk_id", "chunk_idx"):
        cv = src.get(ck)
        if file_id is not None and cv is not None:
            vals.append(f"{file_id}:{cv}")
    # 若返回命中了 chunk_ids 列表（例如 small2big 合并片段），逐个展开为候选ID
    chunk_ids = src.get("chunk_ids")
    if isinstance(chunk_ids, list):
        for cid in chunk_ids:
            scid = str(cid).strip()
            if not scid:
                continue
            vals.append(scid)
            if file_id is not None:
                vals.append(f"{file_id}:{scid}")
    # 兼容 chunk_uid 为范围形式：file_id:start-end
    # 例如 doc-xxx:18-20，按区间补全 doc-xxx:18/doc-xxx:19/doc-xxx:20
    chunk_uid = str(src.get("chunk_uid") or "").strip()
    m = re.match(r"^(.+):(\d+)-(\d+)$", chunk_uid)
    if m:
        fid, s, e = m.group(1), int(m.group(2)), int(m.group(3))
        if s > e:
            s, e = e, s
        # 保护上限，避免异常大范围导致开销过大
        if e - s <= 512:
            for i in range(s, e + 1):
                vals.append(f"{fid}:{i}")
    return vals


def strict_hit_chunk_or_qa(gold_ids: List[str], hits: List[dict]) -> Tuple[bool, str, Optional[int]]:
    gold = {str(x).strip() for x in gold_ids if str(x).strip()}
    if not gold:
        return False, "gold_ids为空", None
    found = []
    for i, h in enumerate(hits):
        cands = set(extract_chunk_ids_from_hit(h))
        inter = sorted(gold & cands)
        if inter:
            found.append((i + 1, inter))
    if found:
        return True, f"命中位置: {found[:3]}", found[0][0]
    return False, "topK无ID命中", None


def compute_topk_metrics(hit: bool, top_k: int, first_hit_rank: Optional[int]) -> Tuple[float, float, float, float]:
    """
    基于当前 top-k 命中口径转换评测指标：
    - recall: 命中即 1，否则 0
    - precise: 命中时按 1/k 估算，否则 0
    - f1: recall 与 precise 的调和平均
    - mrr: 1/rank；若 rank 不可观测但命中（如 reranker 辅助），使用 1 保留语义一致性
    """
    k = max(1, int(top_k))
    recall = 1.0 if hit else 0.0
    precise = (1.0 / k) if hit else 0.0
    f1 = (2 * precise * recall / (precise + recall)) if (precise > 0 and recall > 0) else 0.0
    if not hit:
        mrr = 0.0
    elif first_hit_rank and first_hit_rank > 0:
        mrr = 1.0 / first_hit_rank
    else:
        mrr = 0.0
    return round(recall, 4), round(precise, 4), round(f1, 4), round(mrr, 4)


def _extract_evidence_anchor(gold_evidence: str, skip_names: List[str], min_len: int = 8) -> str:
    """从 gold_evidence 描述部分提取一段锚点文本，用于辅助验证。"""
    lines = gold_evidence.strip().split("\n")
    desc_parts = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        is_name_line = any(n and n in line and len(line) < len(n) + 15 for n in skip_names if n)
        if is_name_line:
            continue
        cleaned = re.sub(r"[,，、\t\s]+", "", line)
        if len(cleaned) >= min_len:
            desc_parts.append(line.strip())
    if not desc_parts:
        return ""
    best = max(desc_parts, key=len)
    if len(best) > 40:
        best = best[:40]
    return best


def strict_hit_entity_relation(
    metadata: dict, context_text: str, source_type: str, gold_evidence: str = ""
) -> Tuple[bool, str]:
    txt = str(context_text or "")
    SHORT_THRESHOLD = 3

    if source_type == "entity":
        name = str(metadata.get("entity_name", "")).strip()
        if not name or name not in txt:
            return False, "实体锚点未命中"
        if len(name) <= SHORT_THRESHOLD:
            anchor = _extract_evidence_anchor(gold_evidence, [name])
            if anchor and anchor not in txt:
                return False, f"实体名'{name}'出现但描述锚点未命中(短名称防误判)"
        return True, f"命中实体名: {name}"

    src = str(metadata.get("src_id", "")).strip()
    tgt = str(metadata.get("tgt_id", "")).strip()
    if not (src and tgt and src in txt and tgt in txt):
        return False, f"关系锚点 src={src} tgt={tgt} 未命中"
    if min(len(src), len(tgt)) <= SHORT_THRESHOLD:
        anchor = _extract_evidence_anchor(gold_evidence, [src, tgt])
        if anchor and anchor not in txt:
            return False, f"关系端点出现但描述锚点未命中(短名称防误判) src={src} tgt={tgt}"
    return True, f"关系锚点 src={src} tgt={tgt} 命中"


def build_reranker_from_yaml(yaml_cfg: dict):
    mod = yaml_cfg.get("modular_naive") or {}
    rerank = (mod.get("reranker") or {}).copy()
    if not rerank.get("enabled", False):
        return None
    try:
        sys.path.insert(0, str(Path("/home/beau/lightrag/math_rag/modular_rag")))
        from modular_rag.models import RerankerService  # type: ignore
    except Exception:
        return None
    return RerankerService(rerank)


def reranker_assist_hit(
    reranker,
    gold_evidence: str,
    candidates: List[str],
    threshold: float,
    max_length: int,
) -> Tuple[bool, float]:
    if reranker is None or not candidates:
        return False, -1.0
    docs = [c for c in candidates if c and c.strip()]
    if not docs:
        return False, -1.0
    try:
        # 用 gold_evidence 作为 query，判断候选是否“语义接近黄金证据”
        scores = reranker.predict(gold_evidence[:1200], [d[:1200] for d in docs], max_length=max_length)
        best = max(float(x.get("relevance_score", 0.0)) for x in scores) if scores else 0.0
        return best >= threshold, round(best, 4)
    except Exception:
        return False, -1.0


async def init_stage_clients(stage_cn: str, templates: Dict[str, str], args: argparse.Namespace):
    set_stage_env(stage_cn, templates, args)
    root = "/home/beau/lightrag/math_rag"
    if root not in sys.path:
        sys.path.insert(0, root)

    run_mod = importlib.import_module("run_math_lightrag")
    query_mod = importlib.import_module("query_math_lightrag")
    run_mod = importlib.reload(run_mod)
    query_mod = importlib.reload(query_mod)

    initialize_rag = getattr(query_mod, "initialize_rag")
    initialize_modular_naive = getattr(query_mod, "initialize_modular_naive")
    run_query = getattr(query_mod, "run_query")
    runtime_rewrite_func = getattr(run_mod, "modular_naive_query_rewrite", None)
    runtime_rewrite_enabled = bool(
        getattr(run_mod, "MODULAR_QUERY_REWRITE_ENABLED", False)
    )

    rag = await initialize_rag()
    modular = await initialize_modular_naive(rag)
    return rag, modular, run_query, runtime_rewrite_func, runtime_rewrite_enabled


async def finalize_stage_clients(rag, modular):
    try:
        if modular is not None:
            modular.os_service.client.close()
    except Exception:
        pass
    try:
        if rag is not None:
            await rag.finalize_storages()
    except Exception:
        pass


async def eval_one(
    row: dict,
    query_variant: str,
    query_text: str,
    rag,
    modular,
    run_query_fn,
    runtime_rewrite_func,
    runtime_rewrite_enabled: bool,
    reranker,
    args: argparse.Namespace,
) -> List[EvalRecord]:
    qid = str(row.get("qid", ""))
    stage = str(row.get("stage", ""))
    source_type = str(row.get("source_type", ""))
    gold_ids = [str(x) for x in (row.get("gold_ids") or []) if str(x).strip()]
    gold_evidence = str(row.get("gold_evidence", ""))
    metadata = row.get("metadata") or {}

    t0 = time.time()
    max_k = max(args.k_values)
    err = ""
    records: List[EvalRecord] = []

    async def _maybe_runtime_rewrite(q: str) -> str:
        if not args.runtime_query_rewrite:
            return q
        if not runtime_rewrite_enabled:
            return q
        if not callable(runtime_rewrite_func):
            return q
        try:
            maybe = runtime_rewrite_func(
                query=q,
                query_param=None,
                global_config=getattr(rag, "global_config", None),
            )
            if asyncio.iscoroutine(maybe):
                maybe = await maybe
            rewritten = str(maybe or "").strip()
            return rewritten or q
        except Exception:
            return q

    try:
        if source_type == "chunk":
            retrieval_query = await _maybe_runtime_rewrite(query_text)
            hits = await modular.retrieve(retrieval_query, top_n=max_k)
            for k in args.k_values:
                hits_k = hits[:k]
                strict, strict_details, strict_rank = strict_hit_chunk_or_qa(gold_ids, hits_k)
                rerank_hit = False
                rerank_score = -1.0
                if (not strict) and args.enable_reranker_assist:
                    docs = [str((h.get("_source") or {}).get("knowledge_content", "")) for h in hits_k]
                    rerank_hit, rerank_score = reranker_assist_hit(
                        reranker, gold_evidence, docs, args.reranker_threshold, args.reranker_max_length
                    )
                final_hit = bool(strict or rerank_hit)
                # reranker 辅助命中时 rank 不可观测，使用 k 做保守近似
                final_rank = strict_rank if strict else (k if rerank_hit else None)
                recall, precise, f1, mrr = compute_topk_metrics(final_hit, k, final_rank)
                records.append(EvalRecord(
                    qid=qid,
                    stage=stage,
                    source_type=source_type,
                    query_variant=query_variant,
                    top_k=k,
                    query=query_text,
                    strict_hit=strict,
                    reranker_assist_hit=rerank_hit,
                    final_hit=final_hit,
                    strict_details=strict_details,
                    reranker_score=rerank_score,
                    recall=recall,
                    precise=precise,
                    f1=f1,
                    mrr=mrr,
                    latency_sec=0.0,
                    error="",
                ))

        elif source_type == "qa":
            retrieval_query = await _maybe_runtime_rewrite(query_text)
            hits = await modular.retrieve_qa(retrieval_query, top_n=max_k)
            for k in args.k_values:
                hits_k = hits[:k]
                strict, strict_details, strict_rank = strict_hit_chunk_or_qa(gold_ids, hits_k)
                rerank_hit = False
                rerank_score = -1.0
                if (not strict) and args.enable_reranker_assist:
                    docs = [str((h.get("_source") or {}).get("answer", "")) for h in hits_k]
                    rerank_hit, rerank_score = reranker_assist_hit(
                        reranker, gold_evidence, docs, args.reranker_threshold, args.reranker_max_length
                    )
                final_hit = bool(strict or rerank_hit)
                final_rank = strict_rank if strict else (k if rerank_hit else None)
                recall, precise, f1, mrr = compute_topk_metrics(final_hit, k, final_rank)
                records.append(EvalRecord(
                    qid=qid,
                    stage=stage,
                    source_type=source_type,
                    query_variant=query_variant,
                    top_k=k,
                    query=query_text,
                    strict_hit=strict,
                    reranker_assist_hit=rerank_hit,
                    final_hit=final_hit,
                    strict_details=strict_details,
                    reranker_score=rerank_score,
                    recall=recall,
                    precise=precise,
                    f1=f1,
                    mrr=mrr,
                    latency_sec=0.0,
                    error="",
                ))

        elif source_type in {"entity", "relation"}:
            async def _kg_query_strict(k: int) -> Tuple[bool, str, str]:
                context, _elapsed, _intent = await run_query_fn(
                    rag=rag,
                    query=query_text,
                    mode=args.kg_mode,
                    only_need_context=True,
                    top_k=k,
                    chunk_top_k=k,
                    trace=False,
                    modular_naive=modular,
                    enable_intent_routing=False,
                    rag_eval=False,
                )
                context_text = str(context or "")
                strict, strict_details = strict_hit_entity_relation(metadata, context_text, source_type, gold_evidence)
                return strict, strict_details, context_text

            if args.enable_reranker_assist or (not args.kg_topk_reuse):
                ks = sorted(args.k_values)
                max_k_val = ks[-1]
                strict_max, strict_max_details, context_max = await _kg_query_strict(max_k_val)
                rerank_max_hit = False
                rerank_max_score = -1.0
                if (not strict_max) and args.enable_reranker_assist:
                    rerank_max_hit, rerank_max_score = reranker_assist_hit(
                        reranker, gold_evidence, [context_max],
                        args.reranker_threshold_kg, args.reranker_max_length,
                    )
                max_k_any_hit = strict_max or rerank_max_hit

                if not max_k_any_hit:
                    for k in ks:
                        detail = strict_max_details if k == max_k_val else f"top{max_k_val}全未命中，跳过top{k}"
                        recall, precise, f1, mrr = compute_topk_metrics(False, k, None)
                        records.append(EvalRecord(
                            qid=qid, stage=stage, source_type=source_type,
                            query_variant=query_variant, top_k=k, query=query_text,
                            strict_hit=False, reranker_assist_hit=False, final_hit=False,
                            strict_details=detail, reranker_score=rerank_max_score,
                            recall=recall, precise=precise, f1=f1, mrr=mrr,
                            latency_sec=0.0, error="",
                        ))
                else:
                    for k in ks:
                        if k == max_k_val:
                            strict, strict_details, context_text = strict_max, strict_max_details, context_max
                            rerank_hit, rerank_score = rerank_max_hit, rerank_max_score
                        else:
                            strict, strict_details, context_text = await _kg_query_strict(k)
                            rerank_hit = False
                            rerank_score = -1.0
                            if (not strict) and args.enable_reranker_assist:
                                rerank_hit, rerank_score = reranker_assist_hit(
                                    reranker, gold_evidence, [context_text],
                                    args.reranker_threshold_kg, args.reranker_max_length,
                                )
                        final_hit = bool(strict or rerank_hit)
                        final_rank = k if final_hit else None
                        recall, precise, f1, mrr = compute_topk_metrics(final_hit, k, final_rank)
                        records.append(EvalRecord(
                            qid=qid, stage=stage, source_type=source_type,
                            query_variant=query_variant, top_k=k, query=query_text,
                            strict_hit=strict, reranker_assist_hit=rerank_hit,
                            final_hit=final_hit, strict_details=strict_details,
                            reranker_score=rerank_score,
                            recall=recall, precise=precise, f1=f1, mrr=mrr,
                            latency_sec=0.0, error="",
                        ))
            else:
                ks = sorted(args.k_values)
                max_k_val = ks[-1]
                strict_max, strict_max_details, _ = await _kg_query_strict(max_k_val)

                if not strict_max:
                    for k in ks:
                        detail = (
                            strict_max_details if k == max_k_val
                            else f"top{max_k_val}未命中，跳过top{k}"
                        )
                        recall, precise, f1, mrr = compute_topk_metrics(False, k, None)
                        records.append(EvalRecord(
                            qid=qid, stage=stage, source_type=source_type,
                            query_variant=query_variant, top_k=k, query=query_text,
                            strict_hit=False, reranker_assist_hit=False, final_hit=False,
                            strict_details=detail, reranker_score=-1.0,
                            recall=recall, precise=precise, f1=f1, mrr=mrr,
                            latency_sec=0.0, error="",
                        ))
                else:
                    for k in ks:
                        if k == max_k_val:
                            strict, strict_details = strict_max, strict_max_details
                        else:
                            strict, strict_details, _ = await _kg_query_strict(k)
                        final_hit = strict
                        final_rank = k if final_hit else None
                        recall, precise, f1, mrr = compute_topk_metrics(final_hit, k, final_rank)
                        records.append(EvalRecord(
                            qid=qid, stage=stage, source_type=source_type,
                            query_variant=query_variant, top_k=k, query=query_text,
                            strict_hit=strict, reranker_assist_hit=False,
                            final_hit=final_hit, strict_details=strict_details,
                            reranker_score=-1.0,
                            recall=recall, precise=precise, f1=f1, mrr=mrr,
                            latency_sec=0.0, error="",
                        ))
        else:
            err = f"未知 source_type: {source_type}"

    except Exception as e:
        err = str(e)
    total_latency = round(time.time() - t0, 4)
    if err:
        # 每个 k 记录一条错误，保证分 K 汇总完整
        return [
            EvalRecord(
                qid=qid,
                stage=stage,
                source_type=source_type,
                query_variant=query_variant,
                top_k=k,
                query=query_text,
                strict_hit=False,
                reranker_assist_hit=False,
                final_hit=False,
                strict_details="",
                reranker_score=-1.0,
                recall=0.0,
                precise=0.0,
                f1=0.0,
                mrr=0.0,
                latency_sec=total_latency / max(1, len(args.k_values)),
                error=err,
            )
            for k in args.k_values
        ]

    # 平摊延迟到每个 k 记录
    per_k_latency = total_latency / max(1, len(records))
    for r in records:
        r.latency_sec = round(per_k_latency, 4)
    return records


def summarize(records: List[EvalRecord]) -> dict:
    def _rate(xs: List[bool]) -> float:
        return round(sum(1 for x in xs if x) / len(xs), 4) if xs else 0.0

    def _bucket(rs: List[EvalRecord]) -> dict:
        return {
            "count": len(rs),
            "strict_hit_rate": _rate([x.strict_hit for x in rs]),
            "reranker_assist_rate": _rate([x.reranker_assist_hit for x in rs]),
            "final_hit_rate": _rate([x.final_hit for x in rs]),
            "recall": round(sum(x.recall for x in rs) / len(rs), 4) if rs else 0.0,
            "precise": round(sum(x.precise for x in rs) / len(rs), 4) if rs else 0.0,
            "f1": round(sum(x.f1 for x in rs) / len(rs), 4) if rs else 0.0,
            "mrr": round(sum(x.mrr for x in rs) / len(rs), 4) if rs else 0.0,
            "avg_latency_sec": round(sum(x.latency_sec for x in rs) / len(rs), 4) if rs else 0.0,
            "error_count": sum(1 for x in rs if x.error),
        }

    by_stage = defaultdict(list)
    by_source = defaultdict(list)
    by_variant = defaultdict(list)
    by_top_k = defaultdict(list)
    for r in records:
        by_stage[r.stage].append(r)
        by_source[r.source_type].append(r)
        by_variant[r.query_variant].append(r)
        by_top_k[r.top_k].append(r)

    return {
        "overall": _bucket(records),
        "by_stage": {k: _bucket(v) for k, v in sorted(by_stage.items())},
        "by_source_type": {k: _bucket(v) for k, v in sorted(by_source.items())},
        "by_query_variant": {k: _bucket(v) for k, v in sorted(by_variant.items())},
        "by_top_k": {str(k): _bucket(v) for k, v in sorted(by_top_k.items())},
    }


def write_outputs(out_dir: Path, records: List[EvalRecord], summary: dict, args: argparse.Namespace):
    out_dir.mkdir(parents=True, exist_ok=True)

    detail_file = out_dir / "recall_eval_details.jsonl"
    with open(detail_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    report_json = out_dir / "recall_eval_report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "summary": summary,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    report_md = out_dir / "recall_eval_report.md"
    o = summary["overall"]
    lines = [
        "# 数学 RAG 召回评测报告（同源同库）",
        "",
        f"- 数据集：`{args.dataset}`",
        f"- KG 检索模式：`{args.kg_mode}`",
        f"- chunk 检索模式：`{args.chunk_retrieval_mode}`",
        f"- qa 检索模式：`{args.qa_retrieval_mode}`",
        f"- K 列表：`{args.k_values}`",
        f"- 使用改写查询：`{args.use_rewritten}`",
        f"- 启用 reranker 辅助：`{args.enable_reranker_assist}`",
        "",
        "## 总体",
        "",
        f"- 样本条目（query展开后）：{o['count']}",
        f"- Strict Hit Rate：{o['strict_hit_rate']:.2%}",
        f"- Reranker Assist Rate：{o['reranker_assist_rate']:.2%}",
        f"- Final Hit Rate：{o['final_hit_rate']:.2%}",
        f"- Recall：{o['recall']:.2%}",
        f"- Precise：{o['precise']:.2%}",
        f"- F1：{o['f1']:.2%}",
        f"- MRR：{o['mrr']:.4f}",
        f"- 平均延迟：{o['avg_latency_sec']:.3f}s",
        f"- 错误数：{o['error_count']}",
        "",
        "## 按 TopK",
        "",
        "| top_k | count | strict_hit | rerank_assist | final_hit | recall | precise | f1 | mrr | avg_latency |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in summary["by_top_k"].items():
        lines.append(
            f"| {k} | {v['count']} | {v['strict_hit_rate']:.2%} | {v['reranker_assist_rate']:.2%} | {v['final_hit_rate']:.2%} | {v['recall']:.2%} | {v['precise']:.2%} | {v['f1']:.2%} | {v['mrr']:.4f} | {v['avg_latency_sec']:.3f}s |"
        )

    lines += [
        "",
        "## 按来源类型",
        "",
        "| source_type | count | strict_hit | rerank_assist | final_hit | recall | precise | f1 | mrr | avg_latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in summary["by_source_type"].items():
        lines.append(
            f"| {k} | {v['count']} | {v['strict_hit_rate']:.2%} | {v['reranker_assist_rate']:.2%} | {v['final_hit_rate']:.2%} | {v['recall']:.2%} | {v['precise']:.2%} | {v['f1']:.2%} | {v['mrr']:.4f} | {v['avg_latency_sec']:.3f}s |"
        )
    lines += [
        "",
        "## 按查询变体",
        "",
        "| variant | count | strict_hit | rerank_assist | final_hit | recall | precise | f1 | mrr | avg_latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in summary["by_query_variant"].items():
        lines.append(
            f"| {k} | {v['count']} | {v['strict_hit_rate']:.2%} | {v['reranker_assist_rate']:.2%} | {v['final_hit_rate']:.2%} | {v['recall']:.2%} | {v['precise']:.2%} | {v['f1']:.2%} | {v['mrr']:.4f} | {v['avg_latency_sec']:.3f}s |"
        )
    with open(report_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


async def run(args: argparse.Namespace):
    dataset = load_dataset(Path(args.dataset))
    total_rows = len(dataset)
    sample_offset = max(0, int(args.sample_offset))
    max_samples = int(args.max_samples)
    if max_samples > 0:
        dataset = dataset[sample_offset : sample_offset + max_samples]
    else:
        dataset = dataset[sample_offset:]
    if not dataset:
        raise ValueError(
            f"采样后数据为空（原始总数={total_rows}, sample_offset={sample_offset}, max_samples={max_samples}）"
        )
    print(
        f"[dataset] 原始={total_rows}, offset={sample_offset}, "
        f"max_samples={max_samples if max_samples > 0 else 'ALL'}, 实际评测={len(dataset)}"
    )
    by_stage = defaultdict(list)
    for row in dataset:
        stage = str(row.get("stage", "")).strip()
        if stage:
            by_stage[stage].append(row)

    templates = load_stage_templates(Path(args.config_yaml))
    yaml_cfg = _load_yaml(Path(args.config_yaml))
    reranker = build_reranker_from_yaml(yaml_cfg) if args.enable_reranker_assist else None

    all_records: List[EvalRecord] = []

    for stage_cn, rows in by_stage.items():
        token = _resolve_stage_token(stage_cn)
        if not token:
            print(f"⚠ 跳过未知学段: {stage_cn}")
            continue
        print(f"\n=== {stage_cn} | 样本 {len(rows)} ===")
        rag, modular, run_query_fn, runtime_rewrite_func, runtime_rewrite_enabled = await init_stage_clients(stage_cn, templates, args)
        print(
            "[runtime rewrite] "
            f"{'ON' if args.runtime_query_rewrite and runtime_rewrite_enabled else 'OFF'} "
            f"(config_enabled={runtime_rewrite_enabled})"
        )
        try:
            total_queries = sum(len(choose_query_variants(r, args.use_rewritten)) for r in rows)
            pbar = tqdm(total=total_queries, desc=f"{stage_cn} 评测")
            for row in rows:
                for variant, q in choose_query_variants(row, args.use_rewritten):
                    recs = await eval_one(
                        row=row,
                        query_variant=variant,
                        query_text=q,
                        rag=rag,
                        modular=modular,
                        run_query_fn=run_query_fn,
                        runtime_rewrite_func=runtime_rewrite_func,
                        runtime_rewrite_enabled=runtime_rewrite_enabled,
                        reranker=reranker,
                        args=args,
                    )
                    all_records.extend(recs)
                    pbar.update(1)
            pbar.close()
        finally:
            await finalize_stage_clients(rag, modular)

    summary = summarize(all_records)
    write_outputs(Path(args.output_dir), all_records, summary, args)
    print("\n✅ 评测完成")
    print(f"- 输出目录: {args.output_dir}")
    print(f"- Final Hit Rate: {summary['overall']['final_hit_rate']:.2%}")
    print(f"- Recall: {summary['overall']['recall']:.2%}")
    print(f"- Precise: {summary['overall']['precise']:.2%}")
    print(f"- F1: {summary['overall']['f1']:.2%}")
    print(f"- MRR: {summary['overall']['mrr']:.4f}")


def parse_args() -> argparse.Namespace:
    def _parse_k_values(text: str) -> List[int]:
        parts = [x.strip() for x in str(text).split(",") if x.strip()]
        ks: List[int] = []
        for p in parts:
            v = int(p)
            if v <= 0:
                continue
            ks.append(v)
        # 去重并升序
        return sorted(set(ks)) or [1, 3, 5, 10]

    p = argparse.ArgumentParser(description="数学 RAG 召回评测（同源同库）")
    p.add_argument("--dataset", required=True, help="测试集 jsonl 路径")
    p.add_argument("--output-dir", default="outputs_eval", help="评测输出目录")
    p.add_argument("--config-yaml", default=DEFAULT_YAML, help="math_rag.yaml 路径")
    p.add_argument("--sample-offset", type=int, default=0, help="从第几条样本开始评测（0基）")
    p.add_argument("--max-samples", type=int, default=0, help="最多评测多少条样本；<=0表示全量")
    p.add_argument("--use-rewritten", action="store_true", help="同时评测 rewritten_query")
    p.add_argument(
        "--runtime-query-rewrite",
        action="store_true",
        default=True,
        help="chunk/qa 检索前执行 run_math_lightrag 运行时 query rewrite（默认开启）",
    )
    p.add_argument(
        "--no-runtime-query-rewrite",
        action="store_false",
        dest="runtime_query_rewrite",
        help="关闭 chunk/qa 运行时 query rewrite",
    )

    # 检索模式
    p.add_argument("--kg-mode", default="hybrid", choices=["local", "global", "hybrid"], help="KG评测模式")
    p.add_argument(
        "--chunk-retrieval-mode",
        default="hybrid",
        choices=["hybrid", "embedding_only", "fulltext_only"],
        help="chunk库检索模式",
    )
    p.add_argument(
        "--qa-retrieval-mode",
        default="hybrid",
        choices=["hybrid", "embedding_only", "fulltext_only"],
        help="qa库检索模式",
    )

    # topK
    p.add_argument(
        "--k-values",
        type=_parse_k_values,
        default=_parse_k_values("1,3,5,10"),
        help="一次评测输出的K列表，逗号分隔，如 1,3,5,10",
    )
    p.add_argument(
        "--kg-topk-reuse",
        action="store_true",
        default=True,
        help="KG场景复用TopK（先测max_k并二分定位首次命中，减少重复检索）",
    )
    p.add_argument(
        "--no-kg-topk-reuse",
        action="store_false",
        dest="kg_topk_reuse",
        help="关闭KG TopK复用，按每个k独立检索",
    )

    # reranker 辅助
    p.add_argument("--enable-reranker-assist", action="store_true", help="启用 reranker 辅助命中")
    p.add_argument("--reranker-threshold", type=float, default=0.65, help="chunk/qa reranker 阈值")
    p.add_argument("--reranker-threshold-kg", type=float, default=0.60, help="KG reranker 阈值")
    p.add_argument("--reranker-max-length", type=int, default=1024, help="reranker max_length")
    return p.parse_args()


def main():
    args = parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
