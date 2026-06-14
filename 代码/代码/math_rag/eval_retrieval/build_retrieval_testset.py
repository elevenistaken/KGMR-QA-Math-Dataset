#!/usr/bin/env python3
"""
数学 RAG 召回评测测试集构建脚本（双查询版本）

从三类知识源（chunks 知识库、QA 知识库、知识图谱实体/关系）中抽样，
先生成 original_query，再可选生成 rewritten_query（temperature=0）。

评测建议：
  1) 用 original_query 做一次检索
  2) 用 rewritten_query 再做一次检索
若两次 topK 都能命中同一 gold_ids，可认为召回稳健。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, *_a, **_kw):
        return iterable

STAGE_MAP = {"primary": "小学", "junior": "初中", "senior": "高中"}
STAGE_TOKENS = list(STAGE_MAP.keys())
STAGE_TO_TOKEN = {
    "小学": "primary",
    "初中": "junior",
    "高中": "senior",
    "primary": "primary",
    "junior": "junior",
    "senior": "senior",
}

DEFAULT_YAML = "/home/beau/lightrag/math_rag/math_rag.yaml"
KG_BASE_TEMPLATE = "/home/beau/lightrag/math_rag_final_entity_merged/{stage}_kg/merged_qwen3_embedding_sft_1024"

OPENSEARCH_CONFIG = {"host": "127.0.0.1", "port": 9200, "user": "admin", "password": "admin"}

SOURCE_RATIO = {"chunk": 0.30, "qa": 0.30, "entity": 0.20, "relation": 0.20}
_REQUESTS_TLS = threading.local()


def _replace_stage_token(base_value: str, target_token: str) -> str:
    return re.sub(
        r"(?<![A-Za-z0-9])(primary|junior|senior)(?![A-Za-z0-9])",
        target_token,
        str(base_value or ""),
    )


def _resolve_stage_token(stage_value: str) -> str:
    token = STAGE_TO_TOKEN.get(str(stage_value or "").strip().lower())
    if not token:
        raise ValueError(f"未知学段: {stage_value}")
    return token


def _cfg(section: dict | None, key: str, default):
    if section is None:
        return default
    return section.get(key, default)


def _env(env_key: str, yaml_val, *, cast=str):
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


def _normalize_storage_name(raw: str, *, max_len: int = 48) -> str:
    text = str(raw or "").strip().lower()
    if not text:
        return "unknown"
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        return "unknown"
    return text[:max_len]


def _ensure_suffix(base_name: str, suffix: str) -> str:
    normalized_base = str(base_name or "").strip()
    normalized_suffix = str(suffix or "").strip()
    if not normalized_base:
        return normalized_suffix
    if not normalized_suffix:
        return normalized_base
    end_tag = f"__{normalized_suffix}"
    if normalized_base.endswith(end_tag):
        return normalized_base
    base_part, sep, old_suffix = normalized_base.rpartition("__")
    if sep and base_part and re.fullmatch(r"[a-z0-9_]+", old_suffix):
        normalized_base = base_part
    return f"{normalized_base}{end_tag}"


def _load_yaml(path: Path) -> dict:
    try:
        import yaml  # type: ignore
    except Exception as e:
        raise RuntimeError("请先安装 pyyaml: pip install pyyaml") from e
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_stage_templates(yaml_path: Path) -> Dict[str, str]:
    cfg = _load_yaml(yaml_path)
    emb = cfg.get("embedding") or {}
    mod = cfg.get("modular_naive") or {}
    os_conn = mod.get("opensearch") or {}
    qa_cfg = mod.get("qa") or {}

    embedding_mode = _env("EMBEDDING_MODE", _cfg(emb, "mode", "ollama")).strip()
    ollama_model = _env("OLLAMA_EMBEDDING_MODEL", _cfg(emb, "ollama_model", "qwen3-embedding:0.6b")).strip()
    embedding_dim = _env("EMBEDDING_DIM", _cfg(emb, "dim", 1024), cast=int)
    local_embedding_path = str(Path(embedding_mode).expanduser()) if embedding_mode.lower() != "ollama" else ""
    embedding_identity_source = ollama_model if embedding_mode.lower() == "ollama" else Path(local_embedding_path).name
    storage_tag = _normalize_storage_name(f"{embedding_identity_source}_{embedding_dim}")

    doc_base = _env("OPENSEARCH_INDEX_NAME", _cfg(os_conn, "index_name", "math_junior_rag_chunks"))
    qa_base = _env("OPENSEARCH_QA_INDEX_NAME", _cfg(qa_cfg, "index_name", "math_junior_rag_qa"))
    doc = _ensure_suffix(str(doc_base), storage_tag)
    qa = _ensure_suffix(str(qa_base), storage_tag)
    return {"doc_index": doc, "qa_index": qa, "storage_tag": storage_tag}


@dataclass
class TestSample:
    qid: str
    stage: str
    source_type: str
    query: str = ""  # 兼容旧字段，等于 original_query
    original_query: str = ""
    rewritten_query: str = ""
    gold_evidence: str = ""
    gold_ids: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    generation_ok: bool = True
    error: str = ""


def _get_os_client():
    try:
        from opensearchpy import OpenSearch
    except ImportError:
        print("请先安装 opensearch-py: pip install opensearch-py")
        sys.exit(1)
    return OpenSearch(
        hosts=[{"host": OPENSEARCH_CONFIG["host"], "port": OPENSEARCH_CONFIG["port"]}],
        http_auth=(OPENSEARCH_CONFIG["user"], OPENSEARCH_CONFIG["password"]),
        use_ssl=False,
        verify_certs=False,
    )


def sample_from_opensearch(index: str, n: int, seed: int = 42) -> List[dict]:
    client = _get_os_client()
    total = client.count(index=index)["count"]
    actual_n = min(n, total)
    body = {
        "size": actual_n,
        "query": {
            "function_score": {
                "query": {"match_all": {}},
                "random_score": {"seed": seed, "field": "_seq_no"},
            }
        },
        "_source": {"excludes": ["*vec*", "*embedding*"]},
    }
    resp = client.search(index=index, body=body)
    return [h["_source"] | {"_id": h["_id"]} for h in resp["hits"]["hits"]]


def load_kg_entities(stage: str) -> List[dict]:
    path = Path(KG_BASE_TEMPLATE.format(stage=stage)) / "vdb_entities.json"
    with open(path, encoding="utf-8") as f:
        items = json.load(f).get("data", [])
    rows = []
    for it in items:
        if isinstance(it, dict) and it.get("content"):
            rows.append({
                "entity_id": it.get("__id__", ""),
                "entity_name": it.get("entity_name", ""),
                "content": it["content"],
                "source_id": it.get("source_id", ""),
                "file_path": it.get("file_path", ""),
            })
    return rows


def load_kg_relations(stage: str, max_load: int = 50000) -> List[dict]:
    path = Path(KG_BASE_TEMPLATE.format(stage=stage)) / "vdb_relationships.json"
    with open(path, encoding="utf-8") as f:
        items = json.load(f).get("data", [])
    rows = []
    for it in items[:max_load]:
        if isinstance(it, dict) and it.get("content"):
            rows.append({
                "relation_id": it.get("__id__", ""),
                "src_id": it.get("src_id", ""),
                "tgt_id": it.get("tgt_id", ""),
                "content": it["content"],
                "source_id": it.get("source_id", ""),
            })
    return rows


def _extract_first_sentence(text: str, max_len: int = 80) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    for sep in ["。", ".", "；", "？", "！", "\n"]:
        idx = text.find(sep)
        if 5 < idx < max_len:
            return text[:idx].strip()
    return text[:max_len].strip() if len(text) > max_len else text.strip()


def _extract_heading(text: str) -> str:
    for line in text.split("\n"):
        line = line.strip()
        if line.startswith("#"):
            h = re.sub(r"^#+\s*", "", line).strip()
            if len(h) >= 2:
                return h
    return ""


def _extract_relation_entities(content: str) -> Tuple[str, str]:
    lines = content.strip().split("\n")
    if len(lines) >= 2:
        parts = lines[0].split("\t")
        if len(parts) >= 2:
            return parts[-1].strip(), lines[1].strip()
        return lines[0].strip(), lines[1].strip()
    return "", ""


def generate_original_query(sample: TestSample) -> str:
    if sample.source_type == "qa":
        q = sample.metadata.get("original_question", "")
        return q.strip() if q else _extract_first_sentence(sample.gold_evidence, max_len=120)

    if sample.source_type == "entity":
        name = sample.metadata.get("entity_name", "")
        if not name:
            return _extract_first_sentence(sample.gold_evidence)
        return f"什么是{name}？它的定义和基本性质是什么？"

    if sample.source_type == "relation":
        src = sample.metadata.get("src_id", "")
        tgt = sample.metadata.get("tgt_id", "")
        if src and tgt:
            return f"{src}和{tgt}之间有什么关系？"
        a, b = _extract_relation_entities(sample.gold_evidence)
        if a and b:
            return f"{a}和{b}之间有什么关系？"
        return _extract_first_sentence(sample.gold_evidence)

    heading = _extract_heading(sample.gold_evidence)
    if heading:
        return f"关于{heading}的知识点有哪些？"
    return _extract_first_sentence(sample.gold_evidence, max_len=100)


def _get_session():
    import requests
    if not hasattr(_REQUESTS_TLS, "session"):
        _REQUESTS_TLS.session = requests.Session()
    return _REQUESTS_TLS.session


def call_llm(
    api_base: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 256,
    timeout: int = 120,
) -> str:
    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "enable_thinking": False,
    }
    resp = _get_session().post(url, json=body, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _clean_query(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"^[\d]+[.、）)]\s*", "", text.strip())
    text = text.strip('"""\'\'「」【】')
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    return lines[0] if lines else text


REWRITE_SYSTEM = (
    "你是数学检索查询改写器。"
    "请把输入问题改写成语义等价但表述不同的自然问题。"
    "仅输出一个问题。"
)


def _rewrite_user_prompt(sample: TestSample) -> str:
    base = (
        f"【source_type】{sample.source_type}\n"
        f"【original_query】{sample.original_query}\n"
        f"【evidence】{sample.gold_evidence[:900]}\n"
    )
    if sample.source_type in {"entity", "relation"}:
        names = [
            sample.metadata.get("entity_name", ""),
            sample.metadata.get("src_id", ""),
            sample.metadata.get("tgt_id", ""),
        ]
        ban = "、".join([n for n in names if n]) or "（无）"
        return (
            base
            + f"【禁止直接出现词】{ban}\n"
              "要求：\n"
              "1) 不出现禁止词；\n"
              "2) 语义仍指向同一知识点；\n"
              "3) 输出 15-80 字。"
        )
    return base + "要求：语义等价改写，输出 15-80 字。"


def _char_overlap_ok(original: str, rewritten: str, min_overlap: float = 0.15) -> bool:
    """字符级重叠度检查，作为 reranker 不可用时的降级方案。"""
    def _chars(t: str) -> set:
        return {c for c in re.sub(r"[\s\d$\\{}()\[\],.，。、；：？！]", "", t) if c}
    orig_chars = _chars(original)
    rew_chars = _chars(rewritten)
    if not orig_chars or not rew_chars:
        return False
    overlap = len(orig_chars & rew_chars) / min(len(orig_chars), len(rew_chars))
    return overlap >= min_overlap


def _build_rewrite_reranker(
    model_name: str,
    api_url: str,
    api_key: str,
    backend: str = "legacy_http",
):
    """根据命令行参数构建 reranker（用于改写质量校验）。"""
    if not (str(model_name).strip() and str(api_url).strip()):
        return None
    try:
        backend = str(backend or "legacy_http").strip()
        api_url = str(api_url or "").strip()
        # 自动兜底：vLLM OpenAI 基址常写为 .../v1，legacy_http 会误打到 /v1 导致 404
        if backend == "legacy_http" and api_url.rstrip("/").endswith("/v1"):
            print("⚠ 检测到 reranker URL 为 /v1，自动将 backend 从 legacy_http 切换为 vllm_openai_rerank")
            backend = "vllm_openai_rerank"
        sys.path.insert(0, str(Path("/home/beau/lightrag/math_rag/modular_rag")))
        from modular_rag.models import RerankerService
        rerank_cfg = {
            "enabled": True,
            "backend": backend,
            "url": api_url,
            "api_key": str(api_key or "").strip(),
            "model": str(model_name).strip(),
        }
        return RerankerService(rerank_cfg)
    except Exception:
        return None


def _rewrite_quality_ok(
    original: str, rewritten: str, reranker=None,
    reranker_threshold: float = 0.40, reranker_max_length: int = 512,
) -> Tuple[bool, float]:
    """
    用 reranker 检查改写查询与原始查询的语义一致性。
    reranker 不可用时降级为字符重叠度检查。
    返回 (是否通过, 分数)。
    """
    if reranker is not None:
        try:
            scores = reranker.predict(original[:600], [rewritten[:600]], max_length=reranker_max_length)
            score = float(scores[0].get("relevance_score", 0.0)) if scores else 0.0
            return score >= reranker_threshold, round(score, 4)
        except Exception:
            pass
    ok = _char_overlap_ok(original, rewritten)
    return ok, (1.0 if ok else 0.0)


def rewrite_queries_concurrent(
    samples: List[TestSample], api_base: str, api_key: str, model: str, concurrency: int,
    reranker=None, temperature: float = 0.0,
    reranker_threshold: float = 0.40, reranker_max_length: int = 512,
) -> List[TestSample]:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _one(s: TestSample) -> TestSample:
        if not s.generation_ok or not s.original_query:
            return s
        try:
            raw = call_llm(
                api_base=api_base,
                api_key=api_key,
                model=model,
                system_prompt=REWRITE_SYSTEM,
                user_prompt=_rewrite_user_prompt(s),
                temperature=temperature,
                max_tokens=180,
            )
            q = _clean_query(raw)
            if not q or len(q) < 5:
                s.error = "改写结果过短"
                return s
            ok, score = _rewrite_quality_ok(
                s.original_query,
                q,
                reranker=reranker,
                reranker_threshold=reranker_threshold,
                reranker_max_length=reranker_max_length,
            )
            if not ok:
                s.error = f"改写质量不合格(reranker={score:.3f}): {q[:60]}"
            else:
                s.rewritten_query = q
        except Exception as e:
            s.error = f"改写失败: {e}"
        return s

    out = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = {ex.submit(_one, s): s for s in samples}
        for fu in tqdm(as_completed(futures), total=len(futures), desc="LLM改写"):
            out.append(fu.result())
    return out


def _make_qid(stage: str, source_type: str, idx: int) -> str:
    return f"ret-{stage}-{source_type}-{idx:04d}"


def _build_sample(stage_cn: str, source_type: str, idx: int, evidence: str, gold_ids: list, metadata: dict) -> TestSample:
    s = TestSample(
        qid=_make_qid(stage_cn.lower(), source_type, idx),
        stage=stage_cn,
        source_type=source_type,
        gold_evidence=evidence,
        gold_ids=gold_ids,
        metadata=metadata,
    )
    s.original_query = generate_original_query(s)
    s.query = s.original_query
    s.generation_ok = bool(s.original_query and len(s.original_query) >= 3)
    return s


def _sample_key(sample: TestSample) -> str:
    """用于跨轮补采去重的稳定 key。"""
    gid_list = [str(x).strip() for x in (sample.gold_ids or []) if str(x).strip()]
    gid = gid_list[0] if gid_list else ""
    file_id = str((sample.metadata or {}).get("file_id", "")).strip()
    chunk_id = str((sample.metadata or {}).get("chunk_id", "")).strip()
    # 去重优先依据“同一知识单元主键”，避免已成功回填样本被重复补入
    if gid:
        return "|".join([sample.stage, sample.source_type, gid])
    if file_id and chunk_id:
        return "|".join([sample.stage, sample.source_type, f"{file_id}:{chunk_id}"])
    q = str(sample.original_query or sample.query or "").strip()
    return "|".join([sample.stage, sample.source_type, q[:120]])


def _reindex_stage_qids(samples: List[TestSample], stage_cn: str) -> None:
    """补采后重排 qid，保证单学段内连续唯一。"""
    counters: Dict[str, int] = defaultdict(int)
    for s in samples:
        counters[s.source_type] += 1
        s.qid = _make_qid(stage_cn.lower(), s.source_type, counters[s.source_type])


def _build_chunk_gold_ids(doc: dict) -> list[str]:
    vals: list[str] = []
    file_id = str(doc.get("file_id", "") or "").strip()
    chunk_id = str(doc.get("chunk_id", "") or "").strip()
    chunk_uid = str(doc.get("chunk_uid", "") or "").strip()
    doc_id = str(doc.get("_id", "") or "").strip()
    for v in (chunk_uid, doc_id):
        if v:
            vals.append(v)
    if file_id and chunk_id:
        vals.append(f"{file_id}:{chunk_id}")
    if chunk_id:
        vals.append(chunk_id)
    # 去重并保序
    out: list[str] = []
    seen = set()
    for v in vals:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def sample_stage_data(
    stage: str,
    samples_per_stage: int,
    seed: int = 42,
    chunk_index_template: str = "",
    qa_index_template: str = "",
) -> List[TestSample]:
    rng = random.Random(seed)
    stage_cn = STAGE_MAP[stage]
    token = _resolve_stage_token(stage)
    chunk_index = _replace_stage_token(chunk_index_template, token)
    qa_index = _replace_stage_token(qa_index_template, token)
    n_chunk = int(samples_per_stage * SOURCE_RATIO["chunk"])
    n_qa = int(samples_per_stage * SOURCE_RATIO["qa"])
    n_entity = int(samples_per_stage * SOURCE_RATIO["entity"])
    n_relation = samples_per_stage - n_chunk - n_qa - n_entity
    samples: List[TestSample] = []
    idx = 0

    print(f"  [{stage_cn}] chunks 抽样 {n_chunk} ... (index={chunk_index})")
    try:
        chunk_docs = sample_from_opensearch(chunk_index, n_chunk, seed=seed)
    except Exception as e:
        print(f"    ⚠ chunks 抽样失败: {e}")
        chunk_docs = []
    for d in chunk_docs:
        content = d.get("knowledge_content", "")
        if not content or len(content.strip()) < 20:
            continue
        idx += 1
        samples.append(_build_sample(
            stage_cn=stage_cn,
            source_type="chunk",
            idx=idx,
            evidence=content,
            gold_ids=_build_chunk_gold_ids(d),
            metadata={
                "document": d.get("document", ""),
                "file_id": d.get("file_id", ""),
                "chunk_id": d.get("chunk_id", ""),
                "chunk_uid": d.get("chunk_uid", ""),
                "index_name": chunk_index,
            },
        ))

    print(f"  [{stage_cn}] qa 抽样 {n_qa} ... (index={qa_index})")
    try:
        qa_docs = sample_from_opensearch(qa_index, n_qa, seed=seed + 1)
    except Exception as e:
        print(f"    ⚠ qa 抽样失败: {e}")
        qa_docs = []
    for d in qa_docs:
        q = d.get("knowledge_content", "")
        a = d.get("answer", "")
        if not q or len(q.strip()) < 5:
            continue
        idx += 1
        samples.append(_build_sample(
            stage_cn=stage_cn,
            source_type="qa",
            idx=idx,
            evidence=(f"问题：{q}\n答案：{a}" if a else q),
            gold_ids=[d.get("_id", "")],
            metadata={"original_question": q, "original_answer": a},
        ))

    print(f"  [{stage_cn}] entity 抽样 {n_entity} ...")
    try:
        ents = load_kg_entities(stage)
        ents = [e for e in ents if len(e["content"].strip()) >= 30]
        ents = rng.sample(ents, min(n_entity, len(ents)))
    except Exception as e:
        print(f"    ⚠ entity 抽样失败: {e}")
        ents = []
    for e in ents:
        idx += 1
        src_chunks = [x.strip() for x in e.get("source_id", "").split("<SEP>") if x.strip()]
        samples.append(_build_sample(
            stage_cn=stage_cn,
            source_type="entity",
            idx=idx,
            evidence=e["content"],
            gold_ids=[e["entity_id"]] + src_chunks[:3],
            metadata={"entity_name": e["entity_name"], "file_path": e.get("file_path", "")},
        ))

    print(f"  [{stage_cn}] relation 抽样 {n_relation} ...")
    try:
        rels = load_kg_relations(stage)
        rels = [r for r in rels if len(r["content"].strip()) >= 30]
        rels = rng.sample(rels, min(n_relation, len(rels)))
    except Exception as e:
        print(f"    ⚠ relation 抽样失败: {e}")
        rels = []
    for r in rels:
        idx += 1
        src_chunks = [x.strip() for x in r.get("source_id", "").split("<SEP>") if x.strip()]
        samples.append(_build_sample(
            stage_cn=stage_cn,
            source_type="relation",
            idx=idx,
            evidence=r["content"],
            gold_ids=[r["relation_id"]] + src_chunks[:3],
            metadata={"src_id": r.get("src_id", ""), "tgt_id": r.get("tgt_id", "")},
        ))

    rng.shuffle(samples)
    return samples


def save_testset(samples: List[TestSample], output_path: Path):
    valid = [s for s in samples if s.generation_ok and s.original_query]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for s in valid:
            eval_queries = [{"variant": "original", "query": s.original_query}]
            if s.rewritten_query:
                eval_queries.append({"variant": "rewritten", "query": s.rewritten_query})
            row = {
                "qid": s.qid,
                "stage": s.stage,
                "source_type": s.source_type,
                "query": s.query,
                "original_query": s.original_query,
                "rewritten_query": s.rewritten_query,
                "evaluation_queries": eval_queries,
                "gold_evidence": s.gold_evidence,
                "gold_ids": s.gold_ids,
                "metadata": s.metadata,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  ✓ 已保存 {len(valid)} 条到 {output_path}")


def save_stats(stats: dict, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"  ✓ 统计已保存: {output_path}")


def _backfill_rewrite_for_file(
    jsonl_path: Path,
    api_base: str,
    api_key: str,
    model: str,
    concurrency: int,
    max_retries: int,
    reranker=None,
    temperature: float = 0.0,
    reranker_threshold: float = 0.40,
    reranker_max_length: int = 512,
) -> Dict[str, int]:
    rows: List[dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    need_rewrite: List[Tuple[int, TestSample]] = []
    for idx, row in enumerate(rows):
        rq = row.get("rewritten_query", "")
        if rq and rq.strip():
            continue
        s = TestSample(
            qid=row.get("qid", ""),
            stage=row.get("stage", ""),
            source_type=row.get("source_type", ""),
            query=row.get("query", ""),
            original_query=row.get("original_query", ""),
            rewritten_query="",
            gold_evidence=row.get("gold_evidence", ""),
            gold_ids=row.get("gold_ids", []),
            metadata=row.get("metadata", {}),
            generation_ok=True,
        )
        need_rewrite.append((idx, s))

    if not need_rewrite:
        return {"total": len(rows), "already_ok": len(rows), "filled": 0, "still_missing": 0}

    filled = 0
    remaining = need_rewrite
    for attempt in range(1, max_retries + 1):
        if not remaining:
            break
        print(f"  第 {attempt}/{max_retries} 轮补写，待处理 {len(remaining)} 条 ...")
        samples_only = [s for _, s in remaining]
        rewrite_queries_concurrent(
            samples_only,
            api_base,
            api_key,
            model,
            concurrency,
            reranker=reranker,
            temperature=temperature,
            reranker_threshold=reranker_threshold,
            reranker_max_length=reranker_max_length,
        )

        still_missing = []
        for idx, s in remaining:
            if s.rewritten_query and s.rewritten_query.strip():
                rows[idx]["rewritten_query"] = s.rewritten_query
                eq = [{"variant": "original", "query": rows[idx].get("original_query", "")}]
                eq.append({"variant": "rewritten", "query": s.rewritten_query})
                rows[idx]["evaluation_queries"] = eq
                filled += 1
            else:
                still_missing.append((idx, s))
        remaining = still_missing

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    still = sum(1 for r in rows if not (r.get("rewritten_query") or "").strip())
    return {
        "total": len(rows),
        "already_ok": len(rows) - len(need_rewrite),
        "filled": filled,
        "still_missing": still,
    }


def main():
    parser = argparse.ArgumentParser(description="数学 RAG 召回测试集构建（双查询）")
    parser.add_argument("--samples-per-stage", type=int, default=1000)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stages", nargs="+", default=STAGE_TOKENS, choices=STAGE_TOKENS)
    parser.add_argument("--config-yaml", default=DEFAULT_YAML, help="math_rag.yaml 路径（用于解析 chunk/qa 索引模板）")
    parser.add_argument("--chunk-index-template", default="", help="可选覆盖 chunk 索引模板（如 math_senior_rag_chunks_xxx）")
    parser.add_argument("--qa-index-template", default="", help="可选覆盖 QA 索引模板（如 math_senior_rag_qa_xxx）")

    rewrite = parser.add_argument_group("可选：生成 rewritten_query")
    rewrite.add_argument("--rewrite", action="store_true", help="生成 rewritten_query")
    rewrite.add_argument("--api-base", default="http://localhost:8000/v1")
    rewrite.add_argument("--api-key", default="token-abcd")
    rewrite.add_argument("--model", default="qwen3-4b-instruct")
    rewrite.add_argument("--concurrency", type=int, default=16)
    rewrite.add_argument("--rewrite-temperature", type=float, default=0.0,
                         help="改写 LLM 温度 (0.0=确定性, 0.3-0.7=多样性, 默认 0.0)")
    rewrite.add_argument("--rewrite-reranker-model", default="", help="改写质量校验 reranker 模型名（为空则不启用 reranker）")
    rewrite.add_argument("--rewrite-reranker-url", default="", help="改写质量校验 reranker API URL")
    rewrite.add_argument("--rewrite-reranker-key", default="", help="改写质量校验 reranker API Key")
    rewrite.add_argument(
        "--rewrite-reranker-backend",
        default="legacy_http",
        choices=["legacy_http", "qwen3_vllm_yesno", "vllm_openai_rerank"],
        help="改写质量校验 reranker 后端类型",
    )
    rewrite.add_argument("--rewrite-reranker-threshold", type=float, default=0.40, help="改写质量校验 reranker 阈值")
    rewrite.add_argument("--rewrite-reranker-max-length", type=int, default=512, help="改写质量校验 reranker max_length")
    rewrite.add_argument("--resample-max-rounds", type=int, default=8, help="改写失败后按缺口补采的最大轮次")

    backfill = parser.add_argument_group("增量补写 rewritten_query")
    backfill.add_argument("--backfill", action="store_true",
                          help="仅对已有 JSONL 中 rewritten_query 为空的条目补写，不重新抽样")
    backfill.add_argument("--max-retries", type=int, default=3,
                          help="补写最大重试轮次（每轮只处理仍为空的条目）")

    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    templates = load_stage_templates(Path(args.config_yaml))
    chunk_index_template = str(args.chunk_index_template or templates["doc_index"])
    qa_index_template = str(args.qa_index_template or templates["qa_index"])

    reranker = (
        _build_rewrite_reranker(
            model_name=args.rewrite_reranker_model,
            api_url=args.rewrite_reranker_url,
            api_key=args.rewrite_reranker_key,
            backend=args.rewrite_reranker_backend,
        )
        if (args.rewrite or args.backfill)
        else None
    )
    if reranker:
        print("✓ Reranker 已加载，将用于改写质量校验")
    elif args.rewrite or args.backfill:
        print("⚠ 未提供可用 reranker 参数，降级为字符重叠度校验")

    if args.backfill:
        print("=" * 60)
        print("增量补写 rewritten_query")
        print("=" * 60)
        all_stats = {}
        for stage in args.stages:
            jsonl_path = out_dir / f"retrieval_testset_{stage}.jsonl"
            if not jsonl_path.exists():
                print(f"  ⚠ 跳过 {jsonl_path}（文件不存在）")
                continue
            print(f"\n--- {STAGE_MAP.get(stage, stage)} ({jsonl_path.name}) ---")
            stats = _backfill_rewrite_for_file(
                jsonl_path,
                api_base=args.api_base,
                api_key=args.api_key,
                model=args.model,
                concurrency=args.concurrency,
                max_retries=args.max_retries,
                reranker=reranker,
                temperature=args.rewrite_temperature,
                reranker_threshold=args.rewrite_reranker_threshold,
                reranker_max_length=args.rewrite_reranker_max_length,
            )
            all_stats[stage] = stats
            print(f"  总条数={stats['total']}  原有={stats['already_ok']}  "
                  f"本次补写={stats['filled']}  仍缺失={stats['still_missing']}")
        print("\n✅ 补写完成")
        return

    print("=" * 60)
    print("数学 RAG 召回测试集构建（双查询）")
    print("=" * 60)
    print(f"学段: {args.stages}")
    print(f"每学段样本: {args.samples_per_stage}")
    if templates.get("storage_tag"):
        print(f"embedding storage_tag: {templates['storage_tag']}")
    print(f"chunk 索引模板: {chunk_index_template}")
    print(f"qa 索引模板: {qa_index_template}")
    print(f"rewritten_query: {'开启' if args.rewrite else '关闭'}")
    print("=" * 60)

    all_stats: Dict[str, dict] = {}
    for stage in args.stages:
        stage_cn = STAGE_MAP[stage]
        print(f"\n{'─' * 50}\n构建 {stage_cn}\n{'─' * 50}")
        samples = sample_stage_data(
            stage,
            args.samples_per_stage,
            seed=args.seed,
            chunk_index_template=chunk_index_template,
            qa_index_template=qa_index_template,
        )

        if args.rewrite and samples:
            samples = rewrite_queries_concurrent(
                samples, args.api_base, args.api_key, args.model, args.concurrency,
                reranker=reranker, temperature=args.rewrite_temperature,
                reranker_threshold=args.rewrite_reranker_threshold,
                reranker_max_length=args.rewrite_reranker_max_length,
            )

            seen_keys = {_sample_key(s) for s in samples}
            rounds = 0
            while rounds < max(1, args.resample_max_rounds):
                missing_idx = [
                    i for i, s in enumerate(samples)
                    if s.generation_ok and s.original_query and not str(s.rewritten_query or "").strip()
                ]
                if not missing_idx:
                    break
                rounds += 1
                needed = len(missing_idx)
                batch_seed = args.seed + 1000 + rounds
                print(f"  [补采轮次 {rounds}] rewritten 缺口 {needed}，本轮按缺口抽样 {needed}（seed={batch_seed}）")

                batch = sample_stage_data(
                    stage,
                    needed,
                    seed=batch_seed,
                    chunk_index_template=chunk_index_template,
                    qa_index_template=qa_index_template,
                )
                uniq_batch: List[TestSample] = []
                for s in batch:
                    key = _sample_key(s)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    uniq_batch.append(s)

                if not uniq_batch:
                    print("  ⚠ 本轮无新增样本（均重复），停止补采。")
                    break

                uniq_batch = rewrite_queries_concurrent(
                    uniq_batch, args.api_base, args.api_key, args.model, args.concurrency,
                    reranker=reranker, temperature=args.rewrite_temperature,
                    reranker_threshold=args.rewrite_reranker_threshold,
                    reranker_max_length=args.rewrite_reranker_max_length,
                )

                pass_batch = [
                    s for s in uniq_batch
                    if s.generation_ok and s.original_query and str(s.rewritten_query or "").strip()
                ]
                if not pass_batch:
                    print(f"  [补采轮次 {rounds}] 新样本全部未通过改写校验")
                    continue

                fill_n = min(len(missing_idx), len(pass_batch))
                for j in range(fill_n):
                    old_qid = samples[missing_idx[j]].qid
                    samples[missing_idx[j]] = pass_batch[j]
                    samples[missing_idx[j]].qid = old_qid
                print(
                    f"  [补采轮次 {rounds}] 新增通过 {len(pass_batch)}，"
                    f"已回填 {fill_n}，剩余缺口 {len(missing_idx) - fill_n}"
                )

            remain = sum(
                1 for s in samples
                if s.generation_ok and s.original_query and not str(s.rewritten_query or "").strip()
            )
            if remain > 0:
                print(f"  ⚠ {stage_cn} 仍有 {remain} 条 rewritten 为空（达到补采上限后保留为空）")
            _reindex_stage_qids(samples, stage_cn)

        output_path = out_dir / f"retrieval_testset_{stage}.jsonl"
        save_testset(samples, output_path)

        valid = [s for s in samples if s.generation_ok and s.original_query]
        rewritten_ok = sum(1 for s in valid if s.rewritten_query)
        by_source: Dict[str, int] = {}
        for s in valid:
            by_source[s.source_type] = by_source.get(s.source_type, 0) + 1

        all_stats[stage] = {
            "stage_cn": stage_cn,
            "total_sampled": len(samples),
            "valid_with_original_query": len(valid),
            "valid_with_rewritten_query": rewritten_ok,
            "retrieval_runs_if_dual": len(valid) * (2 if args.rewrite else 1),
            "by_source_type": by_source,
            "rewrite": args.rewrite,
        }

    save_stats(all_stats, out_dir / "build_stats.json")
    print("\n✅ 完成")


if __name__ == "__main__":
    main()
