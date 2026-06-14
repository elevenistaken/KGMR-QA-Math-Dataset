"""
Entity merge pipeline for math LightRAG graph.

Pipeline:
1) Filter entities by allowed math entity types (13-class whitelist)
2) Type-bucketed embedding Top-K recall (no hash/rule buckets)
3) Threshold filtering + LLM JSON judgment (OpenAI-compatible vLLM endpoint)
4) Export merge clusters and alias map (no in-place graph mutation)
5) Optional isolated-node pruning in rebuild stage after disambiguation
"""

from __future__ import annotations

import asyncio
import base64
import argparse
import json
import logging
import os
import re
import unicodedata
import zlib
from collections import defaultdict
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import aiohttp
import networkx as nx
import numpy as np

from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import compute_mdhash_id
from lightrag.constants import GRAPH_FIELD_SEP
from math_prompt import MATH_ENTITIES, MATH_PROMPTS


logger = logging.getLogger("math_rag.entity_merge_pipeline")
if not logger.handlers:
    logging.basicConfig(
        level=getattr(logging, os.getenv("MERGE_LOG_LEVEL", "INFO").upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

WORKING_DIR = os.getenv("WORKING_DIR", "/home/beau/lightrag/senior_lightrag")
GRAPH_PATH = os.getenv(
    "GRAPH_PATH", f"{WORKING_DIR}/graph_chunk_entity_relation.graphml"
)
OUTPUT_DIR = os.getenv("MERGE_OUTPUT_DIR", f"{WORKING_DIR}/merge_outputs")

VLLM_API_BASE = os.getenv("VLLM_API_BASE", "http://localhost:8000/v1")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "token-abcd")
VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME", "qwen3-4b-instruct")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "16384"))
LLM_MAX_ASYNC = int(os.getenv("LLM_MAX_ASYNC", "16"))


# VLLM_API_BASE = os.getenv("VLLM_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
# VLLM_API_KEY = os.getenv("VLLM_API_KEY", "sk-abeb34d948b94a65989f1294e5dd8bad")
# VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME", "qwen3.5-plus")
# LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "8192"))
# LLM_MAX_ASYNC = int(os.getenv("LLM_MAX_ASYNC", "8"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
# 在 merge 后重构阶段可选清理孤立点（degree == 0），默认开启
PRUNE_ISOLATED_NODES_AFTER_MERGE = (
    os.getenv("PRUNE_ISOLATED_NODES_AFTER_MERGE", "true").lower() == "true"
)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:0.6b")
# Keep embedding mode consistent with run_math_lightrag.py:
# - "ollama" for Ollama API
# - otherwise treat value as local embedding model path
EMBEDDING_MODE = os.getenv(
    "EMBEDDING_MODE", "/home/beau/train_embedding/merged_qwen3_embedding_sft"
).strip()
LOCAL_EMBEDDING_DEVICE = os.getenv("LOCAL_EMBEDDING_DEVICE", "auto")
MAX_EMBED_TOKENS = int(os.getenv("MAX_EMBED_TOKENS", "512"))
LOCAL_EMBEDDING_MAX_LENGTH = int(
    os.getenv("LOCAL_EMBEDDING_MAX_LENGTH", str(MAX_EMBED_TOKENS))
)
LOCAL_EMBEDDING_EFFECTIVE_MAX_LENGTH = min(
    LOCAL_EMBEDDING_MAX_LENGTH, MAX_EMBED_TOKENS
)
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
USE_CUSTOM_DIMENSIONS = os.getenv("USE_CUSTOM_DIMENSIONS", "true").lower() == "true"
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))

MAX_DESC_CHARS = int(os.getenv("MERGE_MAX_DESC_CHARS", "280"))
EMBED_LOW_THRESHOLD = float(os.getenv("MERGE_EMBED_LOW", "0.84"))
TYPE_RECALL_TOP_K = int(os.getenv("MERGE_TYPE_RECALL_TOPK", "24"))
MAX_LLM_CANDIDATES_PER_ANCHOR = int(os.getenv("MERGE_LLM_GROUP_SIZE", "12"))
LLM_COMPONENT_ROLLING_WINDOW = int(os.getenv("MERGE_LLM_COMPONENT_WINDOW", "10"))
MAX_COMPONENT_NODES_FOR_LLM = int(os.getenv("MERGE_MAX_COMPONENT_NODES", "60"))
BRIDGE_NODES_PER_CHUNK = int(os.getenv("MERGE_BRIDGE_NODES_PER_CHUNK", "3"))
LLM_DESC_MAX_CHARS = int(os.getenv("MERGE_LLM_DESC_MAX_CHARS", "320"))
# Keep merged description limits aligned with entity description length budget.
# Prompt-side limit stays at MAX_DESC_CHARS; system-side truncation keeps 20-30 chars buffer.
MERGED_DESC_TRUNCATE_BUFFER = max(
    20, min(30, int(os.getenv("MERGE_MERGED_DESC_TRUNCATE_BUFFER", "24")))
)
MERGED_DESC_MAX_CHARS = MAX_DESC_CHARS + MERGED_DESC_TRUNCATE_BUFFER
MERGED_DESC_PROMPT_MAX_CHARS = MAX_DESC_CHARS
ALLOWED_ENTITY_TYPES = set(MATH_ENTITIES)


@dataclass
class EntityRecord:
    name: str
    entity_id: str
    entity_type: str
    description: str
    degree: int
    chunk_ids: list[str]
    doc_ids: list[str]


@dataclass
class PairScore:
    a: str
    b: str
    stage1_reasons: list[str]
    stage1_score: float
    embedding_cosine: float | None
    decision: str  # auto_merge / llm_pending / reject / llm_merge / llm_reject


# -----------------------------------------------------------------------------
# Normalization and candidate generation
# -----------------------------------------------------------------------------


def normalize_name(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").strip().lower()
    t = re.sub(r"\s+", "", t)
    t = t.replace("（", "(").replace("）", ")")
    t = t.replace("，", ",").replace("：", ":").replace("；", ";")
    t = t.replace("−", "-").replace("—", "-")
    t = re.sub(r"[\"'“”‘’`]", "", t)
    return t


def _is_null_like_text(text: str) -> bool:
    return text.strip().lower() in {"none", "null"}


def _split_ids(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        raw = []
        for x in value:
            text = str(x).strip()
            if text and not _is_null_like_text(text):
                raw.append(text)
    else:
        text = str(value).strip()
        if not text or _is_null_like_text(text):
            return []
        raw = [
            x.strip()
            for x in re.split(r"[;,|]", text)
            if x.strip() and not _is_null_like_text(x.strip())
        ]
    # de-duplicate while preserving order
    return list(dict.fromkeys(raw))


def _dedup_keep_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys([str(x) for x in items if str(x).strip()]))


def _normalize_to_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return _dedup_keep_order([str(x).strip() for x in value if str(x).strip()])
    text = str(value).strip()
    if not text:
        return []
    return [text]


def _split_graph_field(value: Any) -> list[str]:
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    parts = [x.strip() for x in text.split(GRAPH_FIELD_SEP) if x.strip()]
    if len(parts) <= 1:
        parts = [x.strip() for x in re.split(r"[;,|]", text) if x.strip()]
    return _dedup_keep_order(parts)


def _join_graph_field(values: list[str]) -> str:
    uniq = sorted({str(x).strip() for x in values if str(x).strip()})
    return GRAPH_FIELD_SEP.join(uniq)


def _join_graph_field_ordered(values: list[str]) -> str:
    return GRAPH_FIELD_SEP.join(
        _dedup_keep_order([str(x).strip() for x in values if str(x).strip()])
    )


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _load_chunk_doc_file_index(working_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """
    Build chunk -> doc/file index from LightRAG text chunk store.
    This keeps traceability compatible with native source_id=chunk_id semantics.
    """
    chunk_to_doc: dict[str, str] = {}
    chunk_to_file: dict[str, str] = {}
    text_chunk_path = working_dir / "kv_store_text_chunks.json"
    if not text_chunk_path.exists():
        return chunk_to_doc, chunk_to_file
    try:
        obj = json.loads(text_chunk_path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("Failed to read %s: %s", str(text_chunk_path), str(e))
        return chunk_to_doc, chunk_to_file
    if not isinstance(obj, dict):
        return chunk_to_doc, chunk_to_file
    for chunk_id, rec in obj.items():
        cid = str(chunk_id).strip()
        if not cid:
            continue
        if isinstance(rec, dict):
            doc_id = str(rec.get("full_doc_id", "") or "").strip()
            file_path = str(rec.get("file_path", "") or "").strip()
            if doc_id:
                chunk_to_doc[cid] = doc_id
            if file_path:
                chunk_to_file[cid] = file_path
    return chunk_to_doc, chunk_to_file


def _build_citation_id(chunk_id: str, doc_id: str = "") -> str:
    seed = f"{doc_id}::{chunk_id}" if doc_id else chunk_id
    return compute_mdhash_id(seed, prefix="cite-")


async def build_stage1_pairs_by_type_recall(
    entities: dict[str, EntityRecord],
) -> dict[tuple[str, str], PairScore]:
    """
    Stage1: recall candidate pairs in each entity_type bucket.
    Uses embedding Top-K neighbors to avoid cross-type comparisons.
    """
    by_type: dict[str, list[str]] = defaultdict(list)
    for name, rec in entities.items():
        by_type[rec.entity_type].append(name)

    scored: dict[tuple[str, str], PairScore] = {}
    for entity_type, names in by_type.items():
        uniq_names = sorted(dict.fromkeys(names))
        if len(uniq_names) < 2:
            continue

        texts = [entity_embed_text(entities[n]) for n in uniq_names]
        vectors = await embedding_texts(texts)

        # Cosine similarity matrix via row-normalized dot product.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        normed = vectors / norms
        sim_mat = np.matmul(normed, normed.T)

        top_k = max(1, min(TYPE_RECALL_TOP_K, len(uniq_names) - 1))
        for i, a in enumerate(uniq_names):
            row = sim_mat[i]
            # Obtain top_k + self candidates, then skip self.
            candidate_idx = np.argpartition(-row, top_k)[: top_k + 1]
            for j in candidate_idx:
                if i == j:
                    continue
                b = uniq_names[int(j)]
                pair = tuple(sorted((a, b)))
                sim = float(row[int(j)])
                prev = scored.get(pair)
                prev_sim = prev.embedding_cosine if (prev and prev.embedding_cosine is not None) else -1.0
                if prev is None or prev_sim < sim:
                    scored[pair] = PairScore(
                        a=pair[0],
                        b=pair[1],
                        stage1_reasons=[f"type::{entity_type}"],
                        stage1_score=sim,
                        embedding_cosine=sim,
                        decision="llm_pending",
                    )
    return scored


def build_connected_subgraphs_by_type(
    entities: dict[str, EntityRecord],
    pair_map: dict[tuple[str, str], PairScore],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """
    Build type-bucketed similarity graph with EMBED_LOW_THRESHOLD edges and return
    connected subgraphs (equivalent to BFS/DFS components).
    """
    by_type: dict[str, list[str]] = defaultdict(list)
    for name, rec in entities.items():
        by_type[rec.entity_type].append(name)

    node_component_id: dict[str, str] = {}
    components: list[dict[str, Any]] = []

    for entity_type, names in by_type.items():
        uniq_names = sorted(dict.fromkeys(names))
        if len(uniq_names) < 2:
            continue

        g = nx.Graph()
        g.add_nodes_from(uniq_names)

        for (a, b), pair in pair_map.items():
            if entities[a].entity_type != entity_type:
                continue
            sim = float(pair.embedding_cosine if pair.embedding_cosine is not None else 0.0)
            if sim >= EMBED_LOW_THRESHOLD:
                g.add_edge(a, b, similarity=sim)

        comp_idx = 0
        for comp_nodes in nx.connected_components(g):
            if len(comp_nodes) <= 1:
                continue
            sorted_nodes = sorted(comp_nodes)
            component_id = f"{entity_type}::cc_{comp_idx}"
            comp_idx += 1
            for n in sorted_nodes:
                node_component_id[n] = component_id
            components.append(
                {
                    "component_id": component_id,
                    "entity_type": entity_type,
                    "size": len(sorted_nodes),
                    "nodes": sorted_nodes,
                }
            )

    components.sort(key=lambda x: (-x["size"], x["component_id"]))
    return components, node_component_id


# -----------------------------------------------------------------------------
# Embedding
# -----------------------------------------------------------------------------


def entity_embed_text(e: EntityRecord) -> str:
    desc = (e.description or "").replace("\n", " ").strip()[:MAX_DESC_CHARS]
    # Entity type is already enforced by type-bucketed recall; excluding it here
    # avoids injecting duplicated priors into embedding similarity.
    return f"实体名: {e.name}\n描述: {desc}"


async def ollama_embed(texts: list[str]) -> np.ndarray:
    all_embeddings: list[list[float]] = []
    url = f"{OLLAMA_HOST}/api/embed"
    async with aiohttp.ClientSession() as session:
        for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[i : i + EMBEDDING_BATCH_SIZE]
            payload: dict[str, Any] = {
                "model": OLLAMA_EMBEDDING_MODEL,
                "input": batch,
            }
            if USE_CUSTOM_DIMENSIONS:
                payload["dimensions"] = EMBEDDING_DIM
            async with session.post(
                url, json=payload, timeout=aiohttp.ClientTimeout(total=120)
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(f"Ollama embed failed: {resp.status}, {text[:200]}")
                data = await resp.json()
                all_embeddings.extend(data["embeddings"])
    arr = np.array(all_embeddings, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(texts):
        raise ValueError("Unexpected embedding shape.")
    return arr


@lru_cache(maxsize=1)
def _load_local_embedding_model(model_path: str):
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as e:
        raise ImportError(
            "Local embedding mode requires torch and transformers."
        ) from e

    resolved_path = str(Path(model_path).expanduser())
    if not Path(resolved_path).exists():
        raise FileNotFoundError(f"Local embedding model path does not exist: {resolved_path}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            resolved_path,
            trust_remote_code=True,
            fix_mistral_regex=True,
        )
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(
            resolved_path, trust_remote_code=True
        )
    model = AutoModel.from_pretrained(resolved_path, trust_remote_code=True)

    if LOCAL_EMBEDDING_DEVICE == "auto":
        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability()
            capability_tag = f"sm_{capability[0]}{capability[1]}"
            supported_arch = set(torch.cuda.get_arch_list())
            if capability_tag in supported_arch:
                device = "cuda"
            else:
                device = "cpu"
        else:
            device = "cpu"
    else:
        device = LOCAL_EMBEDDING_DEVICE
    model = model.to(device)
    model.eval()
    return tokenizer, model, device


def _mean_pooling(last_hidden_state: Any, attention_mask: Any) -> Any:
    import torch

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked_embeddings = last_hidden_state * mask
    sum_embeddings = torch.sum(masked_embeddings, dim=1)
    sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


async def local_model_embed(texts: list[str]) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    all_embeddings: list[np.ndarray] = []
    model_path = str(Path(EMBEDDING_MODE).expanduser())
    tokenizer, embed_model, device = _load_local_embedding_model(model_path)

    for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch_texts = texts[i : i + EMBEDDING_BATCH_SIZE]
        encoded = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=LOCAL_EMBEDDING_EFFECTIVE_MAX_LENGTH,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.inference_mode():
            outputs = embed_model(**encoded)
            if hasattr(outputs, "sentence_embedding"):
                embeddings = outputs.sentence_embedding
            elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                embeddings = outputs.pooler_output
            elif hasattr(outputs, "last_hidden_state"):
                embeddings = _mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
            else:
                raise ValueError(
                    "Local embedding output missing sentence_embedding/pooler_output/last_hidden_state"
                )
        if USE_CUSTOM_DIMENSIONS:
            if embeddings.shape[1] < EMBEDDING_DIM:
                raise ValueError(
                    f"Model dim {embeddings.shape[1]} < EMBEDDING_DIM {EMBEDDING_DIM}"
                )
            embeddings = embeddings[:, :EMBEDDING_DIM]
            embeddings = F.normalize(embeddings, p=2, dim=1)
        else:
            embeddings = F.normalize(embeddings, p=2, dim=1)
        all_embeddings.append(embeddings.detach().cpu().numpy().astype(np.float32))

    arr = np.vstack(all_embeddings) if all_embeddings else np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(texts):
        raise ValueError("Unexpected local embedding shape.")
    return arr


async def embedding_texts(texts: list[str]) -> np.ndarray:
    mode = EMBEDDING_MODE.lower().strip()
    if mode == "ollama":
        return await ollama_embed(texts)
    return await local_model_embed(texts)


# -----------------------------------------------------------------------------
# LLM judgment
# -----------------------------------------------------------------------------


def safe_json_load(text: str) -> dict[str, Any]:
    body = (text or "").strip()
    if not body:
        raise ValueError("Empty LLM output")

    # Fast path: already valid JSON.
    try:
        obj = json.loads(body)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Remove markdown code fences if present.
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", body, flags=re.IGNORECASE)
    if fence_match:
        fenced = fence_match.group(1).strip()
        if fenced:
            try:
                obj = json.loads(fenced)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass

    # Extract first balanced JSON object from mixed text (e.g. think + JSON).
    start = body.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(body)):
            ch = body[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = body[start : i + 1].strip()
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        break
        start = body.find("{", start + 1)

    raise ValueError("Failed to parse JSON object from LLM output")


def _parse_disambiguation_categories(
    llm_output: str,
    id_to_name: dict[str, str],
    name_to_ids: dict[str, list[str]],
) -> tuple[list[dict[str, Any]], bool, dict[str, Any]]:
    """
    Parse and repair LLM category JSON for disambiguation.
    Returns (categories, needs_retry, stats).
    """
    stats: dict[str, Any] = {
        "parse_error": 0,
        "raw_group_count": 0,
        "invalid_id_count": 0,
        "duplicate_cross_group_count": 0,
        "missing_count": 0,
        "missing_entity_ids": [],
    }
    expected_ids = set(id_to_name.keys())

    try:
        obj = safe_json_load(llm_output)
    except Exception:
        stats["parse_error"] = 1
        # Fallback to singleton groups in caller after retry.
        return [], True, stats

    raw_categories = obj.get("categories", []) if isinstance(obj, dict) else []
    if not isinstance(raw_categories, list):
        stats["parse_error"] = 1
        return [], True, stats
    stats["raw_group_count"] = len(raw_categories)

    cleaned: list[dict[str, Any]] = []
    assigned: set[str] = set()
    dup_count = 0
    invalid_count = 0

    for cat in raw_categories:
        if not isinstance(cat, dict):
            continue
        cat_name = str(cat.get("category", "") or "").strip()
        merged_desc = str(cat.get("merged_description", "") or "").strip()

        raw_ids = _normalize_to_str_list(cat.get("entity_ids", []))
        raw_names = _normalize_to_str_list(cat.get("entities", []))

        resolved_ids: list[str] = []
        for eid in raw_ids:
            if eid in expected_ids:
                resolved_ids.append(eid)
            else:
                invalid_count += 1
        for name in raw_names:
            eids = name_to_ids.get(name, [])
            valid_eids = [eid for eid in eids if eid in expected_ids]
            if len(valid_eids) == 1:
                resolved_ids.append(valid_eids[0])
            elif len(valid_eids) > 1:
                # Ambiguous duplicate names should not be guessed into one id.
                invalid_count += 1
            elif name:
                invalid_count += 1
        resolved_ids = _dedup_keep_order(resolved_ids)
        if not resolved_ids:
            continue

        final_ids: list[str] = []
        for eid in resolved_ids:
            if eid in assigned:
                dup_count += 1
                continue
            assigned.add(eid)
            final_ids.append(eid)
        if not final_ids:
            continue

        final_names = [id_to_name[eid] for eid in final_ids if eid in id_to_name]
        cleaned.append(
            {
                "category": cat_name or (final_names[0] if final_names else final_ids[0]),
                "entity_ids": final_ids,
                "entities": final_names,
                "merged_description": merged_desc,
            }
        )

    missing_ids = [eid for eid in id_to_name.keys() if eid not in assigned]
    stats["invalid_id_count"] = invalid_count
    stats["duplicate_cross_group_count"] = dup_count
    stats["missing_count"] = len(missing_ids)
    stats["missing_entity_ids"] = missing_ids

    # Always repair missing ids into singleton groups to keep full coverage.
    for eid in missing_ids:
        cleaned.append(
            {
                "category": id_to_name[eid],
                "entity_ids": [eid],
                "entities": [id_to_name[eid]],
                "merged_description": "",
            }
        )

    needs_retry = (
        stats["parse_error"] > 0
        or stats["raw_group_count"] == 0
        or stats["invalid_id_count"] > 0
        or stats["duplicate_cross_group_count"] > 0
        or stats["missing_count"] > 0
    )
    return cleaned, needs_retry, stats


async def llm_judge_group(
    anchor: EntityRecord,
    candidates: list[EntityRecord],
) -> dict[str, Any]:
    candidate_lines = []
    for c in candidates:
        d = (c.description or "").replace("\n", " ").strip()[:LLM_DESC_MAX_CHARS]
        candidate_lines.append(
            {
                "entity_name": c.name,
                "entity_id": c.entity_id,
                "description": d,
            }
        )
    anchor_payload = {
        "entity_name": anchor.name,
        "entity_id": anchor.entity_id,
        "description": (anchor.description or "").replace("\n", " ").strip()[:LLM_DESC_MAX_CHARS],
    }
    entity_payload = [anchor_payload, *candidate_lines]
    input_entity_names = [anchor.name, *[c.name for c in candidates]]
    input_entity_ids = [anchor.entity_id, *[c.entity_id for c in candidates]]
    id_to_name = {anchor.entity_id: anchor.name}
    id_to_name.update({c.entity_id: c.name for c in candidates})
    name_to_ids: dict[str, list[str]] = defaultdict(list)
    for eid, nm in id_to_name.items():
        name_to_ids[nm].append(eid)
    name_to_ids = {k: _dedup_keep_order(v) for k, v in name_to_ids.items()}
    # Name fallback is allowed only when the name uniquely maps to one id.
    unique_name_to_id = {nm: ids[0] for nm, ids in name_to_ids.items() if len(ids) == 1}
    prompt = MATH_PROMPTS["entity_disambiguation_classification_prompt"].format(
        entity_payload=json.dumps(entity_payload, ensure_ascii=False, indent=2),
        entity_names=json.dumps(input_entity_names, ensure_ascii=False),
        entity_ids=json.dumps(input_entity_ids, ensure_ascii=False),
        language="中文",
        examples="\n\n".join(
            MATH_PROMPTS.get("entity_disambiguation_classification_examples", [])
        ),
        merged_desc_max_chars=MERGED_DESC_PROMPT_MAX_CHARS,
    )
    raw = await openai_complete_if_cache(
        VLLM_MODEL_NAME,
        prompt,
        system_prompt=MATH_PROMPTS["entity_disambiguation_classification_system_prompt"].format(
            merged_desc_max_chars=MERGED_DESC_PROMPT_MAX_CHARS
        ),
        history_messages=None,
        api_key=VLLM_API_KEY,
        base_url=VLLM_API_BASE,
        max_tokens=LLM_MAX_TOKENS,
        temperature=LLM_TEMPERATURE,
    )
    categories, needs_retry, stats = _parse_disambiguation_categories(
        raw, id_to_name=id_to_name, name_to_ids=name_to_ids
    )
    if needs_retry:
        logger.warning(
            "Disambiguation schema repaired without in-group retry (group size=%d, raw_groups=%d, invalid=%d, dup=%d, missing=%d).",
            len(input_entity_ids),
            stats["raw_group_count"],
            stats["invalid_id_count"],
            stats["duplicate_cross_group_count"],
            stats["missing_count"],
        )
        # Conservative fallback only when repaired categories are still empty.
        if not categories:
            categories = [
                {
                    "category": id_to_name[eid],
                    "entity_ids": [eid],
                    "entities": [id_to_name[eid]],
                    "merged_description": "",
                }
                for eid in input_entity_ids
            ]

    anchor_group_entities: list[str] = []
    anchor_group_entity_ids: list[str] = []
    merged_desc = ""
    merged_category = ""
    candidate_id_to_name = {c.entity_id: c.name for c in candidates}
    candidate_ids = [c.entity_id for c in candidates]
    for cat in categories:
        ents = cat.get("entities", []) or []
        ent_ids = cat.get("entity_ids", []) or []
        # Prefer ID/hash-based classification. Name fallback is only for unique names.
        if anchor.entity_id in ent_ids or (
            anchor.name in ents and anchor.name in unique_name_to_id
        ):
            anchor_group_entities = [str(x) for x in ents]
            anchor_group_entity_ids = [str(x) for x in ent_ids]
            merged_desc = str(cat.get("merged_description", "") or "").strip()
            merged_category = str(cat.get("category", "") or "").strip()
            break

    # Primary: entity_id/hash; Secondary: unique-name fallback for models that miss IDs.
    similar_ids = [i for i in anchor_group_entity_ids if i in candidate_id_to_name]
    candidate_name_to_ids: dict[str, list[str]] = defaultdict(list)
    for c in candidates:
        candidate_name_to_ids[c.name].append(c.entity_id)
    similar_names = [n for n in anchor_group_entities if n in candidate_name_to_ids]
    similar_ids_from_names = [
        candidate_name_to_ids[n][0]
        for n in set(similar_names)
        if len(candidate_name_to_ids[n]) == 1
    ]
    similar_ids = _dedup_keep_order(similar_ids + similar_ids_from_names)
    similar = [candidate_id_to_name[i] for i in similar_ids if i in candidate_id_to_name]
    dissimilar_ids = [i for i in candidate_ids if i not in set(similar_ids)]
    dissimilar = [candidate_id_to_name[i] for i in dissimilar_ids if i in candidate_id_to_name]
    if len(merged_desc) > MERGED_DESC_MAX_CHARS:
        merged_desc = merged_desc[:MERGED_DESC_MAX_CHARS]
    unresolved_entity_ids: list[str] = []
    if int(stats.get("parse_error", 0) or 0) > 0 or int(stats.get("raw_group_count", 0) or 0) == 0:
        # Parse failure means this group should be reconsidered in second pass.
        unresolved_entity_ids = list(input_entity_ids)
    else:
        missing_ids = [str(x) for x in (stats.get("missing_entity_ids", []) or []) if str(x).strip()]
        unresolved_entity_ids = _dedup_keep_order(missing_ids)
        # If schema has invalid/duplicate refs, mark this group for second-pass recheck.
        if int(stats.get("invalid_id_count", 0) or 0) > 0 or int(
            stats.get("duplicate_cross_group_count", 0) or 0
        ) > 0:
            unresolved_entity_ids = _dedup_keep_order(unresolved_entity_ids + list(input_entity_ids))
    return {
        "相似实体": list(similar),
        "相似实体ID": list(similar_ids),
        "不相似实体": list(dissimilar),
        "不相似实体ID": list(dissimilar_ids),
        "合并后描述": merged_desc,
        "合并后类别名": merged_category,
        "__schema_issue": bool(needs_retry),
        "__schema_stats": stats,
        "__unresolved_entity_ids": unresolved_entity_ids,
    }


# -----------------------------------------------------------------------------
# Cluster
# -----------------------------------------------------------------------------


class UnionFind:
    def __init__(self, items: list[str]):
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x: str) -> str:
        p = self.parent[x]
        if p != x:
            self.parent[x] = self.find(p)
        return self.parent[x]

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def choose_canonical(cluster: list[str], entities: dict[str, EntityRecord]) -> str:
    # Prefer high degree (graph centrality proxy), then shorter name.
    return sorted(
        cluster,
        key=lambda n: (-entities[n].degree, len(normalize_name(n)), len(n), n),
    )[0]


# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------


async def main(
    working_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    graph_path: str | Path | None = None,
) -> None:
    _graph_path = str(graph_path or GRAPH_PATH)
    out_dir = Path(output_dir or OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(working_dir or WORKING_DIR)
    chunk_to_doc, chunk_to_file = _load_chunk_doc_file_index(work_dir)

    logger.info("📥 [1/6] Load graph: %s", _graph_path)
    graph = nx.read_graphml(_graph_path)
    entities: dict[str, EntityRecord] = {}
    filtered_invalid_type = 0
    ug = graph.to_undirected()
    for name, data in graph.nodes(data=True):
        n = str(name)
        entity_type = str(data.get("entity_type", "UNKNOWN") or "UNKNOWN")
        if entity_type not in ALLOWED_ENTITY_TYPES:
            filtered_invalid_type += 1
            continue
        entity_id = str(data.get("entity_id", n) or n)
        chunk_ids = _split_ids(data.get("chunk_id", None))
        if not chunk_ids:
            chunk_ids = _split_ids(data.get("chunk_ids", None))
        if not chunk_ids:
            chunk_ids = _split_graph_field(data.get("source_id", None))
        doc_ids = _split_ids(data.get("doc_id", None))
        if not doc_ids:
            doc_ids = _split_ids(data.get("doc_ids", None))
        if not doc_ids:
            doc_ids = _split_graph_field(data.get("source_doc_id", None))
        entities[n] = EntityRecord(
            name=n,
            entity_id=entity_id,
            entity_type=entity_type,
            description=str(data.get("description", "") or ""),
            degree=int(ug.degree(n)),
            chunk_ids=chunk_ids,
            doc_ids=doc_ids,
        )
    logger.info("   Entities (allowed types): %d", len(entities))
    logger.info("   Filtered invalid-type entities: %d", filtered_invalid_type)

    logger.info("🔎 [2/6] Stage1 type-bucketed embedding recall")
    pair_map = await build_stage1_pairs_by_type_recall(entities)
    logger.info("   Candidate pairs: %d", len(pair_map))

    if not pair_map:
        logger.warning("No candidates found. Export empty merge outputs and exit.")
        rolling_window = max(
            1, min(LLM_COMPONENT_ROLLING_WINDOW, MAX_LLM_CANDIDATES_PER_ANCHOR)
        )
        entity_traceability_records: list[dict[str, Any]] = []
        citation_index: dict[str, dict[str, str]] = {}
        for n in sorted(entities.keys()):
            rec = entities[n]
            source_chunk_ids = sorted(dict.fromkeys([x for x in rec.chunk_ids if x]))
            source_doc_ids: set[str] = {x for x in rec.doc_ids if x}
            citation_ids: list[str] = []
            for cid in source_chunk_ids:
                did = chunk_to_doc.get(cid, "").strip()
                if did:
                    source_doc_ids.add(did)
                citation_id = _build_citation_id(cid, did)
                citation_ids.append(citation_id)
                citation_index[citation_id] = {
                    "chunk_id": cid,
                    "doc_id": did,
                    "file_path": chunk_to_file.get(cid, ""),
                }
            final_entity_id = str(rec.entity_id).strip() or n
            entity_traceability_records.append(
                {
                    "final_entity_id": final_entity_id,
                    "entity_trace_id": compute_mdhash_id(
                        final_entity_id, prefix="trace-ent-"
                    ),
                    "canonical_name": n,
                    "is_merged": False,
                    "member_names": [n],
                    "member_entity_ids": [final_entity_id],
                    "source_chunk_ids": source_chunk_ids,
                    "source_doc_ids": sorted(source_doc_ids),
                    "citation_ids": sorted(dict.fromkeys(citation_ids)),
                }
            )
        summary = {
            "total_entities": len(entities),
            "stage1_candidate_pairs": 0,
            "embedding_reject_pairs": 0,
            "llm_pending_pairs": 0,
            "llm_merge_pairs": 0,
            "llm_reject_pairs": 0,
            "llm_group_count": 0,
            "llm_pass1_group_count": 0,
            "llm_pass2_group_count": 0,
            "llm_pass2_node_count": 0,
            "merged_cluster_count": 0,
            "alias_entity_count": 0,
            "traceable_final_entities": len(entity_traceability_records),
            "citation_index_count": len(citation_index),
            "config": {
                "embed_low_threshold": EMBED_LOW_THRESHOLD,
                "type_recall_top_k": TYPE_RECALL_TOP_K,
                "llm_temperature": LLM_TEMPERATURE,
                "llm_group_size": MAX_LLM_CANDIDATES_PER_ANCHOR,
                "llm_component_rolling_window": rolling_window,
                "max_component_nodes_for_llm": MAX_COMPONENT_NODES_FOR_LLM,
                "bridge_nodes_per_chunk": BRIDGE_NODES_PER_CHUNK,
                "llm_desc_max_chars": LLM_DESC_MAX_CHARS,
                "merged_desc_max_chars": MERGED_DESC_MAX_CHARS,
                "merged_desc_prompt_max_chars": MERGED_DESC_PROMPT_MAX_CHARS,
                "merged_desc_truncate_buffer": MERGED_DESC_TRUNCATE_BUFFER,
                "allowed_entity_type_count": len(ALLOWED_ENTITY_TYPES),
                "filtered_invalid_type_entities": filtered_invalid_type,
                "graph_edge_threshold": EMBED_LOW_THRESHOLD,
                "graph_threshold_unified_with_embed_low": True,
                "prune_isolated_nodes_after_merge": PRUNE_ISOLATED_NODES_AFTER_MERGE,
            },
            "connected_subgraph_count": 0,
        }
        (out_dir / "stage_pairs_scored.json").write_text("[]", encoding="utf-8")
        (out_dir / "llm_decisions.json").write_text("[]", encoding="utf-8")
        (out_dir / "merge_clusters.json").write_text("[]", encoding="utf-8")
        (out_dir / "connected_subgraphs.json").write_text("[]", encoding="utf-8")
        (out_dir / "alias_map.json").write_text("{}", encoding="utf-8")
        (out_dir / "node_component_map.json").write_text("{}", encoding="utf-8")
        (out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "entity_traceability_map.json").write_text(
            json.dumps(entity_traceability_records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (out_dir / "citation_index.json").write_text(
            json.dumps(citation_index, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return

    logger.info("🧮 [3/6] Stage2 threshold filtering")

    llm_pending: list[PairScore] = []
    reject_auto: list[PairScore] = []
    llm_pending_pairs: set[tuple[str, str]] = set()

    for pair in pair_map.values():
        # Stage1 already computes embedding cosine in type buckets.
        sim = float(pair.embedding_cosine if pair.embedding_cosine is not None else 0.0)
        pair.embedding_cosine = sim
        if sim >= EMBED_LOW_THRESHOLD:
            pair.decision = "llm_pending"
            llm_pending.append(pair)
            llm_pending_pairs.add(tuple(sorted((pair.a, pair.b))))
        else:
            pair.decision = "reject"
            reject_auto.append(pair)

    logger.info("   llm_pending=%d, reject=%d", len(llm_pending), len(reject_auto))

    logger.info("   Build threshold connected subgraphs (BFS/DFS-equivalent components)")
    connected_subgraphs, node_component_id = build_connected_subgraphs_by_type(
        entities=entities,
        pair_map=pair_map,
    )
    logger.info("   connected_subgraphs=%d", len(connected_subgraphs))

    logger.info("🤖 [4/6] Stage3 LLM judgment")
    llm_results: list[dict[str, Any]] = []
    llm_merge_pairs: set[tuple[str, str]] = set()
    llm_reject_pairs: set[tuple[str, str]] = set()
    llm_group_descriptions: list[dict[str, Any]] = []
    first_pass_unresolved_nodes: set[str] = set()
    sem = asyncio.Semaphore(LLM_MAX_ASYNC)
    _progress = {"done": 0, "total": 0, "phase": "pass1"}

    def split_component_nodes(nodes: list[str]) -> list[list[str]]:
        max_nodes = max(2, MAX_COMPONENT_NODES_FOR_LLM)
        if len(nodes) <= max_nodes:
            return [nodes]
        return [nodes[i : i + max_nodes] for i in range(0, len(nodes), max_nodes)]

    async def run_one_anchor(
        component_id: str,
        anchor_name: str,
        candidate_names: list[str],
        phase: str,
        collect_unresolved: bool = False,
    ) -> None:
        candidate_entities = [entities[n] for n in candidate_names]
        candidate_name_to_ids: dict[str, list[str]] = defaultdict(list)
        for c in candidate_entities:
            candidate_name_to_ids[c.name].append(c.entity_id)
        candidate_unique_name_to_id = {
            name: ids[0] for name, ids in candidate_name_to_ids.items() if len(ids) == 1
        }
        candidate_id_to_name = {c.entity_id: c.name for c in candidate_entities}
        candidate_ids = set(candidate_id_to_name.keys())
        async with sem:
            try:
                decision = await llm_judge_group(entities[anchor_name], candidate_entities)
            except Exception as e:
                logger.warning(
                    "LLM call failed (component=%s, anchor=%s, candidates=%d): %s",
                    component_id,
                    anchor_name,
                    len(candidate_names),
                    str(e),
                )
                decision = {
                    "相似实体": [],
                    "相似实体ID": [],
                    "不相似实体": candidate_names,
                    "不相似实体ID": list(candidate_ids),
                    "合并后描述": "",
                }
                llm_results.append(
                    {
                        "phase": phase,
                        "component_id": component_id,
                        "anchor": anchor_name,
                        "error": str(e),
                        "decision": decision,
                        "candidates": candidate_names,
                    }
                )
                for n in candidate_names:
                    llm_reject_pairs.add(tuple(sorted((anchor_name, n))))
                if collect_unresolved:
                    first_pass_unresolved_nodes.add(anchor_name)
                    first_pass_unresolved_nodes.update(candidate_names)
                _progress["done"] += 1
                _log_llm_progress()
                return

            llm_results.append(
                {
                    "phase": phase,
                    "component_id": component_id,
                    "anchor": anchor_name,
                    "decision": decision,
                    "candidates": candidate_names,
                }
            )
            sim_ids = set(str(x) for x in (decision.get("相似实体ID", []) or []))
            dis_ids = set(str(x) for x in (decision.get("不相似实体ID", []) or []))
            if not sim_ids:
                sim_ids = {
                    candidate_unique_name_to_id[n]
                    for n in (decision.get("相似实体", []) or [])
                    if n in candidate_unique_name_to_id
                }
            if not dis_ids:
                dis_ids = {
                    candidate_unique_name_to_id[n]
                    for n in (decision.get("不相似实体", []) or [])
                    if n in candidate_unique_name_to_id
                }
            sim_ids = {i for i in sim_ids if i in candidate_ids}
            dis_ids = {i for i in dis_ids if i in candidate_ids}
            sim_names = {candidate_id_to_name[i] for i in sim_ids if i in candidate_id_to_name}
            merged_desc = str(decision.get("合并后描述", "") or "").strip()
            merged_category = str(decision.get("合并后类别名", "") or "").strip()
            if len(merged_desc) > MERGED_DESC_MAX_CHARS:
                merged_desc = merged_desc[:MERGED_DESC_MAX_CHARS]
            if sim_names and (merged_desc or merged_category):
                llm_group_descriptions.append(
                    {
                        "component_id": component_id,
                        "anchor": anchor_name,
                        "anchor_entity_id": entities[anchor_name].entity_id,
                        "members": sorted({anchor_name} | sim_names),
                        "member_entity_ids": sorted(
                            {
                                entities[anchor_name].entity_id,
                                *sim_ids,
                            }
                        ),
                        "merged_category": merged_category,
                        "merged_description": merged_desc,
                    }
                )
            for n in candidate_names:
                key = tuple(sorted((anchor_name, n)))
                nid = entities[n].entity_id
                if nid in sim_ids:
                    llm_merge_pairs.add(key)
                elif nid in dis_ids:
                    llm_reject_pairs.add(key)
                else:
                    llm_reject_pairs.add(key)
            if collect_unresolved:
                unresolved_ids = {
                    str(x).strip()
                    for x in (decision.get("__unresolved_entity_ids", []) or [])
                    if str(x).strip()
                }
                if unresolved_ids:
                    local_id_to_name = {entities[anchor_name].entity_id: anchor_name}
                    local_id_to_name.update(candidate_id_to_name)
                    for eid in unresolved_ids:
                        n = local_id_to_name.get(eid)
                        if n:
                            first_pass_unresolved_nodes.add(n)
            _progress["done"] += 1
            _log_llm_progress()

    def _log_llm_progress() -> None:
        done = _progress["done"]
        total = _progress["total"]
        if total <= 0:
            return
        interval = max(1, total // 20)
        if done % interval == 0 or done == total:
            logger.info(
                "   [%s] %d/%d (%.0f%%) | merge=%d reject=%d",
                _progress["phase"],
                done,
                total,
                done / total * 100,
                len(llm_merge_pairs),
                len(llm_reject_pairs),
            )

    rolling_window = max(1, min(LLM_COMPONENT_ROLLING_WINDOW, MAX_LLM_CANDIDATES_PER_ANCHOR))

    def build_llm_tasks(
        components: list[dict[str, Any]],
        phase: str,
        allowed_nodes: set[str] | None = None,
        collect_unresolved: bool = False,
        pass2_unresolved_nodes: set[str] | None = None,
    ) -> tuple[list[Any], int]:
        tasks: list[Any] = []
        group_count = 0
        for component in components:
            nodes = component["nodes"]
            if allowed_nodes is not None:
                nodes = [n for n in nodes if n in allowed_nodes]
            if len(nodes) <= 1:
                continue
            component_id = component["component_id"]
            if len(nodes) > MAX_COMPONENT_NODES_FOR_LLM:
                logger.info(
                    "Component %s is large (%d nodes), split into chunks of %d",
                    component_id,
                    len(nodes),
                    MAX_COMPONENT_NODES_FOR_LLM,
                )
            chunks = split_component_nodes(nodes)

            def _filter_candidates(anchor: str, raw: list[str]) -> list[str]:
                filtered = [
                    n for n in raw
                    if tuple(sorted((anchor, n))) in llm_pending_pairs
                ]
                if allowed_nodes is not None:
                    filtered = [n for n in filtered if n in allowed_nodes]
                if pass2_unresolved_nodes is not None:
                    filtered = [
                        n for n in filtered
                        if anchor in pass2_unresolved_nodes or n in pass2_unresolved_nodes
                    ]
                return filtered

            # Layer-1: intra-chunk rolling judgment.
            for part_idx, chunk_nodes in enumerate(chunks):
                if len(chunk_nodes) <= 1:
                    continue
                sub_component_id = f"{component_id}::part_{part_idx}"
                for i in range(0, len(chunk_nodes) - 1):
                    anchor_name = chunk_nodes[i]
                    tails = chunk_nodes[i + 1 :]
                    for s in range(0, len(tails), rolling_window):
                        candidate_names = _filter_candidates(
                            anchor_name, tails[s : s + rolling_window]
                        )
                        if not candidate_names:
                            continue
                        group_count += 1
                        tasks.append(
                            run_one_anchor(
                                sub_component_id,
                                anchor_name,
                                candidate_names,
                                phase=phase,
                                collect_unresolved=collect_unresolved,
                            )
                        )

            # Layer-2: bridge representatives across chunks for cross-chunk merges.
            if len(chunks) > 1:
                bridge_nodes: list[str] = []
                bridge_k = max(1, BRIDGE_NODES_PER_CHUNK)
                for chunk_nodes in chunks:
                    ranked = sorted(
                        chunk_nodes, key=lambda n: (-entities[n].degree, len(n), n)
                    )
                    bridge_nodes.extend(ranked[:bridge_k])
                bridge_nodes = sorted(dict.fromkeys(bridge_nodes))
                if len(bridge_nodes) > 1:
                    bridge_component_id = f"{component_id}::bridge"
                    for i in range(0, len(bridge_nodes) - 1):
                        anchor_name = bridge_nodes[i]
                        tails = bridge_nodes[i + 1 :]
                        for s in range(0, len(tails), rolling_window):
                            candidate_names = _filter_candidates(
                                anchor_name, tails[s : s + rolling_window]
                            )
                            if not candidate_names:
                                continue
                            group_count += 1
                            tasks.append(
                                run_one_anchor(
                                    bridge_component_id,
                                    anchor_name,
                                    candidate_names,
                                    phase=phase,
                                    collect_unresolved=collect_unresolved,
                                )
                            )
        return tasks, group_count

    llm_group_count = 0
    tasks, first_pass_group_count = build_llm_tasks(
        connected_subgraphs, phase="pass1", collect_unresolved=True
    )
    llm_group_count += first_pass_group_count

    if tasks:
        logger.info("   Launch LLM tasks: %d groups (max_async=%d)", len(tasks), LLM_MAX_ASYNC)
        _progress.update(done=0, total=len(tasks), phase="pass1")
        await asyncio.gather(*tasks)

    second_pass_node_count = 0
    second_pass_group_count = 0
    if first_pass_unresolved_nodes:
        second_pass_nodes = sorted(first_pass_unresolved_nodes)
        second_pass_node_count = len(second_pass_nodes)
        if second_pass_node_count > 0:
            unresolved_set = set(second_pass_nodes)
            # Keep full component context for unresolved nodes in pass2.
            # Do not exclude already-merged nodes; they may provide critical bridge evidence.
            second_components = [
                comp
                for comp in connected_subgraphs
                if any(n in unresolved_set for n in comp["nodes"])
            ]
            tasks2, second_pass_group_count = build_llm_tasks(
                second_components,
                phase="pass2",
                collect_unresolved=False,
                pass2_unresolved_nodes=unresolved_set,
            )
            llm_group_count += second_pass_group_count
            if tasks2:
                logger.info(
                    "   Launch second-pass LLM tasks: %d groups (nodes=%d)",
                    len(tasks2),
                    second_pass_node_count,
                )
                _progress.update(done=0, total=len(tasks2), phase="pass2")
                await asyncio.gather(*tasks2)

    logger.info(
        "   llm_merge=%d, llm_reject=%d, llm_groups=%d (pass1=%d, pass2=%d)",
        len(llm_merge_pairs),
        len(llm_reject_pairs),
        llm_group_count,
        first_pass_group_count,
        second_pass_group_count,
    )

    logger.info("🧩 [5/6] Build merge clusters and alias map")
    uf = UnionFind(list(entities.keys()))
    for a, b in llm_merge_pairs:
        uf.union(a, b)

    clusters: dict[str, list[str]] = defaultdict(list)
    for n in entities:
        clusters[uf.find(n)].append(n)
    merged_clusters = [sorted(v) for v in clusters.values() if len(v) > 1]
    merged_clusters.sort(key=lambda x: (-len(x), x[0]))

    alias_map: dict[str, str] = {}
    cluster_records: list[dict[str, Any]] = []
    merged_entity_id_by_canonical: dict[str, str] = {}
    for cluster in merged_clusters:
        member_entity_ids = sorted(
            dict.fromkeys(
                str(entities[n].entity_id).strip()
                for n in cluster
                if str(entities[n].entity_id).strip()
            )
        )
        merged_entity_id_seed = "||".join(member_entity_ids)
        merged_entity_id = compute_mdhash_id(
            merged_entity_id_seed or "|".join(cluster), prefix="mrg-ent-"
        )
        llm_canonical_candidates: list[tuple[int, int, str]] = []
        cluster_set = set(cluster)
        cluster_norm_to_names: dict[str, list[str]] = defaultdict(list)
        for cn in cluster:
            cluster_norm_to_names[normalize_name(cn)].append(cn)
        for rec in llm_group_descriptions:
            overlap = len(cluster_set.intersection(rec["members"]))
            if overlap >= 2:
                category = str(rec.get("merged_category", "") or "").strip()
                if not category:
                    continue
                if category in cluster_set:
                    llm_canonical_candidates.append((overlap, len(category), category))
                else:
                    norm_matches = cluster_norm_to_names.get(normalize_name(category), [])
                    if len(norm_matches) == 1:
                        llm_canonical_candidates.append((overlap, len(norm_matches[0]), norm_matches[0]))
        if llm_canonical_candidates:
            llm_canonical_candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
            canonical = llm_canonical_candidates[0][2]
        else:
            # Fallback only when LLM does not provide a usable in-cluster label.
            canonical = choose_canonical(cluster, entities)
        merged_desc_candidates: list[tuple[int, int, str]] = []
        for rec in llm_group_descriptions:
            overlap = len(cluster_set.intersection(rec["members"]))
            if overlap >= 2:
                text = str(rec.get("merged_description", "") or "").strip()
                if text:
                    merged_desc_candidates.append((overlap, len(text), text))
        if merged_desc_candidates:
            merged_desc_candidates.sort(key=lambda x: (-x[0], -x[1]))
            cluster_merged_description = merged_desc_candidates[0][2]
        else:
            cluster_merged_description = (
                (entities[canonical].description or "").replace("\n", " ").strip()[:MERGED_DESC_MAX_CHARS]
            )
        for n in cluster:
            if n != canonical:
                alias_map[n] = canonical
        merged_entity_id_by_canonical[canonical] = merged_entity_id
        cluster_chunk_ids = sorted(
            {
                cid
                for n in cluster
                for cid in entities[n].chunk_ids
                if cid
            }
        )
        cluster_doc_ids = sorted(
            {
                did
                for n in cluster
                for did in entities[n].doc_ids
                if did
            }
        )
        for cid in cluster_chunk_ids:
            did = chunk_to_doc.get(cid, "")
            if did:
                cluster_doc_ids.append(did)
        cluster_doc_ids = sorted(dict.fromkeys(cluster_doc_ids))
        cluster_records.append(
            {
                "canonical": canonical,
                "canonical_entity_id": entities[canonical].entity_id,
                "merged_entity_id": merged_entity_id,
                "members": cluster,
                "member_entity_ids": member_entity_ids,
                "chunk_ids": cluster_chunk_ids,
                "doc_ids": cluster_doc_ids,
                "size": len(cluster),
                "merged_description": cluster_merged_description,
            }
        )

    # Build final traceability index for both merged and unmerged entities.
    final_groups: dict[str, list[str]] = defaultdict(list)
    for n in entities.keys():
        final_groups[alias_map.get(n, n)].append(n)

    entity_traceability_records: list[dict[str, Any]] = []
    citation_index: dict[str, dict[str, str]] = {}
    for canonical in sorted(final_groups.keys()):
        members = sorted(dict.fromkeys(final_groups[canonical]))
        member_entity_ids = sorted(
            dict.fromkeys(
                str(entities[m].entity_id).strip()
                for m in members
                if str(entities[m].entity_id).strip()
            )
        )
        source_chunk_ids = sorted(
            dict.fromkeys(
                cid
                for m in members
                for cid in (entities[m].chunk_ids or [])
                if str(cid).strip()
            )
        )
        source_doc_ids: set[str] = {
            str(did).strip()
            for m in members
            for did in (entities[m].doc_ids or [])
            if str(did).strip()
        }
        citation_ids: list[str] = []
        for cid in source_chunk_ids:
            did = chunk_to_doc.get(cid, "").strip()
            if did:
                source_doc_ids.add(did)
            citation_id = _build_citation_id(cid, did)
            citation_ids.append(citation_id)
            citation_index[citation_id] = {
                "chunk_id": cid,
                "doc_id": did,
                "file_path": chunk_to_file.get(cid, ""),
            }

        final_entity_id = merged_entity_id_by_canonical.get(
            canonical, str(entities[canonical].entity_id).strip()
        )
        entity_traceability_records.append(
            {
                "final_entity_id": final_entity_id,
                "entity_trace_id": compute_mdhash_id(final_entity_id, prefix="trace-ent-"),
                "canonical_name": canonical,
                "is_merged": len(members) > 1,
                "member_names": members,
                "member_entity_ids": member_entity_ids,
                "source_chunk_ids": source_chunk_ids,
                "source_doc_ids": sorted(source_doc_ids),
                "citation_ids": sorted(dict.fromkeys(citation_ids)),
            }
        )

    logger.info(
        "   merged_clusters=%d, alias_entities=%d",
        len(merged_clusters),
        len(alias_map),
    )

    logger.info("💾 [6/6] Save outputs")
    pair_records = [asdict(p) for p in pair_map.values()]
    summary = {
        "total_entities": len(entities),
        "stage1_candidate_pairs": len(pair_records),
        "embedding_reject_pairs": len(reject_auto),
        "llm_pending_pairs": len(llm_pending),
        "llm_merge_pairs": len(llm_merge_pairs),
        "llm_reject_pairs": len(llm_reject_pairs),
        "llm_group_count": llm_group_count,
        "llm_pass1_group_count": first_pass_group_count,
        "llm_pass2_group_count": second_pass_group_count,
        "llm_pass2_node_count": second_pass_node_count,
        "merged_cluster_count": len(merged_clusters),
        "alias_entity_count": len(alias_map),
        "traceable_final_entities": len(entity_traceability_records),
        "citation_index_count": len(citation_index),
        "config": {
            "embed_low_threshold": EMBED_LOW_THRESHOLD,
            "type_recall_top_k": TYPE_RECALL_TOP_K,
            "llm_temperature": LLM_TEMPERATURE,
            "llm_group_size": MAX_LLM_CANDIDATES_PER_ANCHOR,
            "llm_component_rolling_window": rolling_window,
            "max_component_nodes_for_llm": MAX_COMPONENT_NODES_FOR_LLM,
            "bridge_nodes_per_chunk": BRIDGE_NODES_PER_CHUNK,
            "llm_desc_max_chars": LLM_DESC_MAX_CHARS,
            "merged_desc_max_chars": MERGED_DESC_MAX_CHARS,
            "merged_desc_prompt_max_chars": MERGED_DESC_PROMPT_MAX_CHARS,
            "merged_desc_truncate_buffer": MERGED_DESC_TRUNCATE_BUFFER,
            "allowed_entity_type_count": len(ALLOWED_ENTITY_TYPES),
            "filtered_invalid_type_entities": filtered_invalid_type,
            "graph_edge_threshold": EMBED_LOW_THRESHOLD,
            "graph_threshold_unified_with_embed_low": True,
            "prune_isolated_nodes_after_merge": PRUNE_ISOLATED_NODES_AFTER_MERGE,
        },
        "connected_subgraph_count": len(connected_subgraphs),
    }

    (out_dir / "stage_pairs_scored.json").write_text(
        json.dumps(pair_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "llm_decisions.json").write_text(
        json.dumps(llm_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "merge_clusters.json").write_text(
        json.dumps(cluster_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "connected_subgraphs.json").write_text(
        json.dumps(connected_subgraphs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "alias_map.json").write_text(
        json.dumps(alias_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "node_component_map.json").write_text(
        json.dumps(node_component_id, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "entity_traceability_map.json").write_text(
        json.dumps(entity_traceability_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "citation_index.json").write_text(
        json.dumps(citation_index, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    logger.info("Summary:\n%s", json.dumps(summary, ensure_ascii=False, indent=2))
    logger.info(
        "Done. Merge stage only exports clusters/alias map; graph mutation happens in rebuild stage."
    )


def _load_alias_map_and_cluster_desc(
    output_dir: Path,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    alias_map_path = output_dir / "alias_map.json"
    merge_clusters_path = output_dir / "merge_clusters.json"
    if not alias_map_path.exists():
        raise FileNotFoundError(f"alias_map not found: {alias_map_path}")
    alias_map = json.loads(alias_map_path.read_text(encoding="utf-8"))
    cluster_desc_map: dict[str, str] = {}
    canonical_entity_id_map: dict[str, str] = {}
    if merge_clusters_path.exists():
        cluster_records = json.loads(merge_clusters_path.read_text(encoding="utf-8"))
        for rec in cluster_records:
            canonical = str(rec.get("canonical", "")).strip()
            merged_description = str(rec.get("merged_description", "")).strip()
            if canonical and merged_description:
                cluster_desc_map[canonical] = merged_description
            merged_entity_id = str(rec.get("merged_entity_id", "")).strip()
            if canonical and merged_entity_id:
                canonical_entity_id_map[canonical] = merged_entity_id
    return alias_map, cluster_desc_map, canonical_entity_id_map


def _compute_kg_metrics(graph: nx.Graph) -> dict[str, float | int]:
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    density = float(nx.density(graph)) if node_count > 1 else 0.0
    avg_degree = (
        float(sum(dict(graph.degree()).values()) / node_count)
        if node_count > 0
        else 0.0
    )
    if node_count == 0:
        lcc_nodes = 0
    else:
        # 统一按无向连通性度量，避免有向图下指标定义不一致。
        undirected = graph.to_undirected(as_view=True) if graph.is_directed() else graph
        lcc_nodes = max((len(c) for c in nx.connected_components(undirected)), default=0)
    lcc_ratio = float(lcc_nodes / node_count) if node_count > 0 else 0.0
    return {
        "graph_density": density,
        "average_degree": avg_degree,
        "largest_connected_component": int(lcc_nodes),
        "largest_connected_component_ratio": lcc_ratio,
        "node_count": int(node_count),
        "edge_count": int(edge_count),
    }


def _compare_kg_metrics(
    before: dict[str, float | int], after: dict[str, float | int]
) -> dict[str, Any]:
    metric_keys = [
        "graph_density",
        "average_degree",
        "largest_connected_component",
    ]
    compare: dict[str, Any] = {}
    for key in metric_keys:
        b = float(before.get(key, 0.0) or 0.0)
        a = float(after.get(key, 0.0) or 0.0)
        delta = a - b
        compare[key] = {
            "before": b,
            "after": a,
            "delta": delta,
            "delta_ratio": (delta / b) if b != 0 else None,
        }
    return {
        "before": before,
        "after": after,
        "comparison": compare,
    }


def rebuild_graph_with_alias(
    graph: nx.Graph,
    alias_map: dict[str, str],
    cluster_desc_map: dict[str, str],
    canonical_entity_id_map: dict[str, str],
) -> nx.Graph:
    new_graph = graph.__class__()
    new_graph.graph.update(dict(graph.graph))
    is_directed_graph = graph.is_directed()
    node_agg: dict[str, dict[str, Any]] = {}
    for old_name, data in graph.nodes(data=True):
        src_name = str(old_name)
        canonical = str(alias_map.get(src_name, src_name))
        agg = node_agg.setdefault(
            canonical,
            {
                "entity_ids": [],
                "entity_types": [],
                "descriptions": [],
                "source_ids": [],
                "file_paths": [],
                "created_ats": [],
                "truncates": [],
            },
        )
        old_entity_id = str(data.get("entity_id", src_name) or src_name).strip()
        if old_entity_id:
            agg["entity_ids"].append(old_entity_id)
        et = str(data.get("entity_type", "UNKNOWN") or "UNKNOWN")
        if et:
            agg["entity_types"].append(et)
        desc = str(data.get("description", "") or "").strip()
        if desc:
            agg["descriptions"].append(desc)
        agg["source_ids"].extend(_split_graph_field(data.get("source_id", "")))
        agg["file_paths"].extend(_split_graph_field(data.get("file_path", "")))
        created = str(data.get("created_at", "") or "").strip()
        if created:
            agg["created_ats"].append(created)
        truncate = str(data.get("truncate", "") or "").strip()
        if truncate:
            agg["truncates"].append(truncate)

    for canonical, agg in node_agg.items():
        entity_type = "UNKNOWN"
        if agg["entity_types"]:
            type_count = defaultdict(int)
            for t in agg["entity_types"]:
                type_count[t] += 1
            entity_type = sorted(type_count.items(), key=lambda x: (-x[1], x[0]))[0][0]
        merged_desc = cluster_desc_map.get(canonical, "").strip()
        if not merged_desc:
            if agg["descriptions"]:
                merged_desc = sorted(
                    dict.fromkeys(agg["descriptions"]), key=lambda x: (-len(x), x)
                )[0]
        fallback_entity_id = canonical
        if agg["entity_ids"]:
            fallback_entity_id = sorted(
                dict.fromkeys(agg["entity_ids"]), key=lambda x: (len(x), x)
            )[0]
        node_data = {
            # Canonical name is node key; entity_id is the stable unique identifier.
            "entity_id": canonical_entity_id_map.get(canonical, fallback_entity_id),
            "entity_type": entity_type,
            "description": merged_desc,
            "source_id": _join_graph_field(agg["source_ids"]),
            "file_path": _join_graph_field(agg["file_paths"]),
            "created_at": sorted(agg["created_ats"])[0] if agg["created_ats"] else "",
            "truncate": _join_graph_field(agg["truncates"]),
        }
        new_graph.add_node(canonical, **node_data)

    edge_agg: dict[tuple[str, str], dict[str, Any]] = {}
    for u, v, data in graph.edges(data=True):
        su = str(u)
        sv = str(v)
        cu = str(alias_map.get(su, su))
        cv = str(alias_map.get(sv, sv))
        # Drop self-loop after alias remapping for cleaner KG retrieval.
        if cu == cv:
            continue
        if is_directed_graph:
            a, b = cu, cv
        else:
            a, b = sorted((cu, cv))
        agg = edge_agg.setdefault(
            (a, b),
            {
                "weight": 0.0,
                "descriptions": [],
                "keywords": [],
                "source_ids": [],
                "file_paths": [],
                "created_ats": [],
                "truncates": [],
            },
        )
        try:
            agg["weight"] += float(data.get("weight", 1.0) or 1.0)
        except Exception:
            agg["weight"] += 1.0
        desc = str(data.get("description", "") or "").strip()
        if desc:
            agg["descriptions"].append(desc)
        kws = str(data.get("keywords", "") or "").strip()
        if kws:
            agg["keywords"].extend(_split_graph_field(kws))
        agg["source_ids"].extend(_split_graph_field(data.get("source_id", "")))
        agg["file_paths"].extend(_split_graph_field(data.get("file_path", "")))
        created = str(data.get("created_at", "") or "").strip()
        if created:
            agg["created_ats"].append(created)
        truncate = str(data.get("truncate", "") or "").strip()
        if truncate:
            agg["truncates"].append(truncate)

    for (a, b), agg in edge_agg.items():
        edge_data = {
            "weight": float(agg["weight"]),
            "description": _join_graph_field_ordered(agg["descriptions"]),
            "keywords": _join_graph_field(agg["keywords"]),
            "source_id": _join_graph_field(agg["source_ids"]),
            "file_path": _join_graph_field(agg["file_paths"]),
            "created_at": sorted(agg["created_ats"])[0] if agg["created_ats"] else "",
            "truncate": _join_graph_field(agg["truncates"]),
        }
        new_graph.add_edge(a, b, **edge_data)
    return new_graph


def _encode_vector(vector: np.ndarray) -> str:
    """Per-record compressed vector: float16 + zlib + base64."""
    vector_f16 = vector.astype(np.float16)
    compressed = zlib.compress(vector_f16.tobytes())
    return base64.b64encode(compressed).decode("utf-8")


def _encode_matrix(vectors: np.ndarray) -> str:
    """Bulk matrix for NanoVectorDB: raw float32 base64 (no zlib)."""
    return base64.b64encode(vectors.astype(np.float32).tobytes()).decode("utf-8")


def _write_vdb_json(
    path: Path,
    rows: list[dict[str, Any]],
    vectors: np.ndarray,
    embedding_dim: int,
) -> None:
    """Write a NanoVectorDB-compatible JSON file with both per-record vectors and bulk matrix."""
    mat = vectors.astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    normalized = mat / norms
    payload = {
        "embedding_dim": embedding_dim,
        "data": rows,
        "matrix": _encode_matrix(normalized),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


async def rebuild_vector_dbs_from_graph(
    graph: nx.Graph,
    working_dir: Path,
    embedding_func: Any | None = None,
) -> dict[str, int]:
    embed = embedding_func if embedding_func is not None else embedding_texts

    # --- Entities ---
    entity_rows: list[dict[str, Any]] = []
    entity_texts: list[str] = []
    for n, data in graph.nodes(data=True):
        name = str(n)
        desc = str(data.get("description", "") or "").strip()
        entity_rows.append(
            {
                "__id__": compute_mdhash_id(name, prefix="ent-"),
                "__created_at__": _safe_int(data.get("created_at", 0) or 0, 0),
                "entity_name": name,
                "content": f"{name}\n{desc}",
                "source_id": str(data.get("source_id", "") or ""),
                "file_path": str(data.get("file_path", "") or ""),
            }
        )
        entity_texts.append(f"{name}\n{desc}")
    entity_vectors = await embed(entity_texts) if entity_texts else np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    for i, row in enumerate(entity_rows):
        row["vector"] = _encode_vector(np.asarray(entity_vectors[i], dtype=np.float32))
    dim = int(entity_vectors.shape[1] if entity_vectors.size else EMBEDDING_DIM)
    _write_vdb_json(working_dir / "vdb_entities.json", entity_rows, entity_vectors, dim)

    # --- Relations (deduplicate by (src, tgt) key) ---
    is_directed = graph.is_directed()
    relation_dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for u, v, data in graph.edges(data=True):
        if is_directed:
            src, tgt = str(u), str(v)
        else:
            src, tgt = sorted((str(u), str(v)))
        key = (src, tgt)
        if key not in relation_dedup:
            desc = str(data.get("description", "") or "").strip()
            kws = str(data.get("keywords", "") or "").strip()
            content = f"{kws}\t{src}\n{tgt}\n{desc}"
            relation_dedup[key] = {
                "__id__": compute_mdhash_id(f"{src}||{tgt}", prefix="rel-"),
                "__created_at__": _safe_int(data.get("created_at", 0) or 0, 0),
                "src_id": src,
                "tgt_id": tgt,
                "source_id": str(data.get("source_id", "") or ""),
                "content": content,
                "file_path": str(data.get("file_path", "") or ""),
            }
    relation_rows: list[dict[str, Any]] = list(relation_dedup.values())
    relation_texts: list[str] = [row["content"] for row in relation_rows]
    relation_vectors = await embed(relation_texts) if relation_texts else np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    for i, row in enumerate(relation_rows):
        row["vector"] = _encode_vector(np.asarray(relation_vectors[i], dtype=np.float32))
    dim = int(relation_vectors.shape[1] if relation_vectors.size else EMBEDDING_DIM)
    _write_vdb_json(working_dir / "vdb_relationships.json", relation_rows, relation_vectors, dim)

    # --- Chunks (re-embed existing vdb_chunks.json with new embedding model) ---
    chunk_count = 0
    vdb_chunks_path = working_dir / "vdb_chunks.json"
    if vdb_chunks_path.exists():
        try:
            vdb_chunks_obj = json.loads(vdb_chunks_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Failed to read vdb_chunks.json: %s", str(e))
            vdb_chunks_obj = None

        if vdb_chunks_obj and isinstance(vdb_chunks_obj.get("data"), list):
            chunk_rows: list[dict[str, Any]] = []
            chunk_texts: list[str] = []
            for rec in vdb_chunks_obj["data"]:
                content = str(rec.get("content", "") or "").strip()
                if not content:
                    continue
                row = {
                    "__id__": str(rec.get("__id__", "")),
                    "__created_at__": _safe_int(rec.get("__created_at__", 0), 0),
                    "content": content,
                    "full_doc_id": str(rec.get("full_doc_id", "") or ""),
                    "file_path": str(rec.get("file_path", "") or ""),
                    "chunk_level": str(rec.get("chunk_level", "") or ""),
                    "parent_kg_chunk_id": str(rec.get("parent_kg_chunk_id", "") or ""),
                }
                chunk_rows.append(row)
                chunk_texts.append(content)

            if chunk_texts:
                logger.info("   Re-embedding %d chunks from vdb_chunks.json ...", len(chunk_texts))
                chunk_vectors = await embed(chunk_texts)
                for i, row in enumerate(chunk_rows):
                    row["vector"] = _encode_vector(np.asarray(chunk_vectors[i], dtype=np.float32))
                dim = int(chunk_vectors.shape[1] if chunk_vectors.size else EMBEDDING_DIM)
                _write_vdb_json(vdb_chunks_path, chunk_rows, chunk_vectors, dim)
                chunk_count = len(chunk_rows)
                logger.info("   vdb_chunks.json rebuilt: %d chunks", chunk_count)
    else:
        logger.info("   vdb_chunks.json not found, skipping chunk re-embedding")

    return {
        "entity_vectors": len(entity_rows),
        "relation_vectors": len(relation_rows),
        "chunk_vectors": chunk_count,
    }


def update_doc_kv_indices_by_alias(
    working_dir: Path, alias_map: dict[str, str], *, is_directed: bool = False
) -> dict[str, int]:
    updated: dict[str, int] = {
        "full_entities_docs": 0,
        "full_relations_docs": 0,
        "entity_chunks_merged": 0,
        "entity_chunks_removed": 0,
        "relation_chunks_merged": 0,
        "relation_chunks_removed": 0,
        "relation_chunks_self_loop_dropped": 0,
    }

    # --- kv_store_full_entities ---
    full_entities_path = working_dir / "kv_store_full_entities.json"
    if full_entities_path.exists():
        obj = json.loads(full_entities_path.read_text(encoding="utf-8"))
        for _, doc in obj.items():
            names = [str(x) for x in (doc.get("entity_names", []) or [])]
            doc["entity_names"] = sorted(
                dict.fromkeys(alias_map.get(n, n) for n in names)
            )
            updated["full_entities_docs"] += 1
        full_entities_path.write_text(
            json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # --- kv_store_full_relations ---
    full_rel_path = working_dir / "kv_store_full_relations.json"
    if full_rel_path.exists():
        obj = json.loads(full_rel_path.read_text(encoding="utf-8"))
        for _, doc in obj.items():
            pairs = doc.get("relation_pairs", []) or []
            normalized_pairs = []
            for p in pairs:
                if not isinstance(p, list) or len(p) != 2:
                    continue
                a = alias_map.get(str(p[0]), str(p[0]))
                b = alias_map.get(str(p[1]), str(p[1]))
                if a == b:
                    continue
                if is_directed:
                    normalized_pairs.append([a, b])
                else:
                    normalized_pairs.append(sorted([a, b]))
            doc["relation_pairs"] = [list(x) for x in sorted({tuple(p) for p in normalized_pairs})]
            updated["full_relations_docs"] += 1
        full_rel_path.write_text(
            json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # --- kv_store_entity_chunks ---
    entity_chunks_path = working_dir / "kv_store_entity_chunks.json"
    if entity_chunks_path.exists():
        obj = json.loads(entity_chunks_path.read_text(encoding="utf-8"))
        merged: dict[str, dict[str, Any]] = {}
        for old_key, record in obj.items():
            canonical = alias_map.get(old_key, old_key)
            chunk_ids = record.get("chunk_ids", []) or []
            create_time = record.get("create_time", 0) or 0
            update_time = record.get("update_time", 0) or 0
            if canonical in merged:
                existing = merged[canonical]
                existing["chunk_ids"] = _dedup_keep_order(
                    existing["chunk_ids"] + chunk_ids
                )
                existing["count"] = len(existing["chunk_ids"])
                existing["create_time"] = min(existing["create_time"], create_time)
                existing["update_time"] = max(existing["update_time"], update_time)
                updated["entity_chunks_merged"] += 1
            else:
                merged[canonical] = {
                    "chunk_ids": _dedup_keep_order(chunk_ids),
                    "count": len(_dedup_keep_order(chunk_ids)),
                    "create_time": create_time,
                    "update_time": update_time,
                    "_id": canonical,
                }
            if old_key != canonical:
                updated["entity_chunks_removed"] += 1
        entity_chunks_path.write_text(
            json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(
            "   entity_chunks: merged=%d alias entries, removed=%d old keys, final=%d",
            updated["entity_chunks_merged"],
            updated["entity_chunks_removed"],
            len(merged),
        )

    # --- kv_store_relation_chunks ---
    relation_chunks_path = working_dir / "kv_store_relation_chunks.json"
    if relation_chunks_path.exists():
        obj = json.loads(relation_chunks_path.read_text(encoding="utf-8"))
        merged_rel: dict[str, dict[str, Any]] = {}
        sep = GRAPH_FIELD_SEP
        for old_key, record in obj.items():
            parts = old_key.split(sep)
            if len(parts) != 2:
                merged_rel[old_key] = record
                continue
            a_canonical = alias_map.get(parts[0], parts[0])
            b_canonical = alias_map.get(parts[1], parts[1])
            if a_canonical == b_canonical:
                updated["relation_chunks_self_loop_dropped"] += 1
                continue
            if is_directed:
                new_key = f"{a_canonical}{sep}{b_canonical}"
            else:
                new_key = sep.join(sorted((a_canonical, b_canonical)))
            chunk_ids = record.get("chunk_ids", []) or []
            create_time = record.get("create_time", 0) or 0
            update_time = record.get("update_time", 0) or 0
            if new_key in merged_rel:
                existing = merged_rel[new_key]
                existing["chunk_ids"] = _dedup_keep_order(
                    existing["chunk_ids"] + chunk_ids
                )
                existing["count"] = len(existing["chunk_ids"])
                existing["create_time"] = min(existing["create_time"], create_time)
                existing["update_time"] = max(existing["update_time"], update_time)
                updated["relation_chunks_merged"] += 1
            else:
                merged_rel[new_key] = {
                    "chunk_ids": _dedup_keep_order(chunk_ids),
                    "count": len(_dedup_keep_order(chunk_ids)),
                    "create_time": create_time,
                    "update_time": update_time,
                    "_id": new_key,
                }
            if old_key != new_key:
                updated["relation_chunks_removed"] += 1
        relation_chunks_path.write_text(
            json.dumps(merged_rel, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(
            "   relation_chunks: merged=%d, removed=%d old keys, self_loop_dropped=%d, final=%d",
            updated["relation_chunks_merged"],
            updated["relation_chunks_removed"],
            updated["relation_chunks_self_loop_dropped"],
            len(merged_rel),
        )

    return updated


async def rebuild_workdir_from_merge_outputs(
    working_dir: str | Path,
    output_dir: str | Path,
    embedding_func: Any | None = None,
    graph_path: str | Path | None = None,
) -> dict[str, Any]:
    work = Path(working_dir)
    out = Path(output_dir)
    graph_path = Path(graph_path) if graph_path else work / "graph_chunk_entity_relation.graphml"
    if not graph_path.exists():
        raise FileNotFoundError(f"graphml not found: {graph_path}")
    alias_map, cluster_desc_map, canonical_entity_id_map = _load_alias_map_and_cluster_desc(
        out
    )
    graph = nx.read_graphml(graph_path)
    before_metrics = _compute_kg_metrics(graph)
    rebuilt = rebuild_graph_with_alias(
        graph, alias_map, cluster_desc_map, canonical_entity_id_map
    )
    prune_stats = {
        "enabled": PRUNE_ISOLATED_NODES_AFTER_MERGE,
        "removed_nodes": 0,
        "nodes_before_prune": rebuilt.number_of_nodes(),
        "nodes_after_prune": rebuilt.number_of_nodes(),
    }
    if PRUNE_ISOLATED_NODES_AFTER_MERGE:
        isolated_nodes = list(nx.isolates(rebuilt))
        prune_stats["removed_nodes"] = len(isolated_nodes)
        if isolated_nodes:
            rebuilt.remove_nodes_from(isolated_nodes)
        prune_stats["nodes_after_prune"] = rebuilt.number_of_nodes()
    after_metrics = _compute_kg_metrics(rebuilt)
    kg_change_evaluation = _compare_kg_metrics(before_metrics, after_metrics)

    nx.write_graphml(rebuilt, graph_path)
    vdb_stats = await rebuild_vector_dbs_from_graph(
        rebuilt, working_dir=work, embedding_func=embedding_func
    )
    kv_stats = update_doc_kv_indices_by_alias(
        work, alias_map, is_directed=rebuilt.is_directed()
    )
    summary = {
        "working_dir": str(work),
        "graph_nodes_before": graph.number_of_nodes(),
        "graph_edges_before": graph.number_of_edges(),
        "graph_nodes_after": rebuilt.number_of_nodes(),
        "graph_edges_after": rebuilt.number_of_edges(),
        "alias_map_size": len(alias_map),
        "cluster_description_size": len(cluster_desc_map),
        "isolated_prune": prune_stats,
        "kg_change_evaluation": kg_change_evaluation,
        "vdb_stats": vdb_stats,
        "kv_stats": kv_stats,
    }
    (out / "kg_change_evaluation.json").write_text(
        json.dumps(kg_change_evaluation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "rebuild_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Math LightRAG entity merge pipeline")
    parser.add_argument(
        "--mode",
        default=os.getenv("MERGE_PIPELINE_MODE", "merge_only"),
        choices=["merge_only", "rebuild_only", "merge_rebuild"],
        help="merge_only: run merge pipeline; rebuild_only: apply alias_map to graph/vdb; merge_rebuild: run both",
    )
    parser.add_argument(
        "--working-dir",
        default=WORKING_DIR,
        help="LightRAG working dir containing graph and vector DB files",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Merge output directory containing alias_map and clusters",
    )
    parser.add_argument(
        "--prune-isolated-nodes-after-merge",
        dest="prune_isolated_nodes_after_merge",
        action="store_true",
        help="In rebuild stage, remove isolated nodes (degree==0) after alias merge",
    )
    parser.add_argument(
        "--no-prune-isolated-nodes-after-merge",
        dest="prune_isolated_nodes_after_merge",
        action="store_false",
        help="Disable isolated-node pruning in rebuild stage",
    )
    parser.set_defaults(prune_isolated_nodes_after_merge=PRUNE_ISOLATED_NODES_AFTER_MERGE)
    args = parser.parse_args()

    WORKING_DIR = args.working_dir
    GRAPH_PATH = os.getenv(
        "GRAPH_PATH", f"{WORKING_DIR}/graph_chunk_entity_relation.graphml"
    )
    OUTPUT_DIR = args.output_dir or f"{WORKING_DIR}/merge_outputs"
    PRUNE_ISOLATED_NODES_AFTER_MERGE = args.prune_isolated_nodes_after_merge

    async def _run() -> None:
        if args.mode in ("merge_only", "merge_rebuild"):
            await main(
                working_dir=WORKING_DIR,
                output_dir=OUTPUT_DIR,
                graph_path=GRAPH_PATH,
            )
        if args.mode in ("rebuild_only", "merge_rebuild"):
            summary = await rebuild_workdir_from_merge_outputs(
                working_dir=WORKING_DIR,
                output_dir=OUTPUT_DIR,
                graph_path=GRAPH_PATH,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))

    asyncio.run(_run())
