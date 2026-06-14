import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_scalar(raw: str) -> Any:
    text = raw.strip()
    low = text.lower()
    if low in {"true", "false"}:
        return low == "true"
    if low in {"null", "none"}:
        return None
    try:
        if text.startswith("{") or text.startswith("["):
            return json.loads(text)
    except Exception:
        pass
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return text


def set_by_path(data: Dict[str, Any], path: str, value: Any) -> None:
    keys = [k for k in path.split(".") if k]
    if not keys:
        return
    cur: Dict[str, Any] = data
    for key in keys[:-1]:
        if key not in cur or not isinstance(cur[key], dict):
            cur[key] = {}
        cur = cur[key]
    cur[keys[-1]] = value


def parse_override_items(items: List[str]) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"无效 --set 参数: {item}，格式应为 key=value")
        key, raw = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"无效 --set 参数: {item}，key 不能为空")
        overrides[key] = parse_scalar(raw)
    return overrides


def add_tuning_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--set", action="append", default=[], help="通用覆盖: db.xxx=..., model.xxx=..., component.xxx=...")
    parser.add_argument("--print-effective-config", action="store_true", help="打印覆盖后的有效配置")
    parser.add_argument("--segment-model", type=str, default=None)
    parser.add_argument("--segment-url", type=str, default=None)
    parser.add_argument("--embedding-model", type=str, default=None)
    parser.add_argument("--embedding-url", type=str, default=None)
    parser.add_argument("--reranker-model", type=str, default=None)
    parser.add_argument("--reranker-url", type=str, default=None)
    parser.add_argument("--reranker-api-key", type=str, default=None)
    parser.add_argument("--reranker-backend", type=str, default=None)
    parser.add_argument("--reranker-tokenizer", type=str, default=None)
    parser.add_argument("--llm-model", type=str, default=None)
    parser.add_argument("--llm-url", type=str, default=None)
    parser.add_argument("--llm-api-key", type=str, default=None)
    parser.add_argument("--fulltext-topn", type=int, default=None)
    parser.add_argument("--embedding-topn", type=int, default=None)
    parser.add_argument("--embedding-score-threshold", type=float, default=None)
    parser.add_argument("--rrf-k", type=int, default=None)
    parser.add_argument("--coarse-topn", type=int, default=None)
    parser.add_argument("--reranker-topn", type=int, default=None)
    parser.add_argument("--reranker-score-threshold", type=float, default=None)
    parser.add_argument("--small2big-prev", type=int, default=None)
    parser.add_argument("--small2big-next", type=int, default=None)
    return parser


def build_overrides_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    overrides = parse_override_items(getattr(args, "set", []) or [])
    mapping = {
        "segment_model": "model.segment.model",
        "segment_url": "model.segment.url",
        "embedding_model": "model.embedding.model",
        "embedding_url": "model.embedding.url",
        "reranker_model": "model.reranker.model",
        "reranker_url": "model.reranker.url",
        "reranker_api_key": "model.reranker.api_key",
        "reranker_backend": "model.reranker.backend",
        "reranker_tokenizer": "model.reranker.tokenizer",
        "llm_model": "model.llm.model",
        "llm_url": "model.llm.url",
        "llm_api_key": "model.llm.api_key",
        "fulltext_topn": "component.retrieval.hybrid.fulltext.top_n",
        "embedding_topn": "component.retrieval.hybrid.embedding.top_n",
        "embedding_score_threshold": "component.retrieval.hybrid.embedding.score_threshold",
        "rrf_k": "component.retrieval.hybrid.coarse.rrf_k",
        "coarse_topn": "component.retrieval.hybrid.coarse.top_n",
        "reranker_topn": "component.retrieval.hybrid.reranker.top_n",
        "reranker_score_threshold": "component.retrieval.hybrid.reranker.score_threshold",
        "small2big_prev": "component.pipeline.small2big.prev_chunk_num",
        "small2big_next": "component.pipeline.small2big.next_chunk_num",
    }
    for attr, key in mapping.items():
        value = getattr(args, attr, None)
        if value is not None:
            overrides[key] = value
    return overrides


def load_effective_configs(
    root: Path, overrides: Optional[Dict[str, Any]] = None
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    cfg_dir = root / "configs"
    db_cfg = load_yaml(cfg_dir / "databases.yaml")
    model_cfg = load_yaml(cfg_dir / "models.yaml")
    comp_cfg = load_yaml(cfg_dir / "components.yaml")
    for key, value in (overrides or {}).items():
        if key.startswith("db."):
            set_by_path(db_cfg, key[3:], value)
        elif key.startswith("model."):
            set_by_path(model_cfg, key[6:], value)
        elif key.startswith("component."):
            set_by_path(comp_cfg, key[10:], value)
        else:
            set_by_path(comp_cfg, key, value)
    return db_cfg, model_cfg, comp_cfg

