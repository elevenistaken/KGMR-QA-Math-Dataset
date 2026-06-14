import argparse
from pathlib import Path

from .config import (
    add_tuning_args,
    build_overrides_from_args,
    load_effective_configs,
    load_json,
    load_yaml,
    parse_override_items,
    parse_scalar,
    set_by_path,
)
from .indexing import build_doc, ingest_records, md5_int, normalize_index_record, read_records
from .models import BaseHTTPModel, EmbeddingService, LLMService, RerankerService, SegmentService
from .pipeline import (
    AnswerTracer,
    KnowledgeFormatter,
    QueryRewriter,
    RAGBundle,
    Small2BigRetriever,
    build_bundle,
    parse_history,
    run_query,
)
from .retrieval import EmbeddingRetriever, FullTextRetriever, HybridRetriever, rrf_fusion
from .stores import OpenSearchService


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--root",
        type=str,
        default=str(Path(__file__).resolve().parents[1]),
        help="modular_rag 根目录（包含 configs）",
    )
    return parser

