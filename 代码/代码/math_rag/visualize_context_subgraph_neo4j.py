"""
基于 query_math_lightrag 的 context-only 检索结果，构建并导出 Neo4j 子图可视化。

功能：
1) 输入查询文本，复用 LightRAG 查询配置获取结构化召回结果（entities / relationships / chunks）。
2) 将召回子图写入 Neo4j（按 subgraph_id 隔离，避免污染已有图）。
3) 导出一个可直接打开的 HTML 交互图（vis-network）。

示例：
  python math_rag/visualize_context_subgraph_neo4j.py \
    --query "一个棱长为30厘米的立方体..." \
    --output "math_rag/output/retrieved_subgraph.html" \
    --mode mix
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

_lightrag_local = str(Path(__file__).resolve().parents[1] / "LightRAG-main")
if _lightrag_local not in sys.path:
    sys.path.insert(0, _lightrag_local)

try:
    from neo4j import GraphDatabase
except ImportError:
    GraphDatabase = None  # type: ignore[assignment]

from lightrag import QueryParam
from run_math_lightrag import (
    CHUNK_TOP_K,
    MAX_ENTITY_TOKENS,
    MAX_RELATION_TOKENS,
    MAX_TOTAL_TOKENS,
    TOP_K,
    initialize_modular_naive,
    initialize_rag,
    release_local_embedding_resources,
)


def _norm_text(value: Any, fallback: str = "") -> str:
    if value is None:
        return fallback
    return str(value).strip() or fallback


def _build_subgraph_id(query: str) -> str:
    digest = hashlib.md5(query.encode("utf-8")).hexdigest()[:10]
    return f"ctx_{int(time.time())}_{digest}"


def _clean_relation_label(raw_keywords: str, default_label: str = "RELATED_TO") -> str:
    """
    清洗关系显示标签：
    - 去掉 <SEP>/SEP 噪声
    - 从多段关键词中选第一段有效内容
    """
    txt = _norm_text(raw_keywords, "")
    if not txt:
        return default_label

    txt = re.sub(r"(?i)<\s*sep\s*>", " ", txt)
    txt = re.sub(r"(?i)\bsep\b", " ", txt)
    parts = re.split(r"[,\|;；，\n]+", txt)
    for part in parts:
        cleaned = _norm_text(part, "")
        if cleaned:
            return cleaned
    return default_label


async def retrieve_context_data(query: str, mode: str) -> dict[str, Any]:
    rag = None
    modular_naive = None
    try:
        rag = await initialize_rag()
        modular_naive = await initialize_modular_naive(rag)

        param = QueryParam(
            mode=mode,
            only_need_context=True,
            top_k=TOP_K,
            chunk_top_k=CHUNK_TOP_K,
            max_entity_tokens=MAX_ENTITY_TOKENS,
            max_relation_tokens=MAX_RELATION_TOKENS,
            max_total_tokens=MAX_TOTAL_TOKENS,
        )
        result = await rag.aquery_data(query, param=param)
        return result
    finally:
        if modular_naive is not None:
            try:
                modular_naive.os_service.client.close()
            except Exception:
                pass
        if rag is not None:
            await rag.finalize_storages()
        release_local_embedding_resources(verbose=False)


def write_subgraph_to_neo4j(
    uri: str,
    username: str,
    password: str,
    subgraph_id: str,
    query: str,
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> tuple[int, int]:
    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        nodes_payload = []
        for e in entities:
            entity_name = _norm_text(e.get("entity_name"), fallback="")
            if not entity_name:
                continue
            nodes_payload.append(
                {
                    "entity_name": entity_name,
                    "entity_type": _norm_text(e.get("entity_type"), fallback="未知类型"),
                    "description": _norm_text(e.get("description")),
                    "source_id": _norm_text(e.get("source_id")),
                    "file_path": _norm_text(e.get("file_path")),
                    "reference_id": _norm_text(e.get("reference_id")),
                }
            )

        rel_payload = []
        for r in relationships:
            src = _norm_text(r.get("src_id"), fallback="")
            tgt = _norm_text(r.get("tgt_id"), fallback="")
            if not src or not tgt:
                continue
            rel_payload.append(
                {
                    "src_id": src,
                    "tgt_id": tgt,
                    "description": _norm_text(r.get("description")),
                    "keywords": _norm_text(r.get("keywords")),
                    "weight": float(r.get("weight") or 1.0),
                    "source_id": _norm_text(r.get("source_id")),
                    "file_path": _norm_text(r.get("file_path")),
                    "reference_id": _norm_text(r.get("reference_id")),
                    "display_type": _clean_relation_label(
                        _norm_text(r.get("keywords"), "RELATED_TO")
                    ),
                }
            )

        with driver.session() as session:
            session.run(
                """
                MERGE (s:RetrievedSubgraph {subgraph_id: $subgraph_id})
                SET s.query = $query_text, s.created_at = datetime()
                """,
                subgraph_id=subgraph_id,
                query_text=query,
            )
            session.run(
                """
                UNWIND $nodes AS node
                MERGE (n:RetrievedEntity {subgraph_id: $subgraph_id, entity_name: node.entity_name})
                SET n.entity_type = node.entity_type,
                    n.description = node.description,
                    n.source_id = node.source_id,
                    n.file_path = node.file_path,
                    n.reference_id = node.reference_id,
                    n.display_name = node.entity_name
                WITH n
                MATCH (s:RetrievedSubgraph {subgraph_id: $subgraph_id})
                MERGE (s)-[:HAS_ENTITY]->(n)
                """,
                subgraph_id=subgraph_id,
                nodes=nodes_payload,
            )
            session.run(
                """
                UNWIND $rels AS rel
                MATCH (src:RetrievedEntity {subgraph_id: $subgraph_id, entity_name: rel.src_id})
                MATCH (tgt:RetrievedEntity {subgraph_id: $subgraph_id, entity_name: rel.tgt_id})
                MERGE (src)-[r:RETRIEVED_REL {
                    subgraph_id: $subgraph_id,
                    src_id: rel.src_id,
                    tgt_id: rel.tgt_id,
                    keywords: rel.keywords
                }]->(tgt)
                SET r.description = rel.description,
                    r.weight = rel.weight,
                    r.source_id = rel.source_id,
                    r.file_path = rel.file_path,
                    r.reference_id = rel.reference_id,
                    r.display_type = rel.display_type
                """,
                subgraph_id=subgraph_id,
                rels=rel_payload,
            )

        return len(nodes_payload), len(rel_payload)
    finally:
        driver.close()


def fetch_subgraph_from_neo4j(
    uri: str, username: str, password: str, subgraph_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        with driver.session() as session:
            node_records = session.run(
                """
                MATCH (n:RetrievedEntity {subgraph_id: $subgraph_id})
                RETURN n.entity_name AS id,
                       n.display_name AS label,
                       n.entity_type AS entity_type,
                       n.description AS description
                ORDER BY id
                """,
                subgraph_id=subgraph_id,
            )
            edge_records = session.run(
                """
                MATCH (a:RetrievedEntity {subgraph_id: $subgraph_id})
                      -[r:RETRIEVED_REL {subgraph_id: $subgraph_id}]->
                      (b:RetrievedEntity {subgraph_id: $subgraph_id})
                RETURN a.entity_name AS source,
                       b.entity_name AS target,
                       coalesce(r.display_type, 'RELATED_TO') AS rel_type,
                       coalesce(r.description, '') AS description,
                       coalesce(r.weight, 1.0) AS weight
                """,
                subgraph_id=subgraph_id,
            )
            nodes = [dict(rec) for rec in node_records]
            edges = [dict(rec) for rec in edge_records]
            return nodes, edges
    finally:
        driver.close()


def export_html_graph(
    output_path: Path,
    query: str,
    subgraph_id: str,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nodes_json = json.dumps(nodes, ensure_ascii=False)
    edges_json = json.dumps(edges, ensure_ascii=False)
    title = f"LightRAG Context Subgraph - {subgraph_id}"
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>
    body {{ margin: 0; font-family: Arial, sans-serif; background: #0f1117; color: #f0f3f6; }}
    #toolbar {{ padding: 12px 16px; border-bottom: 1px solid #2b2f3a; }}
    #graph {{ width: 100vw; height: calc(100vh - 96px); }}
    .meta {{ color: #9ca3af; font-size: 12px; margin-top: 4px; }}
    code {{ background: #1f2430; padding: 2px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <div id="toolbar">
    <div><strong>查询：</strong>{query}</div>
    <div class="meta">
      subgraph_id=<code>{subgraph_id}</code> |
      节点={len(nodes)} | 边={len(edges)}
    </div>
  </div>
  <div id="graph"></div>
  <script>
    const rawNodes = {nodes_json};
    const rawEdges = {edges_json};

    const nodeColorMap = {{
      "数学概念": "#60a5fa",
      "数学公式": "#34d399",
      "数学对象": "#fbbf24",
      "求解方法": "#f472b6",
      "数学题目": "#a78bfa",
      "未知类型": "#94a3b8"
    }};

    const nodes = new vis.DataSet(
      rawNodes.map((n) => ({{
        id: n.id,
        label: n.label || n.id,
        title: `${{n.entity_type || "未知类型"}}\\n\\n${{n.description || ""}}`,
        color: nodeColorMap[n.entity_type] || "#38bdf8",
        shape: "dot",
        size: 18,
        font: {{ color: "#e5e7eb", size: 14 }}
      }}))
    );

    const edges = new vis.DataSet(
      rawEdges.map((e, idx) => ({{
        id: `e_${{idx}}`,
        from: e.source,
        to: e.target,
        label: e.rel_type || "RELATED_TO",
        title: `${{e.description || ""}}\\nweight=${{e.weight ?? 1.0}}`,
        arrows: "to",
        color: {{ color: "#94a3b8", highlight: "#f87171" }},
        font: {{ align: "middle", color: "#cbd5e1", size: 11 }},
        width: Math.max(1, Number(e.weight || 1.0))
      }}))
    );

    const container = document.getElementById("graph");
    const data = {{ nodes, edges }};
    const options = {{
      physics: {{
        enabled: true,
        solver: "forceAtlas2Based",
        stabilization: {{ iterations: 200 }}
      }},
      interaction: {{
        hover: true,
        navigationButtons: true,
        keyboard: true
      }}
    }};
    new vis.Network(container, data, options);
  </script>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def export_graph_image(
    output_path: Path,
    query: str,
    subgraph_id: str,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    dpi: int = 220,
    font_path: str | None = None,
) -> None:
    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        import networkx as nx
    except ImportError as e:
        raise RuntimeError(
            "缺少图片导出依赖，请安装: pip install matplotlib networkx"
        ) from e

    output_path.parent.mkdir(parents=True, exist_ok=True)

    graph = nx.DiGraph()
    for n in nodes:
        nid = _norm_text(n.get("id"), fallback="")
        if not nid:
            continue
        graph.add_node(
            nid,
            label=_norm_text(n.get("label"), nid),
            entity_type=_norm_text(n.get("entity_type"), "未知类型"),
        )

    for e in edges:
        src = _norm_text(e.get("source"), fallback="")
        tgt = _norm_text(e.get("target"), fallback="")
        if not src or not tgt:
            continue
        graph.add_edge(
            src,
            tgt,
            rel_type=_norm_text(e.get("rel_type"), "RELATED_TO"),
            weight=float(e.get("weight") or 1.0),
        )

    if graph.number_of_nodes() == 0:
        # 无结果时输出占位图，避免脚本直接失败
        fig = plt.figure(figsize=(10, 6))
        plt.axis("off")
        plt.text(
            0.5,
            0.55,
            "No retrieval graph data",
            ha="center",
            va="center",
            fontsize=18,
            color="#111827",
        )
        plt.text(
            0.5,
            0.43,
            "No entities/relationships were retrieved in current mode",
            ha="center",
            va="center",
            fontsize=12,
            color="#4b5563",
        )
        plt.text(
            0.5,
            0.30,
            f"query={query[:120]}",
            ha="center",
            va="center",
            fontsize=10,
            color="#6b7280",
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return

    def _resolve_chinese_font_name(
        explicit_font_path: str | None = None,
    ) -> tuple[str | None, str | None]:
        # 1) 优先显式路径参数 / 环境变量
        candidate_paths: list[str] = []
        if explicit_font_path:
            candidate_paths.append(explicit_font_path)
        env_font_path = os.getenv("CJK_FONT_PATH", "").strip()
        if env_font_path:
            candidate_paths.append(env_font_path)

        # 2) 常见 Linux 字体路径
        candidate_paths.extend(
            [
                str(Path(__file__).resolve().parent / "NotoSansCJKsc-Regular.otf"),
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJKSC-Regular.otf",
                "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                "/usr/share/fonts/truetype/arphic/uming.ttc",
            ]
        )

        # 3) WSL 常见 Windows 字体路径
        candidate_paths.extend(
            [
                "/mnt/c/Windows/Fonts/msyh.ttc",   # 微软雅黑
                "/mnt/c/Windows/Fonts/msyhbd.ttc",
                "/mnt/c/Windows/Fonts/simhei.ttf", # 黑体
                "/mnt/c/Windows/Fonts/simsun.ttc", # 宋体
                "/mnt/c/Windows/Fonts/msjh.ttc",
            ]
        )

        for p in candidate_paths:
            if p and Path(p).exists():
                try:
                    font_manager.fontManager.addfont(p)
                    font_prop = font_manager.FontProperties(fname=p)
                    font_name = font_prop.get_name()
                    return font_name, p
                except Exception:
                    continue

        # 4) 按字体名称匹配已安装字体
        preferred_names = [
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "WenQuanYi Zen Hei",
            "Source Han Sans SC",
            "PingFang SC",
        ]
        installed = {f.name for f in font_manager.fontManager.ttflist}
        for name in preferred_names:
            if name in installed:
                return name, None
        return None, None

    font_name, resolved_font_path = _resolve_chinese_font_name(font_path)
    if font_name:
        if resolved_font_path:
            print(f"✓ 使用中文字体: {font_name} ({resolved_font_path})")
        mpl.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
        mpl.rcParams["font.family"] = "sans-serif"
    else:
        mpl.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        print(
            "⚠️ 未找到可用中文字体，图中中文可能显示为方框。"
            "可用 --font-path 指定字体文件（例如 /mnt/c/Windows/Fonts/msyh.ttc）。"
        )
    plt.rcParams["axes.unicode_minus"] = False

    n_count = graph.number_of_nodes()
    fig_w = max(10.0, min(28.0, 8.0 + 0.55 * math.sqrt(n_count) * 4))
    fig_h = max(7.0, min(20.0, 6.0 + 0.45 * math.sqrt(n_count) * 4))
    fig = plt.figure(figsize=(fig_w, fig_h))

    seed = int(hashlib.md5(subgraph_id.encode("utf-8")).hexdigest()[:8], 16)
    pos = nx.spring_layout(graph, seed=seed, k=max(0.6, 1.8 / math.sqrt(max(n_count, 1))))

    node_color_map = {
        "数学概念": "#60a5fa",
        "数学公式": "#34d399",
        "数学对象": "#fbbf24",
        "求解方法": "#f472b6",
        "数学题目": "#a78bfa",
        "未知类型": "#94a3b8",
    }
    node_colors = []
    node_sizes = []
    labels = {}
    for nid, attrs in graph.nodes(data=True):
        etype = attrs.get("entity_type", "未知类型")
        node_colors.append(node_color_map.get(etype, "#38bdf8"))
        deg = graph.degree(nid)
        node_sizes.append(900 + deg * 220)
        labels[nid] = attrs.get("label", nid)

    edge_widths = []
    edge_colors = []
    edge_labels = {}
    for src, tgt, attrs in graph.edges(data=True):
        w = float(attrs.get("weight", 1.0))
        edge_widths.append(max(1.0, min(4.5, 0.9 + 0.7 * w)))
        edge_colors.append("#94a3b8")
        rel = _norm_text(attrs.get("rel_type"), "RELATED_TO")
        edge_labels[(src, tgt)] = rel[:18] + ("..." if len(rel) > 18 else "")

    nx.draw_networkx_nodes(
        graph,
        pos,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.95,
        linewidths=1.0,
        edgecolors="#1f2937",
    )
    nx.draw_networkx_edges(
        graph,
        pos,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=16,
        width=edge_widths,
        edge_color=edge_colors,
        alpha=0.85,
        connectionstyle="arc3,rad=0.08",
    )
    labels_to_draw = labels
    if not font_name:
        # 没有中文字体时，使用 ASCII 序号避免方框/乱码；完整名称见 JSON sidecar。
        labels_to_draw = {nid: f"N{idx + 1}" for idx, nid in enumerate(graph.nodes())}

    nx.draw_networkx_labels(
        graph, pos, labels=labels_to_draw, font_size=10, font_family=font_name or "DejaVu Sans"
    )
    nx.draw_networkx_edge_labels(
        graph,
        pos,
        edge_labels=edge_labels,
        font_size=8,
        font_family=font_name or "DejaVu Sans",
    )

    # 标题过长会影响排版，做轻量截断。
    query_title = "retrieved context subgraph"
    if not font_name:
        query_title = "Chinese font missing; labels use ASCII IDs (N1, N2, ...)"
    plt.title(
        f"LightRAG Context Subgraph\nsubgraph_id={subgraph_id}\nquery={query_title}",
        fontsize=11,
        pad=12,
        fontname=font_name or "DejaVu Sans",
    )
    plt.axis("off")
    fig.tight_layout()
    # 若仍有缺字警告，静默处理，避免污染终端输出。
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def build_graph_from_retrieval_data(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes_map: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    for e in entities:
        entity_name = _norm_text(e.get("entity_name"), fallback="")
        if not entity_name:
            continue
        nodes_map[entity_name] = {
            "id": entity_name,
            "label": entity_name,
            "entity_type": _norm_text(e.get("entity_type"), fallback="未知类型"),
            "description": _norm_text(e.get("description")),
        }

    for r in relationships:
        src = _norm_text(r.get("src_id"), fallback="")
        tgt = _norm_text(r.get("tgt_id"), fallback="")
        if not src or not tgt:
            continue
        if src not in nodes_map:
            nodes_map[src] = {
                "id": src,
                "label": src,
                "entity_type": "未知类型",
                "description": "",
            }
        if tgt not in nodes_map:
            nodes_map[tgt] = {
                "id": tgt,
                "label": tgt,
                "entity_type": "未知类型",
                "description": "",
            }
        edges.append(
            {
                "source": src,
                "target": tgt,
                "rel_type": _clean_relation_label(_norm_text(r.get("keywords"), "RELATED_TO")),
                "description": _norm_text(r.get("description")),
                "weight": float(r.get("weight") or 1.0),
            }
        )

    return list(nodes_map.values()), edges


def _extract_result_payload(result: dict[str, Any]) -> dict[str, Any]:
    data = result.get("data", {}) if isinstance(result.get("data"), dict) else {}
    return {
        "entities": data.get("entities", []) if isinstance(data.get("entities"), list) else [],
        "relationships": (
            data.get("relationships", [])
            if isinstance(data.get("relationships"), list)
            else []
        ),
        "chunks": data.get("chunks", []) if isinstance(data.get("chunks"), list) else [],
        "references": data.get("references", []) if isinstance(data.get("references"), list) else [],
    }


async def run(args: argparse.Namespace) -> int:
    tried_modes: list[dict[str, Any]] = []
    modes_to_try = [args.mode]
    for m in [x.strip() for x in args.fallback_modes.split(",") if x.strip()]:
        if m not in modes_to_try and m in {"local", "global", "hybrid", "mix"}:
            modes_to_try.append(m)

    result: dict[str, Any] | None = None
    entities: list[dict[str, Any]] = []
    relationships: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    used_mode = args.mode

    for mode in modes_to_try:
        cur = await retrieve_context_data(args.query, mode=mode)
        status = cur.get("status") if isinstance(cur, dict) else "invalid"
        payload = _extract_result_payload(cur if isinstance(cur, dict) else {})
        e_cnt = len(payload["entities"])
        r_cnt = len(payload["relationships"])
        c_cnt = len(payload["chunks"])
        tried_modes.append(
            {"mode": mode, "status": status, "entities": e_cnt, "relationships": r_cnt, "chunks": c_cnt}
        )

        if status == "success" and (e_cnt > 0 or r_cnt > 0):
            result = cur
            used_mode = mode
            entities = payload["entities"]
            relationships = payload["relationships"]
            chunks = payload["chunks"]
            references = payload["references"]
            break

        # 保留最后一次结果用于输出诊断信息
        result = cur if isinstance(cur, dict) else {"status": "failure", "message": "invalid_result"}
        entities = payload["entities"]
        relationships = payload["relationships"]
        chunks = payload["chunks"]
        references = payload["references"]

    # 先按数量截断实体，再按实体集合过滤关系，最后按关系数量截断
    if args.max_entities > 0:
        entities = entities[: args.max_entities]
    kept_entities = {_norm_text(e.get("entity_name"), "") for e in entities}
    kept_entities.discard("")
    if kept_entities:
        relationships = [
            r
            for r in relationships
            if _norm_text(r.get("src_id"), "") in kept_entities
            and _norm_text(r.get("tgt_id"), "") in kept_entities
        ]
    if args.max_relationships > 0:
        relationships = relationships[: args.max_relationships]

    if used_mode != args.mode:
        print(f"⚠️ 主模式 `{args.mode}` 无图谱结果，已自动回退到 `{used_mode}`。")

    subgraph_id = _build_subgraph_id(args.query)
    neo4j_enabled = (not args.no_neo4j) and (GraphDatabase is not None)
    node_count = 0
    edge_count = 0
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    export_source = "retrieval-data"

    if neo4j_enabled:
        try:
            node_count, edge_count = write_subgraph_to_neo4j(
                uri=args.neo4j_uri,
                username=args.neo4j_user,
                password=args.neo4j_password,
                subgraph_id=subgraph_id,
                query=args.query,
                entities=entities,
                relationships=relationships,
            )
            nodes, edges = fetch_subgraph_from_neo4j(
                uri=args.neo4j_uri,
                username=args.neo4j_user,
                password=args.neo4j_password,
                subgraph_id=subgraph_id,
            )
            export_source = "neo4j"
        except Exception as e:
            print(f"⚠️ Neo4j 写入失败，自动降级为直接导出HTML: {e}")
            nodes, edges = build_graph_from_retrieval_data(entities, relationships)
    else:
        if GraphDatabase is None and not args.no_neo4j:
            print("⚠️ 未安装 neo4j 包，自动降级为直接导出HTML。可执行 `pip install neo4j` 后启用 Neo4j 写入。")
        nodes, edges = build_graph_from_retrieval_data(entities, relationships)

    output_path = Path(args.output).resolve()
    image_exts = {".png", ".jpg", ".jpeg", ".svg", ".pdf"}
    rendered_outputs: list[Path] = []

    if output_path.suffix.lower() in image_exts:
        export_graph_image(
            output_path=output_path,
            query=args.query,
            subgraph_id=subgraph_id,
            nodes=nodes,
            edges=edges,
            dpi=args.image_dpi,
            font_path=args.font_path,
        )
        rendered_outputs.append(output_path)
    else:
        export_html_graph(
            output_path=output_path,
            query=args.query,
            subgraph_id=subgraph_id,
            nodes=nodes,
            edges=edges,
        )
        rendered_outputs.append(output_path)
        # 在 no-neo4j 场景下，HTML 之外自动补一张静态图，满足“直接有图”诉求
        if args.no_neo4j:
            png_path = output_path.with_suffix(".png")
            export_graph_image(
                output_path=png_path,
                query=args.query,
                subgraph_id=subgraph_id,
                nodes=nodes,
                edges=edges,
                dpi=args.image_dpi,
                font_path=args.font_path,
            )
            rendered_outputs.append(png_path)

    sidecar = output_path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "query": args.query,
                "mode": args.mode,
                "effective_mode": used_mode,
                "subgraph_id": subgraph_id,
                "query_status": result.get("status") if isinstance(result, dict) else "unknown",
                "query_message": result.get("message") if isinstance(result, dict) else "unknown",
                "counts": {
                    "entities": len(entities),
                    "relationships": len(relationships),
                    "chunks": len(chunks),
                    "references": len(references),
                    "neo4j_nodes_written": node_count,
                    "neo4j_edges_written": edge_count,
                    "html_nodes": len(nodes),
                    "html_edges": len(edges),
                },
                "plot_limits": {
                    "max_entities": args.max_entities,
                    "max_relationships": args.max_relationships,
                },
                "tried_modes": tried_modes,
                "export_source": export_source,
                "references": references,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n✅ 子图构建完成")
    print(f"- subgraph_id: {subgraph_id}")
    print(f"- 使用模式: requested={args.mode}, effective={used_mode}")
    print(f"- 导出来源: {export_source}")
    print(f"- Neo4j 写入: nodes={node_count}, edges={edge_count}")
    print(f"- HTML 图数据: nodes={len(nodes)}, edges={len(edges)}")
    print(
        f"- 绘图限制: max_entities={args.max_entities or 'unlimited'}, "
        f"max_relationships={args.max_relationships or 'unlimited'}"
    )
    for p in rendered_outputs:
        print(f"- 图谱输出: {p}")
    print(f"- 元数据输出: {sidecar}")
    if export_source == "neo4j":
        print("\n可在 Neo4j Browser 中执行以下语句查看同一子图：")
        print(
            "MATCH (n:RetrievedEntity {subgraph_id: '"
            + subgraph_id
            + "'})-[r:RETRIEVED_REL {subgraph_id: '"
            + subgraph_id
            + "'}]->(m:RetrievedEntity {subgraph_id: '"
            + subgraph_id
            + "'}) RETURN n, r, m"
        )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="基于 context-only 召回结果构建 Neo4j 知识图谱子图并导出 HTML。"
    )
    parser.add_argument("--query", "-q", required=True, type=str, help="查询文本")
    parser.add_argument("--output", "-o", required=True, type=str, help="图谱输出 HTML 路径")
    parser.add_argument(
        "--mode",
        "-m",
        default="mix",
        choices=["local", "global", "hybrid", "naive", "mix"],
        help="检索模式（默认 mix）",
    )
    parser.add_argument(
        "--neo4j-uri",
        default=os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687"),
        help="Neo4j 连接地址",
    )
    parser.add_argument(
        "--neo4j-user",
        default=os.getenv("NEO4J_USER", "neo4j"),
        help="Neo4j 用户名",
    )
    parser.add_argument(
        "--neo4j-password",
        default=os.getenv("NEO4J_PASSWORD", "12345678"),
        help="Neo4j 密码",
    )
    parser.add_argument(
        "--no-neo4j",
        action="store_true",
        help="不写入 Neo4j，直接基于召回结果导出 HTML 图",
    )
    parser.add_argument(
        "--image-dpi",
        type=int,
        default=220,
        help="图片输出分辨率 DPI（当输出为图片或 no-neo4j 自动导出 PNG 时生效）",
    )
    parser.add_argument(
        "--font-path",
        type=str,
        default=None,
        help="可选：手动指定中文字体文件路径（如 /mnt/c/Windows/Fonts/msyh.ttc）",
    )
    parser.add_argument(
        "--fallback-modes",
        type=str,
        default="hybrid,global,local",
        help="主模式无结果时自动回退重试的模式列表（逗号分隔）",
    )
    parser.add_argument(
        "--max-entities",
        type=int,
        default=0,
        help="用于绘图的实体数量上限（0 表示不限制）",
    )
    parser.add_argument(
        "--max-relationships",
        type=int,
        default=0,
        help="用于绘图的关系数量上限（0 表示不限制）",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    exit_code = asyncio.run(run(args))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
