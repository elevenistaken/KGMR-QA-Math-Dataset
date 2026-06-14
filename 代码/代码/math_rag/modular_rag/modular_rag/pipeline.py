import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import load_effective_configs
from .models import EmbeddingService, LLMService, RerankerService, SegmentService
from .retrieval import EmbeddingRetriever, FullTextRetriever, HybridRetriever
from .stores import OpenSearchService


class Small2BigRetriever:
    def __init__(self, os_service: OpenSearchService, doc_field: str = "file_id", chunk_field: str = "chunk_id") -> None:
        self.os_service = os_service
        self.doc_field = doc_field
        self.chunk_field = chunk_field

    def retrieve_context(
        self,
        index_name: str,
        doc_id: str,
        chunk_id: int,
        chunk_cnt: int,
        prev_num: int,
        next_num: int,
    ) -> List[Dict[str, Any]]:
        start = max(1, chunk_id - prev_num)
        end = min(chunk_cnt, chunk_id + next_num)
        chunk_ids = [str(i) for i in range(start, end + 1)]
        return self.os_service.get_by_doc_and_chunks(index_name, self.doc_field, doc_id, self.chunk_field, chunk_ids)


class KnowledgeFormatter:
    def format(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        output: List[Dict[str, Any]] = []
        for c in chunks:
            src = c["_source"]
            doc_type = "doc" if "document" in src else "qa"
            row = {
                "id": c["_id"],
                "index": c["_index"],
                "file_id": str(src.get("file_id", "")),
                "doc_type": doc_type,
                "knowledge_type": src.get("knowledge_type", "text"),
                "reference": src.get("document", src.get("reference", "")),
                "question": src.get("question", ""),
                "answer": src.get("answer", ""),
                "chunk_id": str(src.get("chunk_id", "1")),
                "chunk_cnt": str(src.get("chunk_cnt", "1")),
            }
            if doc_type == "doc":
                grouped.setdefault(row["file_id"], []).append(row)
            else:
                row["chunk"] = f"问题：{row['question']}\n答案：{row['answer']}".strip()
                output.append(row)
        for _, rows in grouped.items():
            rows.sort(key=lambda x: int(x["chunk_id"]))
            base = dict(rows[0])
            base["chunk"] = "\n".join(r["answer"] for r in rows if r["answer"])
            base["chunk_ids"] = [r["chunk_id"] for r in rows]
            output.append(base)
        return output


class QueryRewriter:
    def __init__(self, llm: Optional[LLMService], enabled: bool = False) -> None:
        self.llm = llm
        self.enabled = enabled

    def rewrite(self, query: str, history: List[Dict[str, str]]) -> str:
        if not self.enabled or not self.llm or not history:
            return query
        history_text = "\n".join([f"Q:{h.get('question', '')}\nA:{h.get('answer', '')}" for h in history])
        prompt = f"请根据多轮对话，将当前问题改写成可独立检索的问题。\n历史对话:\n{history_text}\n当前问题:{query}\n只输出改写后的问题。"
        resp = self.llm.chat(prompt=prompt, system="你是查询改写助手。", history=None, temperature=0.0)
        return resp["text"].strip() or query


class AnswerTracer:
    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled

    def trace(self, answer: str, contexts: List[Dict[str, Any]]) -> List[str]:
        if not self.enabled:
            return []
        refs: List[str] = []
        for c in contexts:
            chunk = c.get("chunk", "")
            if chunk and any(seg and seg in answer for seg in chunk.split("。")[:2]):
                ref = c.get("reference", "")
                if ref and ref not in refs:
                    refs.append(ref)
        return refs


@dataclass
class RAGBundle:
    os_service: OpenSearchService
    segment_service: SegmentService
    embedding_service: EmbeddingService
    reranker_service: Optional[RerankerService]
    llm_service: Optional[LLMService]
    hybrid_retriever: HybridRetriever
    small2big: Small2BigRetriever
    formatter: KnowledgeFormatter
    query_rewriter: QueryRewriter
    answer_tracer: AnswerTracer
    components_cfg: Dict[str, Any]


def build_bundle(root: Path, overrides: Optional[Dict[str, Any]] = None) -> RAGBundle:
    db_cfg, model_cfg, comp_cfg = load_effective_configs(root, overrides=overrides)
    os_service = OpenSearchService(db_cfg["opensearch"])
    segment_service = SegmentService(model_cfg["segment"])
    embedding_service = EmbeddingService(model_cfg["embedding"])
    reranker_service = RerankerService(model_cfg["reranker"]) if model_cfg.get("reranker", {}).get("enabled", True) else None
    llm_service = LLMService(model_cfg["llm"]) if model_cfg.get("llm", {}).get("enabled", True) else None

    fulltext = FullTextRetriever(os_service, segment_service, comp_cfg["retrieval"]["fulltext"]["field_names"])
    embedding = EmbeddingRetriever(
        os_service,
        embedding_service,
        comp_cfg["retrieval"]["embedding"]["field_name"],
        comp_cfg["retrieval"]["embedding"]["max_length"],
    )
    hybrid = HybridRetriever(
        fulltext=fulltext,
        embedding=embedding,
        reranker=reranker_service if comp_cfg["pipeline"]["enable_rerank"] else None,
        config=comp_cfg["retrieval"]["hybrid"],
    )
    small2big = Small2BigRetriever(
        os_service=os_service,
        doc_field=comp_cfg["pipeline"]["small2big"]["doc_field"],
        chunk_field=comp_cfg["pipeline"]["small2big"]["chunk_field"],
    )
    return RAGBundle(
        os_service=os_service,
        segment_service=segment_service,
        embedding_service=embedding_service,
        reranker_service=reranker_service,
        llm_service=llm_service,
        hybrid_retriever=hybrid,
        small2big=small2big,
        formatter=KnowledgeFormatter(),
        query_rewriter=QueryRewriter(llm_service, bool(comp_cfg["pipeline"]["enable_query_rewrite"])),
        answer_tracer=AnswerTracer(bool(comp_cfg["pipeline"]["enable_answer_trace"])),
        components_cfg=comp_cfg,
    )


def run_query(
    bundle: RAGBundle,
    query: str,
    index_names: List[str],
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    history = history or []
    rewritten = bundle.query_rewriter.rewrite(query, history)
    candidates = bundle.hybrid_retriever.retrieve(rewritten, index_names)

    final_hits = candidates
    s2b_cfg = bundle.components_cfg["pipeline"]["small2big"]
    if bundle.components_cfg["pipeline"]["enable_small2big"]:
        expanded: List[Dict[str, Any]] = []
        for c in candidates:
            src = c.get("_source", {})
            chunk_cnt = int(src.get("chunk_cnt", "1"))
            if chunk_cnt <= 1:
                expanded.append(c)
                continue
            expanded.extend(
                bundle.small2big.retrieve_context(
                    index_name=c["_index"],
                    doc_id=str(src[s2b_cfg["doc_field"]]),
                    chunk_id=int(src.get("chunk_id", "1")),
                    chunk_cnt=chunk_cnt,
                    prev_num=s2b_cfg["prev_chunk_num"],
                    next_num=s2b_cfg["next_chunk_num"],
                )
            )
        uniq: Dict[str, Dict[str, Any]] = {}
        for e in expanded:
            uniq[f'{e.get("_index")}::{e.get("_id")}'] = e
        final_hits = list(uniq.values())

    contexts = bundle.formatter.format(final_hits) if bundle.components_cfg["pipeline"]["enable_knowledge_formatter"] else final_hits
    answer = ""
    usage: Dict[str, Any] = {}
    if bundle.llm_service:
        context_text = "\n\n".join([f"[{i + 1}] {ctx.get('chunk', '')}" for i, ctx in enumerate(contexts)])
        prompt = f"请基于给定知识回答用户问题，若知识不足请明确说明。\n问题：{query}\n\n知识：\n{context_text}"
        llm_history = []
        for h in history:
            llm_history.append({"role": "user", "content": h.get("question", "")})
            llm_history.append({"role": "assistant", "content": h.get("answer", "")})
        resp = bundle.llm_service.chat(
            prompt=prompt,
            system="你是一个严谨的RAG问答助手。",
            history=llm_history,
            temperature=0.2,
            max_tokens=1500,
        )
        answer = resp["text"]
        usage = resp["usage"]
    return {
        "query": query,
        "rewritten_query": rewritten,
        "contexts": contexts,
        "answer": answer,
        "usage": usage,
        "traced_references": bundle.answer_tracer.trace(answer, contexts),
    }


def parse_history(history_text: str) -> List[Dict[str, str]]:
    if not history_text.strip():
        return []
    return json.loads(history_text)

