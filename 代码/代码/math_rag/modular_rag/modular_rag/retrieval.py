from typing import Any, Dict, List, Optional

from .models import EmbeddingService, RerankerService, SegmentService
from .stores import OpenSearchService


class FullTextRetriever:
    def __init__(self, os_service: OpenSearchService, segment_service: SegmentService, field_names: List[str]) -> None:
        self.os_service = os_service
        self.segment_service = segment_service
        self.field_names = field_names

    def retrieve(self, query: str, index_names: List[str], top_n: int) -> List[Dict[str, Any]]:
        seg_result = self.segment_service.predict([query])[0]["segment"]
        body = {"query": {"multi_match": {"query": " ".join(seg_result), "fields": self.field_names}}, "size": top_n}
        hits = self.os_service.search(index_names, body)
        for i, hit in enumerate(hits):
            hit.setdefault("retrieval_trace", {})
            hit["retrieval_trace"]["fulltext"] = {"rank": i, "score": hit.get("_score", 0)}
        return hits


class EmbeddingRetriever:
    def __init__(
        self,
        os_service: OpenSearchService,
        embedding_service: Optional[EmbeddingService] = None,
        field_name: str = "",
        max_length: int = 1024,
    ) -> None:
        self.os_service = os_service
        self.embedding_service = embedding_service
        self.field_name = field_name
        self.max_length = max_length

    def retrieve(
        self,
        query: str,
        index_names: List[str],
        top_n: int,
        score_threshold: float,
        query_embedding: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        if query_embedding is not None:
            emb = query_embedding
        elif self.embedding_service is not None:
            emb = self.embedding_service.predict([query], max_length=self.max_length)[0]["embedding"]
        else:
            raise ValueError("Either provide query_embedding or initialize with embedding_service")
        body = {"query": {"knn": {self.field_name: {"vector": emb, "k": top_n}}}, "size": top_n}
        hits = self.os_service.search(index_names, body)
        filtered = [h for h in hits if h.get("_score", 0) >= score_threshold]
        for i, hit in enumerate(filtered):
            hit.setdefault("retrieval_trace", {})
            hit["retrieval_trace"]["embedding"] = {"rank": i, "score": hit.get("_score", 0)}
        return filtered


def rrf_fusion(named_results: Dict[str, List[Dict[str, Any]]], k: int) -> List[Dict[str, Any]]:
    scores: Dict[str, float] = {}
    hit_map: Dict[str, Dict[str, Any]] = {}
    for _, hits in named_results.items():
        for rank, hit in enumerate(hits):
            key = f'{hit.get("_index")}::{hit.get("_id")}'
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            hit_map[key] = hit
    merged = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    results = []
    for rank, (key, score) in enumerate(merged):
        hit = dict(hit_map[key])
        hit.setdefault("retrieval_trace", {})
        hit["retrieval_trace"]["rrf"] = {"rank": rank, "score": score}
        results.append(hit)
    return results


class HybridRetriever:
    def __init__(
        self,
        fulltext: FullTextRetriever,
        embedding: EmbeddingRetriever,
        reranker: Optional[RerankerService],
        config: Dict[str, Any],
    ) -> None:
        self.fulltext = fulltext
        self.embedding = embedding
        self.reranker = reranker
        self.config = config

    def retrieve(
        self,
        query: str,
        index_names: List[str],
        query_embedding: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        full_cfg = self.config["fulltext"]
        emb_cfg = self.config["embedding"]
        coarse_cfg = self.config["coarse"]
        rerank_cfg = self.config["reranker"]
        full_hits = self.fulltext.retrieve(query, index_names, top_n=full_cfg["top_n"])
        emb_hits = self.embedding.retrieve(
            query,
            index_names,
            top_n=emb_cfg["top_n"],
            score_threshold=emb_cfg["score_threshold"],
            query_embedding=query_embedding,
        )
        fused = rrf_fusion({"fulltext": full_hits, "embedding": emb_hits}, k=coarse_cfg["rrf_k"])
        candidates = fused[: coarse_cfg["top_n"]]
        if not candidates or not self.reranker:
            return candidates
        docs = [c["_source"].get("knowledge_content", "") for c in candidates]
        rerank = self.reranker.predict(query, docs, max_length=rerank_cfg["max_length"])
        picked: List[Dict[str, Any]] = []
        for row in rerank:
            idx = row["index"]
            score = row["relevance_score"]
            if score < rerank_cfg["score_threshold"]:
                continue
            cand = dict(candidates[idx])
            cand.setdefault("retrieval_trace", {})
            cand["retrieval_trace"]["reranked"] = {"score": score}
            cand["score"] = score
            picked.append(cand)
        picked.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return picked[: rerank_cfg["top_n"]]
