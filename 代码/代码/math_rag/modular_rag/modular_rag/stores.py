from typing import Any, Dict, List

from opensearchpy import OpenSearch


class OpenSearchService:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.client = OpenSearch(
            hosts=[{"host": config["host"], "port": int(config["port"])}],
            http_compress=True,
            http_auth=(config["user"], config["password"]),
            verify_certs=False,
            ssl_assert_hostname=False,
            ssl_show_warn=False,
        )

    def ensure_index(self, index_name: str, mapping: Dict[str, Any]) -> None:
        if not self.client.indices.exists(index=index_name):
            self.client.indices.create(index=index_name, body=mapping)

    def index_exists(self, index_name: str) -> bool:
        return bool(self.client.indices.exists(index=index_name))

    def count(self, index_name: str) -> int:
        if not self.index_exists(index_name):
            return 0
        resp = self.client.count(index=index_name, body={"query": {"match_all": {}}})
        return int(resp.get("count", 0))

    def delete_index(self, index_name: str) -> Dict[str, Any]:
        if not self.index_exists(index_name):
            return {"acknowledged": True, "result": "index_not_exists"}
        return self.client.indices.delete(index=index_name)

    def search(self, index_names: List[str], body: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not index_names:
            return []
        resp = self.client.search(index=index_names, body=body)
        return resp["hits"]["hits"]

    def bulk(self, index_name: str, docs: List[Dict[str, Any]]) -> None:
        if not docs:
            return
        payload: List[Dict[str, Any]] = []
        for d in docs:
            payload.append({"index": {"_index": index_name, "_id": str(d["id"])}})
            payload.append(d["data"])
        self.client.bulk(body=payload, refresh=True)

    def delete_by_ids(self, index_name: str, ids: List[str]) -> int:
        if not ids:
            return 0
        body = {"query": {"ids": {"values": [str(i) for i in ids]}}}
        resp = self.client.delete_by_query(index=index_name, body=body, refresh=True, conflicts="proceed")
        return int(resp.get("deleted", 0))

    def delete_by_field_terms(self, index_name: str, field: str, values: List[str]) -> int:
        if not values:
            return 0
        body = {"query": {"terms": {field: values}}}
        resp = self.client.delete_by_query(index=index_name, body=body, refresh=True, conflicts="proceed")
        return int(resp.get("deleted", 0))

    def delete_by_field_term(self, index_name: str, field: str, value: str) -> int:
        body = {"query": {"term": {field: value}}}
        resp = self.client.delete_by_query(index=index_name, body=body, refresh=True, conflicts="proceed")
        return int(resp.get("deleted", 0))

    def get_by_doc_and_chunks(
        self,
        index_name: str,
        doc_field: str,
        doc_id: str,
        chunk_field: str,
        chunk_ids: List[str],
    ) -> List[Dict[str, Any]]:
        body = {
            "query": {"bool": {"must": [{"term": {doc_field: doc_id}}, {"terms": {chunk_field: chunk_ids}}]}},
            "sort": [{chunk_field: {"order": "asc"}}],
            "size": min(10000, len(chunk_ids)),
        }
        return self.search([index_name], body)

