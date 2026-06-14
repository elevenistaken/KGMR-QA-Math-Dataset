import csv
import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List


def md5_int(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)


def read_records(input_path: Path) -> List[Dict[str, Any]]:
    if input_path.suffix.lower() == ".jsonl":
        records = []
        with input_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    if input_path.suffix.lower() == ".csv":
        with input_path.open("r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    raise ValueError("仅支持 .jsonl 或 .csv")


def build_doc(index_doc: Dict[str, Any], emb: List[float], seg: List[str]) -> Dict[str, Any]:
    return {
        "id": index_doc["id"],
        "data": {
            **index_doc["data"],
            "bge_m3_1024_vec": emb,
            "knowledge_content_seg": seg,
        },
    }


def normalize_index_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    rec_type = str(rec.get("record_type", "doc")).lower()
    reference = str(rec.get("reference", ""))
    answer = str(rec.get("answer", ""))
    question = str(rec.get("question", ""))
    knowledge_type = str(rec.get("knowledge_type", "text"))
    chunk_id = str(rec.get("chunk_id", "1"))
    chunk_cnt = str(rec.get("chunk_cnt", "1"))
    if rec_type == "qa":
        content = (question + "\n" + answer).strip()
        data = {
            "knowledge_id": md5_int(answer),
            "file_id": md5_int(reference),
            "question": question,
            "answer": answer,
            "knowledge_type": knowledge_type,
            "reference": reference,
            "upload_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "knowledge_content": content,
        }
    else:
        content = answer.strip()
        data = {
            "knowledge_id": md5_int(answer),
            "file_id": md5_int(reference),
            "answer": answer,
            "knowledge_type": knowledge_type,
            "document": reference,
            "chunk_id": chunk_id,
            "chunk_cnt": chunk_cnt,
            "upload_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "knowledge_content": content,
        }
    return {"id": md5_int(content), "data": data}


def ingest_records(bundle: Any, index_name: str, records: List[Dict[str, Any]]) -> int:
    docs: List[Dict[str, Any]] = []
    for rec in records:
        raw = normalize_index_record(rec)
        content = raw["data"]["knowledge_content"]
        emb = bundle.embedding_service.predict([content], max_length=1024)[0]["embedding"]
        seg = bundle.segment_service.predict([content])[0]["segment"]
        docs.append(build_doc(raw, emb, seg))
    bundle.os_service.bulk(index_name=index_name, docs=docs)
    return len(docs)

