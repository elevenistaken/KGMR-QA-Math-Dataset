import math
from typing import Any, Dict, List, Optional, Tuple

import requests
from openai import OpenAI


class BaseHTTPModel:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config

    def _post(
        self,
        payload: Dict[str, Any],
        *,
        url: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        response = requests.post(
            url or self.config["url"],
            json=payload,
            headers=headers,
            timeout=self.config.get("timeout", 30),
        )
        response.raise_for_status()
        return response.json()


class SegmentService(BaseHTTPModel):
    def predict(self, texts: List[str]) -> List[Dict[str, Any]]:
        url = str(self.config.get("url", "")).lower()
        if url.startswith("local://") or url.startswith("jieba://"):
            import jieba

            return [{"segment": [t for t in jieba.lcut(text) if t.strip()], "index": i} for i, text in enumerate(texts)]
        data = self._post({"model": self.config["model"], "texts": texts})
        return data["result"]["data"]


class EmbeddingService(BaseHTTPModel):
    def predict(self, texts: List[str], max_length: int) -> List[Dict[str, Any]]:
        payload = {
            "model": self.config["model"],
            "texts": texts,
            "max_length": min(max_length, int(self.config.get("max_length", max_length))),
        }
        data = self._post(payload)
        if data.get("code") == "000000":
            return data["result"]["data"]
        if isinstance(data.get("embeddings"), list):
            return [{"index": i, "embedding": emb} for i, emb in enumerate(data["embeddings"])]
        raise RuntimeError(f"invalid embedding response: {data}")


class RerankerService(BaseHTTPModel):
    """
    Reranker service with three backends:
    - legacy_http: existing HTTP format {"result": {"data": [...]}}
    - qwen3_vllm_yesno: official yes/no scoring logic via vLLM completions API
    - vllm_openai_rerank: OpenAI-compatible /v1/rerank endpoint
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.backend = str(config.get("backend", "legacy_http")).strip().lower()
        self._tokenizer = None
        self._suffix = (
            config.get("suffix")
            or "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def _resolve_vllm_completions_url(self) -> str:
        base_url = str(self.config.get("url", "")).strip()
        if not base_url:
            raise ValueError("reranker.url is required for qwen3_vllm_yesno backend")
        if base_url.rstrip("/").endswith("/completions"):
            return base_url
        return f"{base_url.rstrip('/')}/completions"

    def _resolve_openai_rerank_url(self) -> str:
        base_url = str(self.config.get("url", "")).strip()
        if not base_url:
            raise ValueError("reranker.url is required for vllm_openai_rerank backend")
        if base_url.rstrip("/").endswith("/rerank"):
            return base_url
        return f"{base_url.rstrip('/')}/rerank"

    def _build_auth_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = str(self.config.get("api_key", "")).strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _get_tokenizer(self):
        if self._tokenizer is None:
            tokenizer_name = (
                str(self.config.get("tokenizer", "")).strip()
                or str(self.config.get("tokenizer_model", "")).strip()
                or str(self.config.get("model", "")).strip()
            )
            if not tokenizer_name:
                raise ValueError(
                    "reranker.tokenizer or reranker.model must be provided for qwen3_vllm_yesno backend"
                )

            tokenizer_cls = None
            import_errors: list[str] = []

            # modelscope 兼容：不同版本的 AutoTokenizer 入口不一致
            try:
                from modelscope import AutoTokenizer as _MSTokenizer

                tokenizer_cls = _MSTokenizer
            except Exception as e:
                import_errors.append(f"modelscope.AutoTokenizer: {e}")

            if tokenizer_cls is None:
                try:
                    from modelscope.models import AutoTokenizer as _MSModelsTokenizer

                    tokenizer_cls = _MSModelsTokenizer
                except Exception as e:
                    import_errors.append(f"modelscope.models.AutoTokenizer: {e}")

            # 最后回退到 transformers，降低对 modelscope 版本的耦合
            if tokenizer_cls is None:
                try:
                    from transformers import AutoTokenizer as _HFTokenizer

                    tokenizer_cls = _HFTokenizer
                except Exception as e:
                    import_errors.append(f"transformers.AutoTokenizer: {e}")

            if tokenizer_cls is None:
                raise ImportError(
                    "No available AutoTokenizer backend for reranker. "
                    "Tried modelscope and transformers. Details: "
                    + " | ".join(import_errors)
                )

            self._tokenizer = tokenizer_cls.from_pretrained(tokenizer_name, trust_remote_code=True)
            self._tokenizer.padding_side = "left"
            self._tokenizer.pad_token = self._tokenizer.eos_token
        return self._tokenizer

    def _format_instruction(
        self,
        instruction: str,
        query: str,
        doc: str,
    ) -> List[Dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "Judge whether the Document meets the requirements based on the Query and "
                    'the Instruct provided. Note that the answer can only be "yes" or "no".'
                ),
            },
            {
                "role": "user",
                "content": f"<Instruct>: {instruction}\n\n<Query>: {query}\n\n<Document>: {doc}",
            },
        ]

    def _process_inputs(
        self,
        pairs: List[Tuple[str, str]],
        instruction: str,
        max_length: int,
        suffix_tokens: List[int],
    ) -> List[List[int]]:
        tokenizer = self._get_tokenizer()
        messages = [
            self._format_instruction(instruction, query, doc)
            for query, doc in pairs
        ]
        messages = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        return [prompt_ids[:max_length] + suffix_tokens for prompt_ids in messages]

    @staticmethod
    def _pick_logprob(final_logits: Dict[str, float], candidates: List[str]) -> Optional[float]:
        for token_text in candidates:
            if token_text in final_logits:
                return final_logits[token_text]
        return None

    def _predict_qwen3_vllm_yesno(
        self,
        query: str,
        documents: List[str],
        max_length: int,
    ) -> List[Dict[str, Any]]:
        tokenizer = self._get_tokenizer()
        instruction = str(
            self.config.get(
                "instruction",
                "Given a web search query, retrieve relevant passages that answer the query",
            )
        )
        suffix_tokens = tokenizer.encode(self._suffix, add_special_tokens=False)
        true_token = tokenizer("yes", add_special_tokens=False).input_ids[0]
        false_token = tokenizer("no", add_special_tokens=False).input_ids[0]

        pairs = [(query, doc) for doc in documents]
        prompts = self._process_inputs(
            pairs,
            instruction,
            max_length=max(1, max_length - len(suffix_tokens)),
            suffix_tokens=suffix_tokens,
        )
        url = self._resolve_vllm_completions_url()
        headers = self._build_auth_headers()

        scores: List[Dict[str, Any]] = []
        for idx, prompt_ids in enumerate(prompts):
            prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=False)
            payload = {
                "model": self.config["model"],
                "prompt": prompt_text,
                "temperature": 0,
                "max_tokens": 1,
                "logprobs": 20,
                "allowed_token_ids": [true_token, false_token],
            }
            data = self._post(payload, url=url, headers=headers)
            choices = data.get("choices", [])
            if not choices:
                raise RuntimeError(f"invalid reranker response: {data}")
            first_choice = choices[0]
            top_logprobs = first_choice.get("logprobs", {}).get("top_logprobs", [])
            final_logits: Dict[str, float] = (
                top_logprobs[0] if top_logprobs and isinstance(top_logprobs[0], dict) else {}
            )

            true_logit = self._pick_logprob(final_logits, ["yes", " yes"])
            false_logit = self._pick_logprob(final_logits, ["no", " no"])
            if true_logit is None:
                true_logit = -10.0
            if false_logit is None:
                false_logit = -10.0

            true_score = math.exp(true_logit)
            false_score = math.exp(false_logit)
            score = true_score / (true_score + false_score)
            scores.append({"index": idx, "relevance_score": score})

        return scores

    def _predict_openai_rerank(
        self,
        query: str,
        documents: List[str],
        max_length: int,
    ) -> List[Dict[str, Any]]:
        _ = max_length
        url = self._resolve_openai_rerank_url()
        headers = self._build_auth_headers()
        payload = {
            "model": self.config["model"],
            "query": query,
            "documents": documents,
        }
        data = self._post(payload, url=url, headers=headers)
        results = data.get("results", [])
        out: List[Dict[str, Any]] = []
        for row in results:
            if not isinstance(row, dict):
                continue
            try:
                idx = int(row.get("index", -1))
                score = float(row.get("relevance_score", 0.0))
            except Exception:
                continue
            if idx < 0:
                continue
            out.append({"index": idx, "relevance_score": score})
        return out

    def predict(self, query: str, documents: List[str], max_length: int) -> List[Dict[str, Any]]:
        if self.backend == "qwen3_vllm_yesno":
            return self._predict_qwen3_vllm_yesno(
                query=query,
                documents=documents,
                max_length=max_length,
            )
        if self.backend in {"vllm_openai_rerank", "openai_rerank"}:
            return self._predict_openai_rerank(
                query=query,
                documents=documents,
                max_length=max_length,
            )

        payload = {
            "model": self.config["model"],
            "query": query,
            "documents": documents,
            "max_length": max_length,
        }
        data = self._post(payload, headers=self._build_auth_headers())
        return data["result"]["data"]


class LLMService:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.client = OpenAI(api_key=config["api_key"], base_url=config["url"])
        self.model = config["model"]

    def chat(
        self,
        prompt: str,
        system: str,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> Dict[str, Any]:
        messages = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return {
            "text": completion.choices[0].message.content or "",
            "usage": {
                "prompt_tokens": completion.usage.prompt_tokens,
                "completion_tokens": completion.usage.completion_tokens,
                "total_tokens": completion.usage.total_tokens,
            },
        }

