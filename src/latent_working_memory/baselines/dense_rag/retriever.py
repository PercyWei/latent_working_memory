"""按末位有效 token 的归一化向量检索同一篇文档中的原文块。"""

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from benchmarks.longbench_pro.embedding import last_token_pool


DEFAULT_QUERY_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"


class DenseRetriever:
    def __init__(
        self, model_path, device, batch_size=32, max_length=1024,
        query_instruction=DEFAULT_QUERY_INSTRUCTION, attn_implementation="flash_attention_2",
    ):
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, padding_side="left", local_files_only=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        cuda = self.device.type == "cuda"
        self.model = AutoModel.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.bfloat16 if cuda else torch.float32,
            attn_implementation=attn_implementation if cuda else "eager",
        ).to(self.device).eval()
        self.max_length = min(max_length, self.model.config.max_position_embeddings)

    def format_query(self, query: str) -> str:
        if not self.query_instruction:
            return query
        return f"Instruct: {self.query_instruction}\nQuery: {query}"

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> torch.Tensor:
        batches = []
        with torch.autocast(self.device.type, enabled=False):
            for start in range(0, len(texts), self.batch_size):
                inputs = self.tokenizer(
                    texts[start : start + self.batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_token_type_ids=False,
                    return_tensors="pt",
                ).to(self.device)
                states = self.model(**inputs, use_cache=False).last_hidden_state
                pooled = last_token_pool(states, inputs["attention_mask"])
                batches.append(F.normalize(pooled.float(), p=2, dim=1))
        return torch.cat(batches)

    def index(self, chunks: list[str]) -> torch.Tensor:
        """每篇文档只编码一次，向量行号与原文块下标一致。"""
        return self.encode(chunks).cpu()

    def rank_batch(self, indices, queries) -> list[tuple[list[int], None]]:
        """同批问题一起编码，逐题复用对应的 CPU 文档向量。"""
        vectors = self.encode([self.format_query(query) for query in queries]).cpu()
        return [
            ((index @ vector).argsort(descending=True, stable=True).tolist(), None)
            for index, vector in zip(indices, vectors, strict=True)
        ]
