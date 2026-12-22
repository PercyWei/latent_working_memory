"""通过本地嵌入模型计算 LongBench Pro 摘要的语义相似度。"""

from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from latent_working_memory.benchmark_defaults import (
    LONGBENCH_PRO_EMBEDDING_MAX_TOKENS, LONGBENCH_PRO_EMBEDDING_MODEL,
)


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """取各序列最后一个有效 token 的隐状态。"""
    if attention_mask[:, -1].sum() == attention_mask.shape[0]:
        return last_hidden_states[:, -1]
    rows = torch.arange(last_hidden_states.shape[0], device=last_hidden_states.device)
    return last_hidden_states[rows, attention_mask.sum(dim=1) - 1]


def resolve_default_embedding_model_path() -> Path:
    return Path.home() / "models" / Path(LONGBENCH_PRO_EMBEDDING_MODEL).name


def require_embedding_model_path(path) -> Path:
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(
            f"LongBench Pro embedding model directory missing: {path}. "
            f"Run hf download {LONGBENCH_PRO_EMBEDDING_MODEL} --local-dir {path}"
        )
    return path


class TransformersEmbeddingScorer:
    def __init__(self, model_path, device=None, batch_size=8, attn_implementation=None):
        path = require_embedding_model_path(model_path)
        if batch_size <= 0:
            raise ValueError("embedding batch size must be positive")
        self.batch_size = batch_size
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        use_cuda = self.device.type == "cuda"
        dtype = torch.bfloat16 if use_cuda else torch.float32
        if attn_implementation is None:
            attn_implementation = "flash_attention_2" if use_cuda else "eager"

        self.tokenizer = AutoTokenizer.from_pretrained(
            path, padding_side="left", local_files_only=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = (
            AutoModel.from_pretrained(
                path,
                torch_dtype=dtype,
                attn_implementation=attn_implementation,
                local_files_only=True,
            )
            .to(self.device)
            .eval()
        )
        limits = (
            self.tokenizer.model_max_length, self.model.config.max_position_embeddings,
            LONGBENCH_PRO_EMBEDDING_MAX_TOKENS,
        )
        self.max_length = min(limit for limit in limits if isinstance(limit, int) and limit > 0)

    @torch.inference_mode()
    def encode(self, texts, batch_size=None) -> torch.Tensor:
        if batch_size is None:
            batch_size = self.batch_size
        if batch_size <= 0:
            raise ValueError("embedding batch size must be positive")
        batches = []
        with torch.autocast(self.device.type, enabled=False):
            for start in range(0, len(texts), batch_size):
                inputs = self.tokenizer(
                    texts[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_token_type_ids=False,
                    return_tensors="pt",
                ).to(self.device)
                states = self.model(**inputs, use_cache=False).last_hidden_state
                pooled = last_token_pool(states, inputs["attention_mask"])
                batches.append(F.normalize(pooled.float(), p=2, dim=1).cpu())
        return torch.cat(batches)

    def max_cosine_similarity(self, references, prediction) -> float:
        embeddings = self.encode([*references, prediction])
        similarities = embeddings[:-1] @ embeddings[-1]
        return similarities.max().clamp(-1.0, 1.0).item()


def load_embedding_scorer(model_path, device=None, batch_size=8, attn_implementation=None):
    return TransformersEmbeddingScorer(model_path, device, batch_size, attn_implementation)
