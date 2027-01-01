"""对现成的生成式压缩槽做只读检索与稀疏重放。"""

import os

import torch

from .. import experiment_artifact_root

ROOT = experiment_artifact_root("exp10_slot_retrieval")


def require_single_gpu() -> str:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA GPU")
    return os.environ.get("CUDA_VISIBLE_DEVICES", "")


def decode_batch_size(method: str, size: int | None = None) -> int:
    if size is None:
        return 64 if method in ("lclm", "pisco", "cocom") else 32
    if size < 1:
        raise ValueError("decode batch size must be positive")
    return size
