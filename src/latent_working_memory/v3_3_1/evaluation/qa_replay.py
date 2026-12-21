"""固定已保存的 QA 轨迹，按原题号重建输入和预填记忆。"""

import argparse
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import torch
import torch.distributed as dist

from ..config import config_from_dict
from ..preparation.records import read_rows
from ._common import load_eval_model
from .qa import musique_batches
from .qa_documents import DOCUMENT_FILES, document_batches


def checkpoint_config(summary):
    checkpoint = summary["checkpoint"]
    state = torch.load(checkpoint["path"], map_location="cpu", weights_only=False, mmap=True)
    config = config_from_dict(state["config"])
    saved = summary["config"]
    if (state["step"] != checkpoint["step"] or config.stage != checkpoint["stage"]
            or config.seed != saved["seed"] or config.model_name_or_path != saved["model_name_or_path"]
            or any(asdict(getattr(config.model, k)) != saved[k] for k in ("encoding", "wrapping", "expansion"))):
        raise ValueError(f"checkpoint and evaluation config differ: {checkpoint['path']}")
    return config


def musique_replay_batches(args, path, config, tokenizer, indices=None, rank=0, world=1):
    # 扩长版排段使用 seed + 原始行号，不能在筛题或分卡后重新编号。
    items = enumerate(islice(read_rows(path), args.max_samples))
    if indices is not None:
        items = ((i, row) for i, row in items if i in indices)
    return musique_batches(islice(items, rank, None, world), args, tokenizer, config)


def check_sample(detail, row, sample):
    references = row["references"] if "references" in row else [row["answer"], *row.get("answer_aliases", [])]
    fields = ("id", "source", "question")
    if "document_id" in detail:
        fields += ("document_id", "group")
    if (any(detail[k] != row[k] for k in fields)
            or detail["references"] != list(references) or detail["num_chunks"] != len(sample["chunks"])
            or detail["evidence_sets"] != sample["evidence_sets"]
            or detail["evidence_chunks"] != sorted(sample["evidence"])):
        raise ValueError(f"input changed for {detail['id']}")


def replay_batches(summary, details, indices, batch_size, device):
    """在原始全量题号空间分卡，仅编码指定样本，文档问答共享预填结果。"""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    args = argparse.Namespace(benchmark=summary["benchmark"], **summary["inputs"])
    args.batch_size = batch_size
    checkpoint = summary["checkpoint"]
    model, tokenizer, config, step = load_eval_model(checkpoint["path"], device, (checkpoint["stage"],))
    if step != checkpoint["step"]:
        raise ValueError("QA checkpoint step changed")
    path = Path(args.data)
    if args.benchmark in DOCUMENT_FILES:
        work = document_batches(args, path, model, tokenizer, rank, world, indices)
    else:
        work = (
            (batch, None)
            for batch in musique_replay_batches(args, path, config, tokenizer, indices, rank, world)
        )
    for batch, memories in work:
        for i, row, sample in batch:
            check_sample(details[i], row, sample)
        if memories is None:
            samples = [sample for _, _, sample in batch]
            coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
            memories = model.prefill_memory_batch(samples, coarse)
            del coarse
        yield model, tokenizer, batch, memories
        del memories
