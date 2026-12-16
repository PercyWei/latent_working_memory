"""行为评测与诊断实验共用的分片、输入元数据与产物写入。"""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import torch

from benchmarks.longmemeval.data import load_longmemeval

from .build_subset import assemble_sessions
from .probe import _lm


def resolve_devices() -> list[str]:
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or "LOCAL_RANK" in os.environ:
        raise ValueError("launch directly with CUDA_VISIBLE_DEVICES, without torchrun")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return [str(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    if not visible.strip():
        return []
    devices = [device.strip() for device in visible.split(",")]
    if not all(devices) or len(set(devices)) != len(devices):
        raise ValueError("CUDA_VISIBLE_DEVICES must contain distinct nonempty devices")
    return devices


def shard_questions(question_ids: list[str], workers: int) -> list[list[str]]:
    if workers < 1:
        raise ValueError("workers must be positive")
    return [question_ids[rank::workers] for rank in range(min(workers, len(question_ids)))]


def split_folds(answerable_ids, guard_ids, session_hashes_by_id):
    """同源题按题干交替入折，其余题按各题群的原顺序补齐两折。"""
    ids = set(answerable_ids) | set(guard_ids)
    pairs = sorted(qid for qid in ids if f"{qid}_abs" in ids)
    folds = [[], []]
    for i, stem in enumerate(pairs):
        folds[i % 2].extend((stem, f"{stem}_abs"))
    paired = set(folds[0] + folds[1])
    for group in (answerable_ids, guard_ids):
        counts = [len(set(group).intersection(fold)) for fold in folds]
        for qid in group:
            if qid not in paired:
                fold = 0 if counts[0] <= counts[1] else 1
                folds[fold].append(qid)
                counts[fold] += 1
    hashes = [{digest for qid in fold for digest in session_hashes_by_id[qid]} for fold in folds]
    return folds, hashes[0] & hashes[1]


def intervals(positions: torch.Tensor) -> list[tuple[int, int]]:
    """将严格升序的位置压成互不相交的左闭右开区间。"""
    if not len(positions):
        return []
    breaks = (torch.where(positions.diff() != 1)[0] + 1).tolist()
    return [
        (int(positions[start]), int(positions[end - 1]) + 1)
        for start, end in zip([0, *breaks], [*breaks, len(positions)], strict=True)
    ]


def context_metadata(history, variant, region_tokens) -> dict:
    tokens = len(history.slots)
    soft_tokens = region_tokens["evidence_soft"] if variant == "text" else tokens
    return {
        **history.metadata,
        "history_tokens": tokens,
        "soft_tokens": 0 if history.metadata.get("mode") == "full_context" else soft_tokens,
        "effective_compression_ratio": history.metadata["encoder_tokens"] / tokens,
    }


def backend_info(backend) -> dict:
    return {
        "dtype": str(backend.decoder.get_input_embeddings().weight.dtype).removeprefix("torch."),
        "prefix_attention": _lm(backend.decoder).config._attn_implementation,
    }


def longmemeval_assembler(benchmark_data, questions, source, position="chronological"):
    oracle, full = (
        {
            sample.id: sample for sample in load_longmemeval(split, benchmark_data)
            if sample.id in questions
        }
        for split in ("longmemeval_oracle", "longmemeval_s_cleaned")
    )

    def assemble(qid, distractors):
        return assemble_sessions(
            oracle[qid], full[qid], questions[qid], distractors, position=position, source=source,
        )

    return assemble


def format_timestamp_shanghai() -> str:
    try:
        zone = ZoneInfo("Asia/Shanghai")
    except ZoneInfoNotFoundError:
        zone = timezone(timedelta(hours=8))
    return datetime.now(zone).strftime("%Y%m%d %H:%M:%S Asia/Shanghai")


def write_markdown_report(path: Path, title_prefix: str, body: str) -> None:
    now = format_timestamp_shanghai()
    title = f"# {now[:8]}_{title_prefix}"
    created = f"创建时间：{now}"
    if path.exists():
        title, created, _, previous = path.read_text(encoding="utf-8").split("\n\n", 3)
        if body == previous:
            return
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text(f"{title}\n\n{created}\n\n最后修订时间：{now}\n\n{body}", encoding="utf-8")
    temporary.replace(path)


def save_state(path: Path, state) -> None:
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)
