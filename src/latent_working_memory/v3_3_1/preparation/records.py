"""本地语料读写与数据来源边界。"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import blake2b
from itertools import islice
import json
from pathlib import Path
import random
import re

from latent_working_memory.data_preparation.cleaning.common import (
    atomic_output as atomic_output,
    separate_output as separate_output,
    write_row as write_row,
)

from .bm25 import normalized


def paragraph_text(p):
    return f"[{p['title']}]\n{p['text']}\n\n"


def read_rows(path, split=None):
    path = Path(path)
    markers = set(re.split(r"[^a-z0-9]+", path.stem.casefold()))
    if split is not None:
        forbidden = {
            "train": {"test", "validation", "dev"},
            "dev": {"test", "train"},
            "test": {"train", "validation", "dev"},
        }
        if split not in forbidden:
            raise ValueError(f"unknown split: {split!r}")
        if not markers & {"train", "test", "validation", "dev"}:
            markers.add(path.parent.name.casefold())
        if markers & forbidden[split]:
            raise ValueError(f"{path} conflicts with requested {split} split")
    with path.open(encoding="utf-8") as stream:
        # MuSiQue / Wikipedia / FineWeb 使用 JSONL，HotpotQA 与 2Wiki 官方发布 JSON 数组。
        rows = json.load(stream) if path.suffix == ".json" else (json.loads(s) for s in stream)
        for row in rows:
            actual = row.get("split", split)
            if actual == "validation":
                actual = "dev"
            if split is not None and actual != split:
                raise ValueError(f"unexpected {actual!r} split in {path}, expected {split!r}")
            yield row


def batches(items, size):
    items = iter(items)
    while batch := list(islice(items, size)):
        yield batch


def prefetch(items, prepare, size):
    """按输入顺序返回 CPU 预处理结果，最多预取 size 条。"""
    items = iter(items)
    try:
        first = next(items)
    except StopIteration:
        return
    # Fast tokenizer 首次编码可能重置 padding 和 truncation 设置。
    first = prepare(first)
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = deque(executor.submit(prepare, item) for item in islice(items, size))
        yield first
        del first
        for item in items:
            result = pending.popleft().result()
            pending.append(executor.submit(prepare, item))
            yield result
        while pending:
            yield pending.popleft().result()


def sample_rows(rows, limit, seed):
    """水库抽样，返回原始顺序的样本。"""
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    if not limit:
        return []
    rng = random.Random(seed)
    sample = []
    for i, row in enumerate(rows):
        if i < limit:
            sample.append((i, row))
        elif (pick := rng.randrange(i + 1)) < limit:
            sample[pick] = (i, row)
    return [row for _, row in sorted(sample)]


def reserved_wiki_title(title):
    # 按标题永久预留 10% 的 Wikipedia 文章，用于独立评测。
    digest = blake2b(normalized(title).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % 10 == 0


def wikipedia_row(row):
    source = str(row.get("source", "wikipedia")).casefold()
    if "wiki" not in source or "fineweb" in source or not row["title"].strip():
        raise ValueError("expected a titled Wikipedia source passage")
    return {"title": row["title"].strip(), "text": row["text"].strip()}
