"""在给定分词预算下选取完整段落，分散多跳证据并记录字符区间。"""

from collections import deque
from hashlib import blake2b
from itertools import combinations
import math
import random

from .bm25 import normalized


class ContextBudgetError(ValueError):
    """当前上下文预算容不下必要的完整段落。"""


def paragraph_text(p) -> str:
    return f"[{p['title']}]\n{p['text']}\n\n"


def reserved_wiki_title(title) -> bool:
    # 按标题永久预留 10% 的 Wikipedia 文章，用于独立评测。
    digest = blake2b(normalized(title).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % 10 == 0


def paragraph_token_lengths(paragraphs, tokenizer):
    ids = tokenizer([paragraph_text(p) for p in paragraphs], add_special_tokens=False)["input_ids"]
    return map(len, ids)


def supporting_lengths(row, tokenizer, max_tokens):
    paragraphs = row["paragraphs"]
    support = row["supporting_indices"]
    if any(type(j) is not int or not 0 <= j < len(paragraphs) for j in support):
        raise ValueError("supporting paragraph index out of range")
    indices = sorted(set(support))
    sizes = paragraph_token_lengths((paragraphs[j] for j in indices), tokenizer) if indices else ()
    lengths = dict(zip(indices, sizes, strict=True))
    used = sum(lengths.values())
    if used > max_tokens:
        raise ContextBudgetError("supporting paragraphs exceed the context curriculum budget")
    return lengths, used


def select_qa_paragraphs(row, tokenizer, max_tokens, seed):
    selected, used = supporting_lengths(row, tokenizer, max_tokens)
    paragraphs = row["paragraphs"]
    distractors = [j for j in range(len(paragraphs)) if j not in selected]
    random.Random(seed).shuffle(distractors)
    if used < max_tokens and distractors:
        batch_size = len(distractors) if max_tokens == float("inf") else 32
        misses = 0
        for start in range(0, len(distractors), batch_size):
            batch = distractors[start : start + batch_size]
            sizes = paragraph_token_lengths((paragraphs[j] for j in batch), tokenizer)
            for j, size in zip(batch, sizes, strict=True):
                if used + size <= max_tokens:
                    selected[j] = size
                    used += size
                    misses = 0
                else:
                    misses += 1
                if used >= max_tokens or misses >= 16:
                    break
            if used >= max_tokens or misses >= 16:
                break
    if not selected:
        raise ContextBudgetError("no complete QA paragraph fits the context budget")
    return selected


def order_qa_paragraphs(
    selected, support_set, multihop_index, max_chunk_tokens, dispersion_ratio, seed,
):
    if type(dispersion_ratio) not in (int, float) or not 0 <= dispersion_ratio <= 1:
        raise ValueError("dispersion_ratio must be in [0, 1]")
    if type(multihop_index) is not int or multihop_index < 0:
        raise ValueError("multihop_index must be a nonnegative integer")
    quota = math.ceil(multihop_index * dispersion_ratio)
    disperse = math.ceil((multihop_index + 1) * dispersion_ratio) > quota
    rng = random.Random(seed + multihop_index)
    supports = sorted(support_set)
    distractors = sorted(selected.keys() - support_set)
    rng.shuffle(supports)
    rng.shuffle(distractors)
    if len(supports) <= 1:
        order = supports + distractors
        rng.shuffle(order)
        return order
    if disperse:
        slots = [[] for _ in range(len(supports) + 1)]
        gap_sizes = [0] * len(slots)
        gaps = deque(range(1, len(supports)))
        for j in distractors:
            if gaps:
                slot = gaps.popleft()
                gap_sizes[slot] += selected[j]
                if gap_sizes[slot] < max_chunk_tokens:
                    gaps.append(slot)
            else:
                slot = rng.randrange(len(slots))
            slots[slot].append(j)
        for slot in slots:
            rng.shuffle(slot)
        order = []
        for slot, j in zip(slots[:-1], supports, strict=True):
            order.extend(slot)
            order.append(j)
        return order + slots[-1]

    pair = next(
        (
            (a, b) for a, b in combinations(supports, 2)
            if selected[a] + selected[b] <= max_chunk_tokens
        ),
        tuple(supports[:2]),
    )
    units = [pair] + [(j,) for j in supports + distractors if j not in pair]
    rng.shuffle(units)
    return [j for unit in units for j in unit]


def qa_paragraph_order(
    row, tokenizer, max_tokens, seed, dispersion_ratio, multihop_index=0, max_chunk_tokens=512,
):
    """保留支撑段，填入干扰段并按证据分散策略排段。"""
    selected = select_qa_paragraphs(row, tokenizer, max_tokens, seed + multihop_index)
    return order_qa_paragraphs(
        selected, set(row["supporting_indices"]), multihop_index, max_chunk_tokens,
        dispersion_ratio, seed,
    )


def render_ordered_paragraphs(
    paragraphs, order, supporting_indices=(),
) -> tuple[str, dict[int, tuple[int, int]], list[tuple[int, int]]]:
    """按正文顺序记录字符区间 [start, end)，区间不含段尾换行。"""
    parts, spans, supporting_spans = [], {}, []
    support = set(supporting_indices)
    cursor = 0
    for j in order:
        rendered = paragraph_text(paragraphs[j])
        spans[j] = (cursor, cursor + len(rendered.rstrip("\n")))
        if j in support:
            supporting_spans.append(spans[j])
        parts.append(rendered)
        cursor += len(rendered)
    return "".join(parts), spans, supporting_spans
