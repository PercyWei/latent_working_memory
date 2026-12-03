"""保留原始长度的边界感知切分与多跳 QA 段落交错。"""

import math
import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    token_ids: tuple[int, ...]
    raw_token_count: int

    def __post_init__(self):
        if not isinstance(self.token_ids, tuple) or not 1 <= len(self.token_ids) <= 512:
            raise ValueError("token_ids must be a tuple of 1 to 512 tokens")
        if any(type(token) is not int or token < 0 for token in self.token_ids):
            raise ValueError("token IDs must be nonnegative integers")
        if type(self.raw_token_count) is not int or not 1 <= self.raw_token_count <= len(
            self.token_ids
        ):
            raise ValueError("raw_token_count must count original tokens within the chunk")


def chunk_document(
    paragraphs: Sequence[Sequence[int]],
    max_chunk_tokens: int = 512,
    continuation_header: Sequence[int] = (),
) -> list[Chunk]:
    """切分单篇文档或单次会话。段落保留原始分隔符，续块复用已编码的短标题或会话日期头。"""
    header = tuple(continuation_header)
    limit = max_chunk_tokens
    if type(limit) is not int or not 1 <= limit <= 512:
        raise ValueError("max_chunk_tokens must be an integer in [1, 512]")
    if len(header) >= limit:
        raise ValueError("continuation header must leave room for original tokens")
    chunks = []
    body = []

    def flush():
        prefix = header if chunks else ()
        chunks.append(Chunk(prefix + tuple(body), len(body)))
        body.clear()

    for paragraph in paragraphs:
        if not paragraph:
            continue
        capacity = limit - (len(header) if chunks else 0)
        if body and len(body) + len(paragraph) > capacity:
            flush()
        # 只有单个段落不能放入空块时才拆开该段。
        offset = 0
        while offset < len(paragraph):
            capacity = limit - (len(header) if chunks else 0) - len(body)
            take = min(capacity, len(paragraph) - offset)
            body.extend(paragraph[offset : offset + take])
            offset += take
            if offset < len(paragraph):
                flush()
    if body:
        flush()
    return chunks


def honest_ecr(
    chunks: Sequence[Chunk],
    expanded: Collection[int],
    coarse_tokens: int,
    id_tokens: int = 0,
    extra_tokens: int = 0,
    wrap_fine: bool = True,
) -> float:
    """原始历史长度除以实际混合视图长度，调用方传入可见编号和额外上下文的 token 数。"""
    if not chunks or type(coarse_tokens) is not int or coarse_tokens <= 0:
        raise ValueError("ECR requires a nonempty history and a positive coarse width")
    if any(type(n) is not int or n < 0 for n in (id_tokens, extra_tokens)):
        raise ValueError("token overhead must be a nonnegative integer")
    if any(type(j) is not int or not 0 <= j < len(chunks) for j in expanded):
        raise ValueError("expanded chunk index out of bounds")
    if type(wrap_fine) is not bool:
        raise ValueError("wrap_fine must be a boolean")
    fine_extra = 2 * int(wrap_fine)
    visible = sum(
        len(chunk.token_ids) + fine_extra if j in expanded else coarse_tokens
        for j, chunk in enumerate(chunks)
    )
    return sum(chunk.raw_token_count for chunk in chunks) / (visible + id_tokens + extra_tokens)


def pack_multihop(
    paragraphs: Sequence[Sequence[int]],
    supporting_para_indices: Collection[int],
    multihop_index: int,
    max_chunk_tokens: int = 512,
    dispersion_ratio: float = 0.9,
    seed: int = 0,
    paragraph_to_chunk: dict[int, int] | None = None,
) -> tuple[list[Chunk], set[int]]:
    """按多跳样本从零开始的连续序号分配分散配额，返回重排后的块及其真值证据索引。"""
    limit = max_chunk_tokens
    if type(limit) is not int or not 1 <= limit <= 512:
        raise ValueError("max_chunk_tokens must be an integer in [1, 512]")
    if type(dispersion_ratio) not in (int, float) or not 0 <= dispersion_ratio <= 1:
        raise ValueError("dispersion_ratio must be in [0, 1]")
    if not paragraphs or any(not 1 <= len(p) <= limit for p in paragraphs):
        raise ValueError("each complete paragraph must fit in one chunk")
    if type(multihop_index) is not int or multihop_index < 0:
        raise ValueError("multihop_index must be a nonnegative integer")
    supports = set(supporting_para_indices)
    if any(type(i) is not int or not 0 <= i < len(paragraphs) for i in supports):
        raise ValueError("supporting paragraph index out of bounds")
    rng = random.Random(seed + multihop_index)
    order = list(range(len(paragraphs)))
    rng.shuffle(order)
    quota = math.ceil(multihop_index * dispersion_ratio)
    disperse = math.ceil((multihop_index + 1) * dispersion_ratio) > quota
    units = [(i,) for i in order]
    if not disperse and len(supports) > 1:
        # 保留两段可自然同块的完整证据，再与其他段落交错。
        shuffled_supports = [i for i in order if i in supports]
        pair = next(
            (
                (i, j)
                for a, i in enumerate(shuffled_supports)
                for j in shuffled_supports[a + 1 :]
                if len(paragraphs[i]) + len(paragraphs[j]) <= limit
            ),
            None,
        )
        if pair is not None:
            units = [pair if i == pair[0] else (i,) for i in order if i != pair[1]]

    chunks, evidence_chunks = [], set()
    body = []
    for unit in units:
        is_support = any(i in supports for i in unit)
        size = sum(len(paragraphs[i]) for i in unit)
        if len(body) + size > limit or (disperse and is_support and len(chunks) in evidence_chunks):
            chunks.append(Chunk(tuple(body), len(body)))
            body.clear()
        if is_support:
            evidence_chunks.add(len(chunks))
        for i in unit:
            if paragraph_to_chunk is not None:
                paragraph_to_chunk[i] = len(chunks)
            body.extend(paragraphs[i])
    chunks.append(Chunk(tuple(body), len(body)))
    return chunks, evidence_chunks
