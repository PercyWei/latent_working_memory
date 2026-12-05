"""纯文本边界感知切分与实际混合视图压缩率。"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from .config import _integer


@dataclass(frozen=True)
class Chunk:
    token_ids: tuple[int, ...]
    char_start: int | None = None
    char_end: int | None = None

    def __post_init__(self):
        if not isinstance(self.token_ids, tuple) or not 1 <= len(self.token_ids) <= 512:
            raise ValueError("token_ids must be a tuple of 1 to 512 tokens")
        if any(type(token) is not int or token < 0 for token in self.token_ids):
            raise ValueError("token IDs must be nonnegative integers")
        if (self.char_start is not None or self.char_end is not None) and (
            type(self.char_start) is not int
            or type(self.char_end) is not int
            or not 0 <= self.char_start <= self.char_end
        ):
            raise ValueError("character offsets must be both None or satisfy 0 <= char_start <= char_end")


def _tokenize_with_offsets(text, tokenizer):
    if not text:
        return [], []
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    except TypeError:
        pass
    else:
        offsets = encoded.get("offset_mapping")
        if offsets is not None:
            return encoded["input_ids"], offsets

    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) == len(text.encode("utf-8")):
        return ids, [(i, i + 1) for i, char in enumerate(text) for _ in char.encode("utf-8")]
    if len(ids) == len(text):
        return ids, [(i, i + 1) for i in range(len(text))]
    raise TypeError("tokenizer must provide offsets or emit one token per UTF-8 byte or character")


def _sentence_boundary(text, cut_char, start_char):
    if cut_char <= start_char:
        return False
    if text[cut_char - 1] == "\n":
        return True
    i = cut_char
    while i > start_char and text[i - 1] in " \t":
        i -= 1
    while i > start_char and text[i - 1] in "\"'”’)]}）】【》」』":
        i -= 1
    return i > start_char and (
        text[i - 1] in "。！？"
        or (
            text[i - 1] in ".!?"
            and (cut_char == len(text) or text[cut_char].isspace() or i < cut_char)
        )
    )


def chunk_text(
    text: str,
    tokenizer,
    max_chunk_tokens: int = 512,
    min_chunk_tokens: int | None = None,
    max_tokens: int | None = None,
) -> list[Chunk]:
    """对整段文本一次分词，优先在句子边界切块，记录原文字符区间。"""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    _integer("max_chunk_tokens", max_chunk_tokens, 1, 512)
    if min_chunk_tokens is None:
        min_chunk_tokens = max(1, (max_chunk_tokens * 7) // 8)
    _integer("min_chunk_tokens", min_chunk_tokens, 1, max_chunk_tokens)
    if max_tokens is not None:
        _integer("max_tokens", max_tokens)

    ids, offsets = _tokenize_with_offsets(text, tokenizer)
    if max_tokens is not None and len(ids) > max_tokens:
        limit = max_tokens
        # 若首字符已超过预算，仍保留一个 token。
        while limit > 1 and offsets[limit - 1][1] > offsets[limit][0]:
            limit -= 1
        ids, offsets = ids[:limit], offsets[:limit]

    chunks = []
    pos, n = 0, len(ids)
    while pos < n:
        start_char = offsets[pos][0]
        cut = min(pos + max_chunk_tokens, n)
        if cut < n:
            word_cut = None
            for k in range(cut, pos + min_chunk_tokens - 1, -1):
                cut_char = offsets[k - 1][1]
                if cut_char > offsets[k][0]:
                    continue
                if _sentence_boundary(text, cut_char, start_char):
                    cut = k
                    break
                if word_cut is None and (
                    (
                        cut_char > 0
                        and (text[cut_char - 1].isspace() or text[cut_char - 1] in ",;:，；：、")
                    )
                    or (cut_char < len(text) and text[cut_char].isspace())
                ):
                    word_cut = k
            else:
                if word_cut is not None:
                    cut = word_cut
                else:
                    while cut > pos and offsets[cut - 1][1] > offsets[cut][0]:
                        cut -= 1
                    if cut == pos:
                        cut = pos + max_chunk_tokens
        chunks.append(Chunk(tuple(ids[pos:cut]), start_char, offsets[cut - 1][1]))
        pos = cut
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
    return sum(len(chunk.token_ids) for chunk in chunks) / (visible + id_tokens + extra_tokens)
