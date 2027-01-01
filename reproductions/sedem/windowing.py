"""整篇分词并按固定窗口切块。证据坐标基于拼接后正文，右边界不包含在内。"""

from dataclasses import dataclass
import re


def split_longalpaca(context, instruction):
    """书摘、双论文的正文内也会出现 Question:，以模板的正文结束标记为准。"""
    end = re.search(r"Now the (?:material|second paper) ends\.", instruction)
    if end:
        # 已拆开的样本可能在正文内部的 Question: 处提前切分。
        prefix = instruction[:end.start()].strip()
        context = f"{context}\nQuestion: {prefix}" if context else prefix
        question = instruction[end.end():]
    elif context:
        return context, instruction
    else:
        # 单论文后面可能附有审稿指南，将指南保留在问题中。
        parts = re.split(r"Now the (?:paper|review guideline) ends\.", instruction, maxsplit=1)
        if len(parts) != 2:
            parts = re.split(r"\n\s*Question:", instruction, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 2:
            return "", instruction
        context, question = parts
    return context.strip(), re.sub(r"^\s*Question:", "", question, flags=re.IGNORECASE).strip()


@dataclass(frozen=True)
class WindowedDocument:
    ids: list[int]
    lengths: list[int]
    supporting_blocks: list[int]


def _document_and_spans(record):
    if "paragraphs" in record:
        paragraphs = record["paragraphs"]
        if not isinstance(paragraphs, list) or not all(isinstance(p, str) for p in paragraphs):
            raise ValueError("paragraphs must be a list of strings")
        text = "\n\n".join(paragraphs)
    else:
        text = record.get("context", record.get("text"))
        if not isinstance(text, str):
            raise ValueError("expected text, context or paragraphs")
    spans = []
    for start, end in record.get("supporting_spans", []):
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ValueError("supporting_spans must be nonempty [start, end) character spans")
        spans.append((start, end))
    indices = record.get("supporting_indices", [])
    if indices:
        if "paragraphs" not in record:
            paragraphs = text.split("\n\n")
        ranges = []
        start = 0
        for paragraph in paragraphs:
            end = start + len(paragraph)
            ranges.append((start, end))
            start = end + 2
        for index in indices:
            if type(index) is not int or not 0 <= index < len(ranges):
                raise ValueError("supporting_indices must index paragraphs from zero")
            spans.append(ranges[index])
    if not spans and record.get("answer"):
        spans = [m.span() for m in re.finditer(re.escape(record["answer"]), text)]
    return text, sorted(spans)


def window_document(tokenizer, record, segment_length=128, max_length=None):
    if segment_length <= 0 or (max_length is not None and max_length <= 0):
        raise ValueError("segment_length and max_length must be positive")
    text, spans = _document_and_spans(record)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=bool(spans))
    ids = encoded["input_ids"][:max_length]
    if not ids:
        raise ValueError("SeDeM requires a nonempty document")
    lengths = [min(segment_length, len(ids) - i) for i in range(0, len(ids), segment_length)]
    supporting = set()
    if spans:
        # 一个 token 可跨段，一个证据区间也可跨窗。逐个区间和 token 扫描，不重复分词。
        span = 0
        for i, (left, right) in enumerate(encoded["offset_mapping"][:len(ids)]):
            while span < len(spans) and spans[span][1] <= left:
                span += 1
            if span == len(spans):
                break
            if left < right and spans[span][0] < right:
                supporting.add(i // segment_length)
    return WindowedDocument(ids, lengths, sorted(supporting))
