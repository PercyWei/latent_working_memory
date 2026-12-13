"""软记忆的区间、读端拼接、证据剥离及定长文本替换。"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class SoftHistory:
    slots: torch.Tensor  # [memory_tokens, hidden_size]，已处于解码器嵌入空间
    evidence_spans: dict[int, tuple[int, int]]  # 每场核心会话占用的槽，允许边界共槽
    distractor_ids: list[int]  # 同一题选入干扰会话的普通正文 token，使用读端词表
    metadata: dict

    def session_position_spans(self):
        """分区统计须覆盖所有物理位置。纯文本中独立分隔符归前一场，正文区间保持原值。"""
        spans = self.metadata["session_slot_spans"]
        if self.metadata.get("mode") != "full_context":
            return spans
        ranges = session_slot_spans(spans.values(), len(self.slots), 1, left_padded=False)
        return dict(zip(spans, ranges, strict=True))


def session_tokenization(tokenizer, texts, writer_eos_id=None):
    """整篇分词后按 offset 反查各会话。仅 SDCC 使用写端特殊标记和末尾 EOS。"""
    text = "\n\n".join(texts)
    encoded = tokenizer(text, add_special_tokens=writer_eos_id is not None, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    body = [(i, a, b) for i, (a, b) in enumerate(encoded["offset_mapping"]) if b > a]
    starts = [a for _, a, _ in body]
    ends = [b for _, _, b in body]
    if writer_eos_id is not None and ids[-1] != writer_eos_id:
        ids.append(writer_eos_id)
    body_spans = []
    cursor = 0
    for session in texts:
        end = cursor + len(session)
        first = bisect_right(ends, cursor)
        stop = bisect_left(starts, end)
        if first >= stop:
            raise ValueError("each session must contain at least one body token")
        body_spans.append((body[first][0], body[stop - 1][0] + 1))
        cursor = end + 2
    return ids, body_spans


def pooled_span(start, end, length, pool_size, left_padded=True):
    """将有效正文 [start, end) 映射为所有与其相交的均值池化槽。"""
    if not 0 <= start < end <= length or pool_size < 1:
        raise ValueError("expected 0 <= start < end <= length and a positive pool size")
    pad = (-length) % pool_size if left_padded else 0
    return (pad + start) // pool_size, (pad + end - 1) // pool_size + 1


def session_slot_spans(body_spans, length, pool_size, left_padded):
    """只将纯格式槽归邻近会话，分隔符本身不会改变混合槽的正文归属。"""
    spans = [pooled_span(a, b, length, pool_size, left_padded) for a, b in body_spans]
    ends = [max(end, next_start) for (_, end), (next_start, _) in zip(spans, spans[1:])]
    ends.append((length + pool_size - 1) // pool_size)
    return [(start if i else 0, ends[i]) for i, (start, _) in enumerate(spans)]


def merged_spans(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def assemble_input(history, sink, suffix, reader_embedding, control=False):
    """生成绝对半开区间。共槽边界归证据，反事实仅替换剩余干扰槽。"""
    slots = history.slots
    spans = history.evidence_spans
    if history.metadata.get("mode") == "full_context":
        spans = history.session_position_spans()
    evidence = merged_spans(spans[k] for k in history.evidence_spans)
    distractor = []
    previous = 0
    for start, end in evidence:
        if previous < start:
            distractor.append((previous, start))
        previous = end
    if previous < len(slots):
        distractor.append((previous, len(slots)))

    if control and distractor:
        tokens = history.distractor_ids
        if not tokens:
            raise ValueError("text control requires ordinary distractor tokens")
        slots = slots.clone()
        n = sum(end - start for start, end in distractor)
        ids = torch.tensor((tokens * ((n + len(tokens) - 1) // len(tokens)))[:n],
                           device=slots.device)
        replacement = reader_embedding(ids)
        cursor = 0
        for start, end in distractor:
            slots[start:end] = replacement[cursor:cursor + end - start]
            cursor += end - start

    offset = len(sink)
    q_start = offset + len(slots)
    regions = {
        "sink_or_system": [(0, offset)],
        "evidence_soft": [(offset + a, offset + b) for a, b in evidence],
        "distractor_soft": [(offset + a, offset + b) for a, b in distractor],
        "question_suffix": [(q_start, q_start + len(suffix))],
    }
    return torch.cat((sink, slots)), suffix, regions


def isolate_evidence(history):
    """共同覆盖的池化槽在隔离输入中只出现一次，证据沿原顺序重新编号。"""
    ranges = merged_spans(history.evidence_spans.values())
    if not ranges:
        raise ValueError("slice isolation requires evidence sessions")
    slots = torch.cat([history.slots[a:b] for a, b in ranges])
    remapped = {}
    cursor = 0
    for a, b in ranges:
        for key, (start, end) in history.evidence_spans.items():
            if a <= start < b:
                remapped[key] = (cursor + start - a, cursor + end - a)
        cursor += b - a
    metadata = {**history.metadata, "source_memory_tokens": len(history.slots),
                "memory_tokens": len(slots), "isolated_slot_spans": remapped}
    return SoftHistory(slots, remapped, [], metadata)


def _full_evidence_norm(history):
    """分段求 Frobenius 范数，重叠槽只参与一次，无需拼接完整切片。"""
    norms = [
        torch.linalg.vector_norm(history.slots[a:b], dtype=torch.float32)
        for a, b in merged_spans(history.evidence_spans.values())
    ]
    return torch.linalg.vector_norm(torch.stack(norms)).item()


def compare_evidence(history, oracle):
    """逐场对齐公共长度，同时比较完整证据切片的范数与各场均值方向。"""
    if not history.evidence_spans or history.evidence_spans.keys() != oracle.evidence_spans.keys():
        raise ValueError("slice fidelity requires the same nonempty set of evidence sessions")
    sessions = {}
    cosines, norm_squares, ref_squares, pooled = [], [], [], []
    for key, (a, b) in history.evidence_spans.items():
        c, d = oracle.evidence_spans[key]
        current, reference = history.slots[a:b].float(), oracle.slots[c:d].float()
        n = min(len(current), len(reference))
        cosine = F.cosine_similarity(current[:n], reference[:n], dim=-1)
        norms = current[:n].norm(dim=-1)
        ref_norms = reference[:n].norm(dim=-1)
        mean_cosine = F.cosine_similarity(current.mean(0), reference.mean(0), dim=0)
        ratios = [x / y if y else None for x, y in zip(norms.tolist(), ref_norms.tolist())]
        sessions[key] = {
            "slots": b - a, "oracle_slots": d - c, "aligned_slots": n,
            "slot_cosines": cosine.tolist(), "slot_l2_norm_ratios": ratios,
            "pooled_cosine": mean_cosine.item(),
        }
        cosines.append(cosine)
        norm_squares.append(norms.square().sum())
        ref_squares.append(ref_norms.square().sum())
        pooled.append(mean_cosine)
    denominator = torch.stack(ref_squares).sum().item()
    full_reference_norm = _full_evidence_norm(oracle)
    return {
        "sessions": sessions, "aligned_slots": sum(len(row) for row in cosines),
        "mean_slot_cosine": torch.cat(cosines).mean().item(),
        "l2_norm_ratio": (torch.stack(norm_squares).sum().item() / denominator) ** 0.5
        if denominator else None,
        "full_l2_norm_ratio": _full_evidence_norm(history) / full_reference_norm
        if full_reference_norm else None,
        "pooled_cosine": torch.stack(pooled).mean().item(),
    }
