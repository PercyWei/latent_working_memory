"""保留原始 RoPE 坐标，只改变前缀预填时软位置之间的可见性。"""

import hashlib
import random

import torch
from transformers import DynamicCache

from ..probe import _lm, prefill
from . import CONDITIONS


def build_block_diag_edge_counts(session_spans, prefix_length, offset):
    """检查会话分区并返回每个软位置可见的更早同会话位置数。"""
    counts = torch.full((prefix_length,), -1, dtype=torch.long)
    counts[:offset] = 0
    for span in session_spans.values():
        pos = span.positions
        if not len(pos):
            continue
        assert offset <= pos[0] and pos[-1] < prefix_length and (pos.diff() > 0).all()
        assert (counts[pos] == -1).all(), "overlapping session positions"
        counts[pos] = torch.arange(len(pos))
    assert (counts >= 0).all(), "sessions must cover the entire soft prefix"
    return counts


def build_random_mask_chunk(start, end, offset, edge_counts, rng):
    """共享同一题的随机数流，按行无放回抽取更早的软位置。"""
    mask = torch.zeros(end - start, end, dtype=torch.bool)
    mask[:, :offset].fill_(True).tril_(diagonal=start)
    mask.diagonal(offset=start).fill_(True)
    first = max(start, offset)
    for t, k in enumerate(edge_counts[first:end].tolist(), first):
        assert 0 <= k <= t - offset
        if k == t - offset:
            mask[t - start, offset:t] = True
        elif k:
            mask[t - start, rng.sample(range(offset, t), k)] = True
    return mask[None, None]


def _random_prefill(lm, prefix, offset, counts, chunk_size, seed, question_id):
    digest = hashlib.sha256(f"{seed}:{question_id}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest, "little"))
    cache = DynamicCache()
    orig_impl = lm.config._attn_implementation
    try:
        if orig_impl != "sdpa":
            lm.set_attn_implementation("sdpa")
        step = min(chunk_size, max(1, len(prefix) - 1))
        for start in range(0, len(prefix), step):
            end = min(start + step, len(prefix))
            mask = build_random_mask_chunk(start, end, offset, counts, rng).to(prefix.device)
            pos = torch.arange(start, end, device=prefix.device)
            cache = lm.model(
                inputs_embeds=prefix[None, start:end], position_ids=pos[None],
                cache_position=pos, attention_mask=mask, past_key_values=cache,
                use_cache=True, return_dict=True,
            ).past_key_values
            del mask
    finally:
        if orig_impl != "sdpa":
            # Transformers 4.57 通过 setter 将 None 解析为模型的默认后端。
            lm.set_attn_implementation(orig_impl)
    return cache


def _contiguous_runs(positions):
    cuts = torch.where(positions.diff() != 1)[0] + 1
    return torch.tensor_split(positions, cuts.tolist())


def _expand_system(tensor, length):
    buffer = tensor.new_empty(*tensor.shape[:2], length, tensor.size(-1))
    buffer[:, :, :tensor.size(2)].copy_(tensor)
    return buffer


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def prefill_condition(decoder, prefix, regions, session_spans, condition, chunk_size=8192,
                      sdpa_chunk_size=1024, seed=42, question_id=""):
    """分段使用紧凑缓存坐标，最终按原始位置回填一次，供原生后缀前向使用。"""
    lm = _lm(decoder)
    if lm.training or condition not in CONDITIONS or min(chunk_size, sdpa_chunk_size) < 1:
        raise ValueError("expected an eval decoder, a supported condition and positive chunk sizes")
    sink = regions["sink_or_system"]
    assert len(sink) == 1 and sink[0][0] == 0 and 0 < sink[0][1] <= len(prefix)
    offset = sink[0][1]
    counts = build_block_diag_edge_counts(session_spans, len(prefix), offset)
    if condition == "baseline":
        return prefill(lm, prefix, chunk_size)
    if condition == "random_edge_mask":
        return _random_prefill(lm, prefix, offset, counts, sdpa_chunk_size, seed, question_id)

    full = prefill(lm, prefix[:offset], chunk_size)
    for layer in full.layers:
        layer.keys = _expand_system(layer.keys, len(prefix))
        layer.values = _expand_system(layer.values, len(prefix))
    written = torch.arange(len(prefix)) < offset

    def fill(positions, past_length=offset):
        assert written[:past_length].all() and not written[positions].any()
        cache = DynamicCache()
        for i, layer in enumerate(full.layers):
            cache.update(layer.keys[:, :, :past_length].clone(),
                         layer.values[:, :, :past_length].clone(), i)
        # FA2 会把跳号的 position_ids 误判成多条 packed 序列。跨间隙继续沿用同一缓存。
        cursor = past_length
        for run in _contiguous_runs(positions):
            for part in run.split(chunk_size):
                pos = part.to(prefix.device)
                cache = lm.model(
                    inputs_embeds=prefix[None, pos], position_ids=pos[None],
                    cache_position=torch.arange(cursor, cursor + len(pos), device=prefix.device),
                    past_key_values=cache, use_cache=True, return_dict=True,
                ).past_key_values
                cursor += len(pos)
        pos = positions.to(prefix.device)
        for dest, src in zip(full.layers, cache.layers, strict=True):
            dest.keys.index_copy_(2, pos, src.keys[:, :, past_length:])
            dest.values.index_copy_(2, pos, src.values[:, :, past_length:])
        written[positions] = True

    sessions = [s for s in session_spans.values() if len(s.positions)]
    if condition == "block_diag":
        for span in sessions:
            fill(span.positions)
    else:
        di = [s.positions for s in sessions if s.region == "distractor_soft"]
        ev = [s.positions for s in sessions if s.region == "evidence_soft"]
        if condition == "di_to_ev_blocked":
            if di:
                fill(torch.cat(di).sort().values)
            for pos in ev:
                fill(pos)
        else:
            for pos in di:
                fill(pos)
            # 时间顺序保证每一连续证据段启动时，左侧所有位置都已写入。
            runs = [run for pos in ev for run in _contiguous_runs(pos)]
            for run in sorted(runs, key=lambda r: int(r[0])):
                fill(run, past_length=int(run[0]))
    assert written.all(), "missing prefix positions"
    return full
