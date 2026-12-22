"""Stage B 作答诊断。只改变记忆块预填时允许读取的前文，保留原后缀解码路径。"""

from itertools import accumulate

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward, rotate_half

from ..attention import _finish_layer, _qkv, prefill_units
from ..memory import MemoryView


def _attention_batches(q_lengths, key_rows, device):
    """每段 Q 对应 [可见前文, 本段]。限制单次展开的 KV 索引规模，不切分单块或解码批次。"""
    start = 0
    end = 0
    q_offset = 0
    while start < len(q_lengths):
        size = 0
        while end < len(q_lengths) and size < 131072:
            size += len(key_rows[end])
            end += 1
        qs = q_lengths[start:end]
        ks = [len(row) for row in key_rows[start:end]]
        indices = torch.cat(key_rows[start:end]).to(device)
        counts = {
            "cu_seq_lens_q": torch.tensor([0, *accumulate(qs)], device=device, dtype=torch.int32),
            "cu_seq_lens_k": torch.tensor([0, *accumulate(ks)], device=device, dtype=torch.int32),
            "max_length_q": max(qs), "max_length_k": max(ks),
        }
        yield slice(q_offset, q_offset + sum(qs)), indices, counts
        q_offset += sum(qs)
        start = end


def _attend(layer, q, k, v, batches):
    """FA2 用变长因果段，CPU 小模型用对应的右下对齐掩码。"""
    attention = layer.self_attn
    backend = attention.config._attn_implementation
    interface = eager_attention_forward if backend == "eager" else ALL_ATTENTION_FUNCTIONS[backend]
    outputs = []
    for span, indices, counts in batches:
        queries = q[:, :, span]
        keys = k.index_select(2, indices)
        values = v.index_select(2, indices)
        if backend == "flash_attention_2":
            out, _ = interface(
                attention, queries, keys, values, None, scaling=attention.scaling, is_causal=True, **counts,
            )
            outputs.append(out)
        else:
            # 逐段处理，避免为整个打包批次构造二维稠密掩码。
            qs = counts["cu_seq_lens_q"].diff().tolist()
            ks = counts["cu_seq_lens_k"].diff().tolist()
            for query, key, value in zip(queries.split(qs, 2), keys.split(ks, 2), values.split(ks, 2), strict=True):
                n, m = query.size(2), key.size(2)
                mask = q.new_full((1, 1, n, m), -torch.inf).triu(m - n + 1)
                out, _ = interface(
                    attention, query, key, value, mask, scaling=attention.scaling, is_causal=False,
                )
                outputs.append(out)
    return torch.cat(outputs, dim=1)


def _mixed_views(model, memories, fine, mode):
    """P1–P3 复用独立粗 KV。P4 从相同粗向量重新预填，先前的块始终按文档顺序可见。"""
    read_fine = mode in ("P1", "P3", "P4")
    read_coarse = mode in ("P2", "P3", "P4")
    fixed = []
    if mode in ("P2", "P3"):
        fixed = [
            kv for memory, blocks in zip(memories, fine, strict=True)
            for j, kv in enumerate(memory.coarse_kv) if j not in blocks
        ]
    # 每层 K/V 的前段为无需重算的粗 KV，后段为本次预填的 token。
    fixed_width = sum(kv[0][0].size(2) for kv in fixed)
    fixed_pos, positions, inputs = [], [], []
    q_lengths, key_rows = [], []
    results = []
    writes = []
    for memory, blocks in zip(memories, fine, strict=True):
        units = list(memory.system_kv)
        # 系统提示独立。内部 RoPE 的原点取首个参与跨块计算的记忆单元，
        # 保留单元之间的真实间隔，避免孤立原文块因绝对位置偏移引入 BF16 误差。
        position = 0
        history = []
        for j, kv in enumerate(memory.coarse_kv):
            is_fine = j in blocks
            if not is_fine and mode != "P4":
                width = kv[0][0].size(2)
                if read_coarse:
                    history.append(torch.arange(len(fixed_pos), len(fixed_pos) + width))
                    fixed_pos.extend(range(position, position + width))
                units.append(kv)
                if read_coarse or history:
                    position += width
                continue

            if is_fine:
                tokens, drop = blocks[j], model.m4.fine_drop_prefix
            else:
                tokens, drop = model.m4.coarse(memory.coarse[j]), model.m4.coarse_drop_prefix
            start = len(positions)
            inputs.append(tokens)
            origin = position if history else 0
            positions.extend(range(origin - drop, origin + len(tokens) - drop))
            row = torch.arange(fixed_width + start, fixed_width + start + len(tokens))
            if drop:
                # 临时 sink 只看本块的 sink，供本块使用，不占最终位置，也不进入后续块的历史。
                q_lengths.append(drop)
                key_rows.append(row[:drop])
            q_lengths.append(len(tokens) - drop)
            key_rows.append(torch.cat([*history, row]))
            if read_fine:
                history.append(row[drop:])
            cache = []
            writes.append((cache, slice(start + drop, start + len(tokens))))
            units.append(cache)
            position += len(tokens) - drop
        results.append(MemoryView(units, [], [], None))

    decoder = model.decoder
    hidden = torch.cat(inputs)[None].to(decoder.embed_tokens.weight.dtype)
    # 忽略中间块时仍保留其位置跨度。缓存存旋转前的 key，最终只由 _pad_contexts 施加一次 RoPE。
    cos, sin = decoder.rotary_emb(hidden, model._ids([fixed_pos + positions]))
    cos, sin = cos[:, None], sin[:, None]
    batches = list(_attention_batches(q_lengths, key_rows, hidden.device))
    for index, layer in enumerate(decoder.layers):
        q, k, v = _qkv(layer, hidden)
        for cache, span in writes:
            cache.append((k[:, :, span], v[:, :, span]))
        if index + 1 == len(decoder.layers):
            break
        if fixed:
            k = torch.cat([*(unit[index][0] for unit in fixed), k], dim=2)
            v = torch.cat([*(unit[index][1] for unit in fixed), v], dim=2)
        q = q * cos[:, :, fixed_width:] + rotate_half(q) * sin[:, :, fixed_width:]
        k = k * cos + rotate_half(k) * sin
        hidden = _finish_layer(layer, hidden, _attend(layer, q, k, v, batches))
    return results


def _evidence_views(model, memories, fine, mode):
    """P5 与 P6 完全去除粗块，仍保留每个证据块的原始边界。"""
    units = [list(blocks.values()) for blocks in fine]
    if mode == "P6":
        units = [[torch.cat(row)] for row in units]
    caches = iter(prefill_units(model.decoder, [unit for row in units for unit in row]))
    return [
        MemoryView([*memory.system_kv, *(next(caches) for _ in row)], [], [], None)
        for memory, row in zip(memories, units, strict=True)
    ]


@torch.inference_mode()
def prefill_answers(model, memories, samples, modes, max_new_tokens):
    """同题各条件共享粗表示、原文和问题，每次只保留一组的预填结果。"""
    model._activate("decoder")
    fine = []
    for memory, sample in zip(memories, samples, strict=True):
        gold = sorted(sample["evidence"])
        units = model._fine_units([memory.token_ids[j] for j in gold])
        fine.append(dict(zip(gold, units, strict=True)))
    prompts = [model._question(sample["question_ids"]) for sample in samples]
    for mode in modes:
        if mode in ("P5", "P6"):
            views = _evidence_views(model, memories, fine, mode)
        else:
            views = _mixed_views(model, memories, fine, mode)
        padded, lengths = model._pad_contexts(views)
        answers = model._decode_contexts(padded, lengths, prompts, max_new_tokens)
        yield mode, answers, lengths
