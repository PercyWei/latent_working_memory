"""原文块的独立与上下文预填、展开缓存复用和混合视图组装。"""

from contextlib import nullcontext
from functools import partial

import torch

from .attention import prefill_units, prefill_units_with_context
from .memory import MemoryView


def chunk_view_positions(model, memory, expanded_set) -> dict[int, int]:
    """原文块占据最终视图中的位置，未展开的粗块只贡献位置间隔。"""
    pos = sum(u[0][0].size(2) for u in memory.system_kv)
    starts = {}
    for j, tokens in enumerate(memory.token_ids):
        if j in expanded_set:
            starts[j] = pos
            pos += len(tokens) + 2 * int(model.m4.wrap_fine)
        else:
            pos += memory.coarse_kv[j][0][0].size(2)
    return starts


def s_chain_lcp(memory, target: tuple[int, ...], require_grad: bool) -> int:
    if memory.expanded_mode != "s_chain" or (require_grad and not memory.expanded_with_grad):
        return 0
    k = 0
    for old, new in zip(memory.expanded_chain, target):
        if old != new or new not in memory.expanded_kv:
            break
        k += 1
    return k


def plan_expanded(memory, indices, mode, need_grad):
    """保留可复用的 KV，返回本次必须计算的块。链中任一块改变都会使右侧失效。"""
    if any(j < 0 or j >= len(memory.token_ids) for j in indices):
        raise ValueError("expanded chunk index out of range")
    if mode == "s_chain":
        target = tuple(sorted(set(indices)))
        k = s_chain_lcp(memory, target, need_grad)
        memory.expanded_chain = target[:k]
        for j in memory.expanded_kv.keys() - memory.expanded_chain:
            del memory.expanded_kv[j]
        missing = target[k:]
    else:
        if memory.expanded_mode not in (None, mode) or (need_grad and not memory.expanded_with_grad):
            memory.clear_expanded()
        missing = [j for j in indices if j not in memory.expanded_kv]
    memory.expanded_mode = mode
    return missing


def prefill_fine_batch(model, batch, mode, budget=None):
    """单条训练和批量推理共用分段布局。batch 的每项包含一条记忆及其待预填块。"""
    raw = model._fine_units([m.token_ids[j] for m, indices in batch for j in indices])
    drop = model.m4.fine_drop_prefix
    use_ckpt = model.config.compute.checkpoint_decoder and torch.is_grad_enabled()
    if mode == "independent":
        caches = prefill_units(
            model.decoder, raw, [drop] * len(raw),
            use_checkpoint=use_ckpt,
            step_context=partial(model._adapter_scope, "decoder"),
            checkpoint_keep_layers=(
                model._checkpoint_keep_layers(len(raw) * max(map(len, raw)), budget, reserve_half=True)
                if use_ckpt else 0
            ),
        )
    else:
        caches = prefill_contextual_fine(model, batch, raw, mode, use_ckpt, budget)
    results = iter(caches)
    for memory, indices in batch:
        memory.expanded_kv.update((j, next(results)) for j in indices)
        if mode == "s_chain":
            memory.expanded_chain += indices
        # 需要梯度时，规划阶段已经丢弃了所有无梯度缓存。
        memory.expanded_with_grad = torch.is_grad_enabled()


def prefill_contextual_fine(model, batch, raw, mode, use_ckpt, budget):
    fixed, fixed_positions, systems = [], [], {}

    def append_fixed(unit, pos):
        start = len(fixed_positions)
        fixed.append(unit)
        fixed_positions.extend(range(pos, pos + unit[0][0].size(2)))
        return torch.arange(start, len(fixed_positions))

    # 固定列排在整批新 token 之前。共享文档的系统提示仅存一次。
    contexts = []
    for memory, indices in batch:
        history, sys_len = [], 0
        for unit in memory.system_kv:
            if id(unit) not in systems:
                systems[id(unit)] = append_fixed(unit, sys_len)
            history.append(systems[id(unit)])
            sys_len += unit[0][0].size(2)
        if mode == "s_chain":
            prefix = memory.expanded_chain
            starts = chunk_view_positions(model, memory, set(prefix + indices))
            for j in prefix:
                history.append(append_fixed(memory.expanded_kv[j], starts[j]))
        else:
            starts = dict.fromkeys(indices, sys_len)
        contexts.append((history, starts))

    positions, q_lengths, key_rows = [], [], []
    drop = model.m4.fine_drop_prefix
    inputs = iter(raw)
    for (_, indices), (history, starts) in zip(batch, contexts, strict=True):
        for j in indices:
            length = len(next(inputs))
            start = len(fixed_positions) + len(positions)
            row = torch.arange(start, start + length)
            positions.extend(range(starts[j] - drop, starts[j] + length - drop))
            if drop:
                # 临时 sink 仅在本块可见，既不读前文，也不进入后续块的历史。
                q_lengths.append(drop)
                key_rows.append(row[:drop])
            q_lengths.append(length - drop)
            key_rows.append(torch.cat([*history, row]) if history else row)
            if mode == "s_chain":
                history.append(row[drop:])
    return prefill_units_with_context(
        model.decoder, raw, positions, key_rows, q_lengths, [drop] * len(raw),
        fixed_units=fixed, fixed_positions=fixed_positions,
        use_checkpoint=use_ckpt, step_context=partial(model._adapter_scope, "decoder"),
        checkpoint_keep_layers=(
            model._checkpoint_keep_layers(len(positions), budget, fixed, reserve_half=True) if use_ckpt else 0
        ),
    )


def prefill_expanded(model, memory, indices, mode=None, *, detach_fine=False):
    model._activate("decoder")
    mode = mode or model._answer_prefill_mode()
    need_grad = torch.is_grad_enabled() and not detach_fine
    missing = plan_expanded(memory, indices, mode, need_grad)
    if not missing:
        return
    with torch.no_grad() if detach_fine and torch.is_grad_enabled() else nullcontext():
        prefill_fine_batch(model, [(memory, missing)], mode, memory.activation_budget)


def build_memory_view(model, memory, expanded, mode=None, *, detach_fine=False):
    """图内 KV 仅在当前样本复用；推理按访问顺序保留展开块。"""
    mode = mode or model._answer_prefill_mode()
    prefill_expanded(model, memory, sorted(expanded), mode=mode, detach_fine=detach_fine)
    units = list(memory.system_kv)
    offset = sum(u[0][0].size(2) for u in units)
    columns, remaining = [], []
    for j, kv in enumerate(memory.coarse_kv):
        if j in expanded:
            kv = memory.expanded_kv[j]
            memory.expanded_kv.move_to_end(j)
        else:
            remaining.append(j)
            first = offset + model.m4.content_offset
            columns.extend(range(first, first + model.config.model.encoding.num_coarse_tokens))
        units.append(kv)
        offset += kv[0][0].size(2)
    # 先组装完整视图，再裁剪供下次复用的缓存。链式预填只能复用左前缀。
    cap = model.config.compute.max_cached_expanded
    if mode == "s_chain":
        for j in memory.expanded_chain[cap:]:
            del memory.expanded_kv[j]
        memory.expanded_chain = memory.expanded_chain[:cap]
    else:
        while len(memory.expanded_kv) > cap:
            memory.expanded_kv.popitem(last=False)
    return MemoryView(units, remaining, columns)
