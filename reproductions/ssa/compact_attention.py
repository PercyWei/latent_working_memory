"""单级 SSA 训练的逐位置元数据、FlexAttention 块掩码和分块选择。"""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention

# 参考路径的元数据与构造函数也供独立运行的上游 Qwen2 使用。
from .source.ssa.gist_qwen2 import (
    SSARefMeta as SSARefMeta,
    build_ref_meta as build_ref_meta,
    gist_positions,
    repeat_kv,
    top_k_from_logits,
    top_p_from_logits,
)
from .source.ssa.gist_utils import Global_data

BLOCK_SIZE = 128
_COMPILED_FLEX = None


@dataclass(frozen=True)
class StaticFlexPlan:
    perm: Tensor
    block_mask: BlockMask
    q_len: int
    kv_len: int


@dataclass(frozen=True)
class SSACompactPlan:
    input_ids: Tensor
    valid_k: Tensor
    start_idx: Tensor
    is_gist: Tensor
    has_gist: Tensor
    is_sink: Tensor
    chunk_ids: Tensor
    num_previous_chunks: int
    full_flex: StaticFlexPlan
    prefix_len: int = 0
    prefix_flex: StaticFlexPlan | None = None
    q_start: Tensor | None = None
    q_starts: tuple[int, ...] = ()
    qs_max: int = 0
    q_pos_clamped: Tensor | None = None
    valid_q: Tensor | None = None
    all_valid_q: bool = False
    prefix_mask: Tensor | None = None
    suffix_scatter: tuple[Tensor, Tensor] | None = None
    after_last_key: Tensor | None = None
    compressed: Tensor | None = None
    gmax: int = 0
    gist_pos: Tensor | None = None
    gist_valid: Tensor | None = None


def _make_single_level_mask_mod(
    orig_k, valid_perm, global_perm, chunk_q, chunk_perm, q_valid, has_gist, num_prev,
):
    # 只捕获补齐过的张量和固定窗口，避免将实际序列长度写入编译图。
    def mask_mod(b, h, qi, pj):
        k = orig_k[b, pj]
        diff = chunk_q[b, qi] - chunk_perm[b, pj]
        visible = ~has_gist[b] | global_perm[b, pj] | ((diff >= 0) & (diff <= num_prev))
        valid_row = q_valid[b, qi]
        # 左填充查询只读自身，避免全屏蔽行。真实查询始终排除填充键。
        return (valid_row & valid_perm[b, pj] & (k <= qi) & visible) | (~valid_row & (k == qi))

    return mask_mod


def _ordered_blocks(blocks):
    counts = blocks.sum(-1, dtype=torch.int32)
    indices = torch.argsort(blocks.to(torch.int8), dim=-1, descending=True, stable=True)
    return counts, indices.to(torch.int32)


@torch.no_grad()
def build_static_flex_plan(
    valid_k, start_idx, is_gist, has_gist, is_sink, chunk_ids, num_previous_chunks,
):
    """全序列或截到最长前缀的自注意力。只在 128 × 128 的块网格上判断覆盖范围。"""
    batch, length = valid_k.shape
    device = valid_k.device
    is_global = (is_sink | is_gist) & has_gist[:, None]
    perm = torch.argsort(is_global.to(torch.int8), dim=1, descending=True, stable=True)
    pad = (-length) % BLOCK_SIZE
    orig_k = F.pad(perm.to(torch.int32), (0, pad), value=-1)
    valid_perm = F.pad(valid_k.gather(1, perm), (0, pad))
    global_perm = F.pad(is_global.gather(1, perm), (0, pad))
    chunk_perm = F.pad(chunk_ids.gather(1, perm), (0, pad))
    chunk_q = F.pad(chunk_ids, (0, pad))
    q_valid = F.pad(torch.arange(length, device=device) >= start_idx[:, None], (0, pad))
    mask_mod = _make_single_level_mask_mod(
        orig_k, valid_perm, global_perm, chunk_q, chunk_perm, q_valid, has_gist,
        num_previous_chunks,
    )

    # 每块只保留各类键的位置和块号范围。空集用 [length, -1] 表示。
    def bounds(values, mask):
        lo = values.masked_fill(~mask, length).view(batch, -1, BLOCK_SIZE).amin(-1)
        hi = values.masked_fill(~mask, -1).view(batch, -1, BLOCK_SIZE).amax(-1)
        return lo[:, None, :], hi[:, None, :]

    m_glob = valid_perm & global_perm
    m_loc = valid_perm & ~global_perm
    m_left_pad = ~valid_perm & (orig_k >= 0)
    min_pad, max_pad = bounds(orig_k, m_left_pad)
    min_glob = orig_k.masked_fill(~m_glob, length).view(batch, -1, BLOCK_SIZE).amin(-1)
    min_loc = orig_k.masked_fill(~m_loc, length).view(batch, -1, BLOCK_SIZE).amin(-1)
    min_loc_c, max_loc_c = bounds(chunk_perm, m_loc)
    min_q_c, max_q_c = bounds(chunk_q, q_valid)
    min_q_c, max_q_c = min_q_c.transpose(1, 2), max_q_c.transpose(1, 2)
    q_lo = torch.arange(0, length, BLOCK_SIZE, device=device)[None, :, None]
    q_hi = (q_lo + BLOCK_SIZE - 1).clamp_max(length - 1)
    start = start_idx[:, None, None]
    no_gist = ~has_gist[:, None, None]

    # 同一查询块可能同时包含左填充行与有效行，两类候选 tile 均需保留。
    pad_active = (q_lo < start) & (max_pad >= q_lo) & (min_pad <= torch.minimum(q_hi, start - 1))
    overlap = (min_loc_c <= max_q_c) & (max_loc_c >= min_q_c - num_previous_chunks)
    local_active = (min_loc[:, None, :] <= q_hi) & (no_gist | overlap)
    active = pad_active | ((q_hi >= start) & ((min_glob[:, None, :] <= q_hi) | local_active))

    # 只有整块内每一对位置都可见时才跳过谓词，混合块只需检查其中的局部键。
    complete_q = (q_lo >= start) & (q_lo + BLOCK_SIZE <= length)
    complete_k = valid_perm.view(batch, -1, BLOCK_SIZE).all(-1)[:, None, :]
    max_k = orig_k.view(batch, -1, BLOCK_SIZE).amax(-1)[:, None, :]
    all_local_visible = (min_q_c >= max_loc_c) & (max_q_c - min_loc_c <= num_previous_chunks)
    full = complete_q & complete_k & (max_k <= q_lo) & (
        no_gist | (max_loc_c < 0) | all_local_visible
    )
    partial_num, partial_idx = _ordered_blocks((active & ~full)[:, None])
    full_num, full_idx = _ordered_blocks((active & full)[:, None])
    block_mask = BlockMask.from_kv_blocks(
        partial_num, partial_idx, full_num, full_idx, BLOCK_SIZE=BLOCK_SIZE,
        mask_mod=mask_mod, seq_lengths=(length, length),
    )
    return StaticFlexPlan(perm, block_mask, length, length)


@torch.no_grad()
def build_compact_plan(
    input_ids, attention_mask, gist_token_id, sink_size, num_previous_chunks, selective=False,
):
    input_ids = input_ids.detach()
    length = input_ids.size(1)
    pos = torch.arange(length, device=input_ids.device)
    valid_k = (torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None
               else attention_mask.detach().bool())
    start_idx = valid_k.int().argmax(1)
    is_gist = input_ids == gist_token_id
    has_gist = is_gist.any(1)
    is_sink = valid_k & (pos < start_idx[:, None] + sink_size)
    # gist 归属前一个原文块，实际分界由词边界移动后的插入位置决定。
    chunk_ids = (is_gist.cumsum(1) - is_gist.long()).clamp_min(0).to(torch.int32)

    def static_plan(n):
        return build_static_flex_plan(
            valid_k[:, :n], start_idx, is_gist[:, :n], has_gist, is_sink[:, :n],
            chunk_ids[:, :n], num_previous_chunks,
        )

    full_flex = static_plan(length)
    common = (input_ids, valid_k, start_idx, is_gist, has_gist, is_sink, chunk_ids,
              num_previous_chunks, full_flex)
    if not selective:
        return SSACompactPlan(*common)

    # 没有 gist 的样本整行使用普通因果注意力，无需进入选择分支。
    q_start = torch.where(has_gist, torch.where(is_gist, pos + 1, 0).amax(1), length)
    q_starts = tuple(q_start.tolist())
    prefix_len = max(q_starts)
    qs_max = length - min(q_starts)
    prefix_flex = full_flex if prefix_len == length else None
    if 0 < prefix_len < length:
        prefix_flex = static_plan(prefix_len)
    q_pos = q_start[:, None] + pos[:qs_max]
    valid_q = q_pos < length
    all_valid_q = prefix_len + qs_max == length
    suffix_scatter = None
    if not all_valid_q:
        b, t = valid_q.nonzero(as_tuple=True)
        suffix_scatter = (b, q_pos[b, t])
    after_last_key = pos >= q_start[:, None]
    gist_pos, gist_valid = gist_positions(is_gist, chunk_ids)
    return SSACompactPlan(
        *common, prefix_len=prefix_len, prefix_flex=prefix_flex, q_start=q_start,
        q_starts=q_starts, qs_max=qs_max, q_pos_clamped=q_pos.clamp_max(length - 1),
        valid_q=valid_q, all_valid_q=all_valid_q, prefix_mask=~after_last_key,
        suffix_scatter=suffix_scatter, after_last_key=after_last_key,
        compressed=valid_k & ~after_last_key, gmax=gist_pos.size(1), gist_pos=gist_pos,
        gist_valid=gist_valid,
    )


def run_static_flex_attention(query, key, value, plan, scaling):
    global _COMPILED_FLEX
    if query.size(0) == 1:
        k_perm = key.index_select(2, plan.perm[0])
        v_perm = value.index_select(2, plan.perm[0])
    else:
        indices = plan.perm[:, None, :, None]
        k_perm = key.gather(2, indices.expand_as(key))
        v_perm = value.gather(2, indices.expand_as(value))
    run = flex_attention
    if query.device.type == "cuda":
        if _COMPILED_FLEX is None:
            _COMPILED_FLEX = torch.compile(flex_attention, dynamic=True)
        run = _COMPILED_FLEX
    return run(query, k_perm, v_perm, block_mask=plan.block_mask, scale=scaling, enable_gqa=True)


@torch.no_grad()
def _suffix_mask(query, gist_key, plan, q_pos, valid_q, k_idx, base_keep, chunk_ids, groups):
    batch, heads, qb, dim = query.shape
    kv_heads = gist_key.size(1)
    # 路由按查询头计算未缩放的 FP64 内积，完成逐头选择后再做组内并集。
    grouped_q = query.reshape(batch, kv_heads, groups, qb, dim)
    scores = torch.matmul(
        grouped_q.double(), gist_key[:, :, None].transpose(-2, -1),
    ).reshape(batch, heads, qb, plan.gmax)
    scores.masked_fill_(~plan.gist_valid, -torch.inf)
    scores.masked_fill_(~valid_q[:, None, :, None], -torch.inf)
    if Global_data.top_p <= 0:
        chunk_size = Global_data.chunk_size[0]
        factor = Global_data.comp_factor if Global_data.comp_factor > 0 else chunk_size
        adaptive = k_idx.numel() // factor // groups // chunk_size + 1
        indices, _ = top_k_from_logits(scores, k=Global_data.selection_k(adaptive, plan.gmax))
    else:
        indices, _ = top_p_from_logits(scores, p=Global_data.top_p)
    selected = torch.zeros_like(scores, dtype=torch.bool)
    selected.scatter_(3, indices.clamp_min(0), True)
    selected &= plan.gist_valid & torch.isfinite(scores)
    if Global_data.use_nsa_gqa and groups > 1:
        selected = selected.view(batch, kv_heads, groups, qb, plan.gmax).any(2)

    mask_heads = selected.size(1)
    # 末尾的空列对应最后一个 gist 之后的未压缩原文。
    keep = F.pad(selected, (0, 1)).gather(
        3, chunk_ids[:, None, None, :].expand(batch, mask_heads, qb, -1),
    )
    keep &= (plan.compressed & ~plan.is_gist)[:, None, None, :]
    gist_mask = torch.zeros_like(keep)
    gist_mask.scatter_(3, plan.gist_pos[:, None, None, :].expand_as(selected), selected)
    keep |= gist_mask
    keep |= base_keep[:, None, None, :]
    keep &= plan.valid_k[:, None, None, :]
    keep &= k_idx <= q_pos[:, None, :, None]
    if not plan.all_valid_q:
        keep &= valid_q[:, None, :, None]
        keep |= ~valid_q[:, None, :, None] & (k_idx == q_pos[:, None, :, None])
    if 1 < mask_heads < heads:
        keep = repeat_kv(keep, groups)
    return keep


def compact_selective_suffix_attention(
    module, query, key, value, plan, scaling, dropout=0.0, chunk_q=512,
):
    batch, heads, _, dim = query.shape
    groups = module.num_key_value_groups
    with torch.no_grad():
        gist_key = key.gather(
            2, plan.gist_pos[:, None, :, None].expand(batch, key.size(1), -1, dim),
        ).double()
        k_idx = torch.arange(key.size(2), device=key.device)
        # 所有后缀查询都在最后一个 gist 之后，基础可见集可以按行共用。
        diff = plan.chunk_ids[:, -1:] - plan.chunk_ids
        local = (diff >= 0) & (diff <= plan.num_previous_chunks)
        base_keep = (~plan.is_gist & plan.valid_k & local) | plan.is_sink | plan.after_last_key
        chunk_ids = plan.chunk_ids.long()
    key_states = repeat_kv(key, groups)
    value_states = repeat_kv(value, groups)
    chunks = []
    for s in range(0, plan.qs_max, chunk_q):
        e = min(s + chunk_q, plan.qs_max)
        q_pos = plan.q_pos_clamped[:, s:e]
        valid_q = plan.valid_q[:, s:e]
        if plan.all_valid_q:
            start = plan.q_starts[0]
            q_blk = query[:, :, start + s:start + e]
        else:
            indices = q_pos[:, None, :, None].expand(batch, heads, e - s, dim)
            q_blk = torch.where(valid_q[:, None, :, None], query.gather(2, indices), 0)
        attn_mask = _suffix_mask(
            q_blk, gist_key, plan, q_pos, valid_q, k_idx, base_keep, chunk_ids, groups,
        )
        suffix = F.scaled_dot_product_attention(
            q_blk, key_states, value_states, attn_mask=attn_mask,
            dropout_p=dropout if module.training else 0.0, is_causal=False, scale=scaling,
        )
        chunks.append(suffix.transpose(1, 2))
    return torch.cat(chunks, dim=1)
