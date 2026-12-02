"""Qwen3 独立单元的 Pre-RoPE KV，以及对紧凑上下文的短后缀前向。"""

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import (
    apply_rotary_pos_emb,
    eager_attention_forward,
    rotate_half,
)

# 每个位置缓存 k_norm 后、RoPE 前的 key 和原始 value，形状 [1, Hkv, L, d_head]。
UnitKV = tuple[tuple[Tensor, Tensor], ...]


def _qkv(layer, hidden):
    attention = layer.self_attn
    normalized = layer.input_layernorm(hidden)
    shape = (*hidden.shape[:2], -1, attention.head_dim)
    q = attention.q_norm(attention.q_proj(normalized).view(shape)).transpose(1, 2)
    k_pre = attention.k_norm(attention.k_proj(normalized).view(shape)).transpose(1, 2)
    v = attention.v_proj(normalized).view(shape).transpose(1, 2)
    return q, k_pre, v


def _finish_layer(layer, hidden, attended):
    hidden = hidden + layer.self_attn.o_proj(attended.reshape(*hidden.shape[:2], -1))
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


def prefill_units(decoder, units, drop_prefix=None) -> list[UnitKV]:
    """独立因果批预填。右侧 padding 不可被真实位置读取，私有首部在局部前向后丢弃。"""
    if not units:
        return []
    lengths = [len(unit) for unit in units]
    if drop_prefix is None:
        drop_prefix = [0] * len(units)
    spans = list(zip(drop_prefix, lengths, strict=True))
    if any(not 0 <= start < end for start, end in spans):
        raise ValueError("each prefill unit must retain at least one token")
    hidden = pad_sequence(units, batch_first=True).to(decoder.embed_tokens.weight.dtype)
    positions = torch.arange(hidden.size(1), device=hidden.device)
    cosine, sine = decoder.rotary_emb(hidden, positions[None])
    backend = decoder.config._attn_implementation
    interface = eager_attention_forward if backend == "eager" else ALL_ATTENTION_FUNCTIONS[backend]
    mask = None
    if backend == "eager":
        mask = hidden.new_full((hidden.size(1), hidden.size(1)), -torch.inf).triu(1)[None, None]
    caches = [[] for _ in units]
    for index, layer in enumerate(decoder.layers):
        q, k_pre, v = _qkv(layer, hidden)
        for row, (start, end) in enumerate(spans):
            # clone 让缓存实际释放私有 sink 与 padding 的底层存储。
            caches[row].append(
                (
                    k_pre[row : row + 1, :, start:end].clone(),
                    v[row : row + 1, :, start:end].clone(),
                )
            )
        if index + 1 < len(decoder.layers):
            q, k = apply_rotary_pos_emb(q, k_pre, cosine, sine)
            attention = layer.self_attn
            attended, _ = interface(
                attention,
                q,
                k,
                v,
                mask,
                scaling=attention.scaling,
                dropout=attention.attention_dropout if attention.training else 0.0,
            )
            hidden = _finish_layer(layer, hidden, attended)
    return [tuple(layers) for layers in caches]


def suffix_forward(
    decoder,
    units,
    suffix,
    router_layers=(),
    readout_rows=None,
    coarse_columns=None,
    context_bias=None,
):
    """短后缀读取共享上下文。列偏置只作用于 context，路由概率保留完整分母。"""
    hidden = suffix.to(decoder.embed_tokens.weight.dtype)
    batch, length = hidden.shape[:2]
    context_length = sum(unit[0][0].size(2) for unit in units)
    positions = torch.arange(context_length + length, device=hidden.device)
    cosine, sine = decoder.rotary_emb(hidden, positions[None])
    suffix_cos, suffix_sin = cosine[:, context_length:], sine[:, context_length:]
    context_cos = cosine[:, None, :context_length]
    context_sin = sine[:, None, :context_length]
    future = positions[None, :] > positions[context_length:, None]
    bias = None if context_bias is None else F.pad(context_bias.float(), (0, length))
    slices = {}
    for index, layer in enumerate(decoder.layers):
        attention = layer.self_attn
        q, k, v = _qkv(layer, hidden)
        q, k = apply_rotary_pos_emb(q, k, suffix_cos, suffix_sin)
        if units:
            k_pre = torch.cat([unit[index][0] for unit in units], dim=2)
            rotated = k_pre * context_cos + rotate_half(k_pre) * context_sin
            context_v = torch.cat([unit[index][1] for unit in units], dim=2)
            k = torch.cat((rotated.expand(batch, -1, -1, -1), k), dim=2)
            v = torch.cat((context_v.expand(batch, -1, -1, -1), v), dim=2)
        # GQA 共用 KV，不复制为 Hq 份。FP32 的短行 logits 允许门控偏置参与反传。
        q = q.unflatten(1, (k.size(1), attention.num_key_value_groups))
        scores = torch.einsum("bhgqd,bhkd->bhgqk", q.float(), k.float()) * attention.scaling
        if bias is not None:
            scores = scores + bias
        probabilities = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
        if index in router_layers:
            rows = probabilities.flatten(1, 2)
            slices[index] = rows[:, :, readout_rows[:, None], coarse_columns]
        weights = F.dropout(
            probabilities.to(v.dtype), p=attention.attention_dropout, training=attention.training
        )
        attended = torch.einsum("bhgqk,bhkd->bqhgd", weights, v)
        hidden = _finish_layer(layer, hidden, attended)
    return decoder.norm(hidden), slices
