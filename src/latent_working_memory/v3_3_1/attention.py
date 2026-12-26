"""Qwen3 独立单元的 Pre-RoPE KV，以及对紧凑上下文的短后缀前向。"""

from contextlib import nullcontext
from itertools import accumulate

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import (
    apply_rotary_pos_emb,
    eager_attention_forward,
    rotate_half,
)

# 每个位置缓存 k_norm 后、RoPE 前的 key 和原始 value，形状 [1, Hkv, L, d_head]。
UnitKV = tuple[tuple[Tensor, Tensor], ...]


def _null_step_context(_layer_index=None):
    return nullcontext()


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


def forward_decoder_layers(
    decoder,
    inputs_embeds,
    use_checkpoint=False,
    step_context=_null_step_context,
    checkpoint_keep_layers: int = 0,
):
    """无缓存因果前向，逐层重算时恢复对应 adapter。"""
    hidden = inputs_embeds
    length = hidden.size(1)
    positions = torch.arange(length, device=hidden.device)
    position_ids = positions[None]
    position_embeddings = decoder.rotary_emb(hidden, position_ids)
    mask = None
    if decoder.config._attn_implementation == "eager":
        mask = hidden.new_full((length, length), -torch.inf).triu(1)[None, None]
    ckpt_until = len(decoder.layers) - max(0, checkpoint_keep_layers)
    for index, layer in enumerate(decoder.layers):

        def step(h, layer=layer, index=index):
            with step_context(index):
                return layer(
                    h,
                    attention_mask=mask,
                    position_ids=position_ids,
                    cache_position=positions,
                    position_embeddings=position_embeddings,
                )

        hidden = (
            checkpoint(step, hidden, use_reentrant=False)
            if use_checkpoint and index < ckpt_until
            else step(hidden)
        )
    return decoder.norm(hidden)


def prefill_units(
    decoder,
    units,
    drop_prefix=None,
    use_checkpoint=False,
    step_context=_null_step_context,
    checkpoint_keep_layers: int = 0,
) -> list[UnitKV]:
    """独立因果批预填。右侧 padding 不可被真实位置读取，ephemeral sink 前缀在局部前向后丢弃。"""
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
    copy_cache = not torch.is_grad_enabled()
    uniform = len(units) > 1 and len(set(spans)) == 1
    ckpt_until = len(decoder.layers) - max(0, checkpoint_keep_layers)
    for index, layer in enumerate(decoder.layers):
        last = index + 1 == len(decoder.layers)

        def layer_step(h, layer=layer, last=last, index=index):
            with step_context(index):
                q, k_pre, v = _qkv(layer, h)
                if last:
                    return h, k_pre, v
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
                return _finish_layer(layer, h, attended), k_pre, v

        hidden, k_pre, v = (
            checkpoint(layer_step, hidden, use_reentrant=False)
            if use_checkpoint and index < ckpt_until
            else layer_step(hidden)
        )
        if uniform:
            # 等长粗块整批移除 sink。训练保留视图，推理压紧缓存后释放原存储。
            start, end = spans[0]
            k_pre = k_pre.narrow(2, start, end - start)
            v = v.narrow(2, start, end - start)
            if copy_cache:
                k_pre, v = k_pre.contiguous(), v.contiguous()
        # 一次拆分批维，避免逐行索引的反传为每个块回填整批梯度。
        for cache, key, value, (start, end) in zip(
            caches, k_pre.split(1), v.split(1), spans, strict=True,
        ):
            if not uniform:
                key = key.narrow(2, start, end - start)
                value = value.narrow(2, start, end - start)
                if copy_cache:
                    key, value = key.clone(), value.clone()
            cache.append((key, value))
    return [tuple(layers) for layers in caches]


def _context_batches(q_lengths, key_rows, width, device, flash):
    """每段的 KV 依次包含可见前文和本段。限制单次索引展开量，整段保留。"""
    start = offset = 0
    while start < len(q_lengths):
        end = start + 1
        size = len(key_rows[start])
        while end < len(q_lengths) and size + len(key_rows[end]) <= 131072:
            size += len(key_rows[end])
            end += 1
        qs = q_lengths[start:end]
        ks = [len(row) for row in key_rows[start:end]]
        indices = torch.cat(key_rows[start:end])
        low, high = torch.aminmax(indices)
        if low < 0 or high >= width:
            raise ValueError("key row index out of range for packed KV")
        counts = {}
        if flash:
            counts = {
                "cu_seq_lens_q": torch.tensor([0, *accumulate(qs)], device=device, dtype=torch.int32),
                "cu_seq_lens_k": torch.tensor([0, *accumulate(ks)], device=device, dtype=torch.int32),
                "max_length_q": max(qs), "max_length_k": max(ks),
            }
        yield slice(offset, offset + sum(qs)), indices.to(device), qs, ks, counts
        offset += sum(qs)
        start = end


def _context_attention(attention, q, k, v, batches):
    backend = attention.config._attn_implementation
    interface = eager_attention_forward if backend == "eager" else ALL_ATTENTION_FUNCTIONS[backend]
    drop_p = attention.attention_dropout if attention.training else 0.0
    outputs = []
    for span, indices, qs, ks, counts in batches:
        queries = q[:, :, span]
        keys, values = k.index_select(2, indices), v.index_select(2, indices)
        if backend == "flash_attention_2":
            out, _ = interface(
                attention, queries, keys, values, None, dropout=drop_p,
                scaling=attention.scaling, is_causal=True, **counts,
            )
            outputs.append(out)
        else:
            for query, key, value in zip(queries.split(qs, 2), keys.split(ks, 2), values.split(ks, 2), strict=True):
                n, m = query.size(2), key.size(2)
                mask = q.new_full((1, 1, n, m), -torch.inf).triu(m - n + 1)
                out, _ = interface(
                    attention, query, key, value, mask, dropout=drop_p,
                    scaling=attention.scaling, is_causal=False,
                )
                outputs.append(out)
    return torch.cat(outputs, dim=1)


def prefill_units_with_context(
    decoder, units, positions, key_rows, q_lengths, drop_prefix, *,
    fixed_units=(), fixed_positions=(), use_checkpoint=False,
    step_context=_null_step_context, checkpoint_keep_layers=0,
) -> list[UnitKV]:
    """打包新单元，每个因果段按 key_rows 读取 [固定 KV, 新单元] 中的指定列。"""
    if not units:
        return []
    lengths = list(map(len, units))
    if any(not 0 <= drop < n for drop, n in zip(drop_prefix, lengths, strict=True)):
        raise ValueError("each prefill unit must retain at least one token")
    fixed_width = sum(unit[0][0].size(2) for unit in fixed_units)
    if len(fixed_positions) != fixed_width or len(positions) != sum(lengths) or sum(q_lengths) != len(positions):
        raise ValueError("prefill positions and query lengths must cover the packed tokens")
    for row, n in zip(key_rows, q_lengths, strict=True):
        if (not isinstance(row, Tensor) or row.ndim != 1 or row.dtype not in (torch.int32, torch.int64)
                or not 0 < n <= len(row)):
            raise ValueError("each key row must be a 1D integer index tensor covering its query segment")

    hidden = torch.cat(units, dim=0)[None].to(decoder.embed_tokens.weight.dtype)
    position_ids = torch.tensor(list(fixed_positions) + list(positions), device=hidden.device, dtype=torch.long)
    cos, sin = decoder.rotary_emb(hidden, position_ids[None])
    cos, sin = cos[:, None], sin[:, None]
    flash = decoder.config._attn_implementation == "flash_attention_2"
    batches = list(_context_batches(q_lengths, key_rows, position_ids.numel(), hidden.device, flash))
    caches = [[] for _ in units]
    ckpt_until = len(decoder.layers) - max(0, checkpoint_keep_layers)
    for index, layer in enumerate(decoder.layers):
        last = index + 1 == len(decoder.layers)

        def layer_step(h, fixed_k=None, fixed_v=None, layer=layer, index=index, last=last):
            with step_context(index):
                q, k_pre, v = _qkv(layer, h)
                if last:
                    return h, k_pre, v
                k_all = torch.cat((fixed_k, k_pre), dim=2) if fixed_k is not None else k_pre
                v_all = torch.cat((fixed_v, v), dim=2) if fixed_v is not None else v
                q = q * cos[:, :, fixed_width:] + rotate_half(q) * sin[:, :, fixed_width:]
                k = k_all * cos + rotate_half(k_all) * sin
                attended = _context_attention(layer.self_attn, q, k, v_all, batches)
                return _finish_layer(layer, h, attended), k_pre, v

        args = (hidden,)
        if fixed_units and not last:
            keys, values = zip(*(unit[index] for unit in fixed_units), strict=True)
            args = (hidden, torch.cat(keys, dim=2), torch.cat(values, dim=2))
        hidden, k_pre, v = (
            checkpoint(layer_step, *args, use_reentrant=False)
            if use_checkpoint and index < ckpt_until else layer_step(*args)
        )
        for cache, key, value, drop in zip(
            caches, k_pre.split(lengths, dim=2), v.split(lengths, dim=2), drop_prefix, strict=True,
        ):
            key, value = key[:, :, drop:], value[:, :, drop:]
            if not torch.is_grad_enabled():
                key, value = key.clone(), value.clone()
            cache.append((key, value))
    return [tuple(layers) for layers in caches]


def prepare_context_kv(decoder, units) -> UnitKV:
    """将独立单元的 KV 合并到紧凑位置，供同一上下文的后缀复用。"""
    if not units:
        return ()
    first_key = units[0][0][0]
    context_length = sum(unit[0][0].size(2) for unit in units)
    positions = torch.arange(context_length, device=first_key.device)
    cosine, sine = decoder.rotary_emb(first_key, positions[None])
    cosine, sine = cosine[:, None], sine[:, None]
    layers = []
    for pairs in zip(*units, strict=True):
        keys, values = zip(*pairs, strict=True)
        k_pre = torch.cat(keys, dim=2)
        layers.append((k_pre * cosine + rotate_half(k_pre) * sine, torch.cat(values, dim=2)))
    return tuple(layers)


def suffix_forward(
    decoder,
    units,
    suffix,
    router_layers=(),
    readout_rows=None,
    coarse_columns=None,
    context_bias=None,
    rotated_kv=None,
    use_checkpoint=False,
    step_context=_null_step_context,
    checkpoint_keep_layers: int = 0,
    attention_mask=None,
    router_logits: bool = False,
):
    """短后缀读取共享上下文。路由可提取未归一化 logits 或对所有可见列归一化的概率。"""
    hidden = suffix.to(decoder.embed_tokens.weight.dtype)
    batch, length = hidden.shape[:2]
    if rotated_kv is None:
        context_length = sum(unit[0][0].size(2) for unit in units)
    else:
        context_length = rotated_kv[0][0].size(2) if rotated_kv else 0
    positions = torch.arange(context_length + length, device=hidden.device)
    if rotated_kv is None:
        cosine, sine = decoder.rotary_emb(hidden, positions[None])
        suffix_cos, suffix_sin = cosine[:, context_length:], sine[:, context_length:]
        context_cos, context_sin = cosine[:, None, :context_length], sine[:, None, :context_length]
    elif attention_mask is None:
        suffix_cos, suffix_sin = decoder.rotary_emb(hidden, positions[None, context_length:])
    else:
        # 批量推理时上下文和问题分别左填充。RoPE 使用每条样本实际可见的位置。
        suffix_positions = attention_mask.long().cumsum(-1)[:, context_length:] - 1
        suffix_cos, suffix_sin = decoder.rotary_emb(hidden, suffix_positions.clamp_min(0))
    bias = None if context_bias is None else F.pad(context_bias.float(), (0, length))
    backend = decoder.config._attn_implementation
    offset_sdpa_mask = backend == "sdpa" and (
        (context_length > 0 and length > 1) or attention_mask is not None
    )
    future = None
    if bias is not None or router_layers or backend == "eager" or offset_sdpa_mask:
        future = positions[None, :] > positions[context_length:, None]
    mask = attention_mask
    is_causal = backend == "flash_attention_2" or (backend == "sdpa" and context_length == 0)
    if bias is None:
        interface = eager_attention_forward if backend == "eager" else ALL_ATTENTION_FUNCTIONS[backend]
        if backend == "eager" or offset_sdpa_mask:
            # 带上下文的 SDPA 需要右下对齐掩码。
            mask = ~future[None, None]
            if attention_mask is not None:
                mask = mask & attention_mask[:, None, None, :]
            if backend == "eager":
                mask = hidden.new_zeros(mask.shape).masked_fill_(~mask, -torch.inf)
    slices = {}
    ckpt_until = len(decoder.layers) - max(0, checkpoint_keep_layers)
    for index, layer in enumerate(decoder.layers):
        route = index in router_layers

        def step(h, layer=layer, index=index, route=route):
            with step_context(index):
                attention = layer.self_attn
                q, k, v = _qkv(layer, h)
                q, k = apply_rotary_pos_emb(q, k, suffix_cos, suffix_sin)
                if context_length:
                    if rotated_kv is not None:
                        context_k, context_v = rotated_kv[index]
                    else:
                        k_pre = torch.cat([unit[index][0] for unit in units], dim=2)
                        context_k = k_pre * context_cos + rotate_half(k_pre) * context_sin
                        context_v = torch.cat([unit[index][1] for unit in units], dim=2)
                    k = torch.cat((context_k.expand(batch, -1, -1, -1), k), dim=2)
                    v = torch.cat((context_v.expand(batch, -1, -1, -1), v), dim=2)
                drop = attention.attention_dropout if attention.training else 0.0
                groups = (k.size(1), attention.num_key_value_groups)
                if bias is not None:
                    grouped_q = q.unflatten(1, groups)
                    scores = torch.einsum("bhgqd,bhkd->bhgqk", grouped_q.float(), k.float())
                    masked_logits = (scores * attention.scaling + bias).masked_fill(future, -torch.inf)
                    probabilities = masked_logits.softmax(-1)
                    weights = F.dropout(probabilities.to(v.dtype), p=drop, training=attention.training)
                    attended = torch.einsum("bhgqk,bhkd->bqhgd", weights, v)
                    if route:
                        router_values = masked_logits if router_logits else probabilities
                        router_slice = router_values.flatten(1, 2)[
                            :, :, readout_rows[:, None], coarse_columns
                        ]
                else:
                    attended, _ = interface(
                        attention, q, k, v, mask,
                        dropout=drop, scaling=attention.scaling, is_causal=is_causal,
                    )
                    if route:
                        q_r = q[:, :, readout_rows, :].unflatten(1, groups)
                        r_scores = torch.einsum("bhgqd,bhkd->bhgqk", q_r.float(), k.float())
                        r_scores = r_scores * attention.scaling
                        invalid = future[readout_rows]
                        if attention_mask is not None:
                            invalid = invalid | ~attention_mask[:, None, None, None, :]
                        r_masked = r_scores.masked_fill(invalid, -torch.inf).flatten(1, 2)
                        router_values = r_masked if router_logits else r_masked.softmax(-1)
                        if coarse_columns.ndim == 1:
                            router_slice = router_values[..., coarse_columns]
                        else:
                            columns = coarse_columns[:, None, None, :].expand(
                                -1, router_values.size(1), router_values.size(2), -1,
                            )
                            router_slice = router_values.gather(-1, columns)
                next_hidden = _finish_layer(layer, h, attended)
                return (next_hidden, router_slice) if route else next_hidden

        out = (
            checkpoint(step, hidden, use_reentrant=False)
            if use_checkpoint and index < ckpt_until
            else step(hidden)
        )
        if route:
            hidden, slices[index] = out
        else:
            hidden = out
    return decoder.norm(hidden), slices


def _gist_step(layer, attention, k_raw, v_raw, gist_h, gist_cos, gist_sin, gather_idx, invalid):
    q_g, k_g, v_g = _qkv(layer, gist_h)
    q_g, k_g = apply_rotary_pos_emb(q_g, k_g, gist_cos, gist_sin)
    k_chunk = k_raw[0, :, gather_idx].transpose(0, 1)
    v_chunk = v_raw[0, :, gather_idx].transpose(0, 1)
    k_all = torch.cat((k_chunk, k_g), dim=2)
    v_all = torch.cat((v_chunk, v_g), dim=2)
    q_g = q_g.unflatten(1, (k_all.size(1), attention.num_key_value_groups))
    scores = torch.einsum("bhgqd,bhkd->bhgqk", q_g.float(), k_all.float()) * attention.scaling
    probs = scores.masked_fill(invalid, -torch.inf).softmax(dim=-1)
    weights = F.dropout(
        probs.to(v_all.dtype), p=attention.attention_dropout, training=attention.training
    )
    attended = torch.einsum("bhgqk,bhkd->bqhgd", weights, v_all)
    return _finish_layer(layer, gist_h, attended)


def contextualized_encode(
    decoder,
    raw_chunks,
    target_indices,
    gist_weight=None,
    use_checkpoint=False,
    step_context=_null_step_context,
):
    """原文走全局因果，各块汇聚仅读取本块原文隐态。"""
    offsets = [0, *accumulate(len(c) for c in raw_chunks)]
    dtype = decoder.embed_tokens.weight.dtype
    raw_hidden = torch.cat(raw_chunks, dim=0)[None].to(dtype)
    if gist_weight is None and not use_checkpoint:
        with step_context(None):
            hidden = decoder(inputs_embeds=raw_hidden, use_cache=False).last_hidden_state
        return [hidden[0, offsets[j] : offsets[j + 1]] for j in target_indices]

    total = offsets[-1]
    device = raw_hidden.device
    raw_pos = torch.arange(total, device=device)[None]
    raw_cos, raw_sin = decoder.rotary_emb(raw_hidden, raw_pos)
    backend = decoder.config._attn_implementation
    interface = eager_attention_forward if backend == "eager" else ALL_ATTENTION_FUNCTIONS[backend]
    raw_mask = (
        raw_hidden.new_full((total, total), -torch.inf).triu(1)[None, None]
        if backend == "eager"
        else None
    )

    gist_hidden = gist_cos = gist_sin = gather_idx = invalid = None
    if gist_weight is not None:
        m = gist_weight.size(0)
        gist_hidden = gist_weight.to(dtype).unsqueeze(0).expand(len(target_indices), -1, -1)
        gist_pos = torch.stack(
            [
                torch.arange(offsets[j + 1], offsets[j + 1] + m, device=device)
                for j in target_indices
            ]
        )
        gist_cos, gist_sin = decoder.rotary_emb(gist_hidden, gist_pos)
        lengths = [offsets[j + 1] - offsets[j] for j in target_indices]
        max_len = max(lengths)
        gather_idx = torch.zeros((len(target_indices), max_len), device=device, dtype=torch.long)
        for row, (j, length) in enumerate(zip(target_indices, lengths, strict=True)):
            gather_idx[row, max_len - length :] = torch.arange(
                offsets[j], offsets[j + 1], device=device,
            )
        cols = torch.arange(max_len + m, device=device)
        pad_mask = cols[None, :] < (max_len - torch.tensor(lengths, device=device)[:, None])
        future_mask = cols[None, :] > (max_len + torch.arange(m, device=device)[:, None])
        invalid = (pad_mask[:, None, :] | future_mask[None, :, :])[:, None, None]

    last = len(decoder.layers) - 1
    for index, layer in enumerate(decoder.layers):
        advance_raw = gist_hidden is None or index < last

        def step(raw_h, gist_h=None, _layer=layer, _advance=advance_raw, index=index):
            with step_context(index):
                q_raw, k_raw, v_raw = _qkv(_layer, raw_h)
                q_raw, k_raw = apply_rotary_pos_emb(q_raw, k_raw, raw_cos, raw_sin)
                attention = _layer.self_attn
                if gist_h is not None:
                    gist_h = _gist_step(
                        _layer,
                        attention,
                        k_raw,
                        v_raw,
                        gist_h,
                        gist_cos,
                        gist_sin,
                        gather_idx,
                        invalid,
                    )
                if _advance:
                    attended, _ = interface(
                        attention,
                        q_raw,
                        k_raw,
                        v_raw,
                        raw_mask,
                        scaling=attention.scaling,
                        dropout=attention.attention_dropout if attention.training else 0.0,
                    )
                    raw_h = _finish_layer(_layer, raw_h, attended)
                return raw_h, gist_h

        if use_checkpoint:
            raw_hidden, gist_hidden = checkpoint(step, raw_hidden, gist_hidden, use_reentrant=False)
        else:
            raw_hidden, gist_hidden = step(raw_hidden, gist_hidden)

    if gist_hidden is not None:
        return decoder.norm(gist_hidden)
    hidden = decoder.norm(raw_hidden)
    return [hidden[0, offsets[j] : offsets[j + 1]] for j in target_indices]
