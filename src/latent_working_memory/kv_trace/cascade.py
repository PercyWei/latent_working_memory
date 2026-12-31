"""共享完整的未填充文档，按每个 KV 头的文档长度合并前缀与后缀注意力。"""

from dataclasses import dataclass

import torch
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from .paged import grouped
from .soft_heads import finish_layer, project


@dataclass
class Prefix:
    keys: torch.Tensor
    values: torch.Tensor
    ends: torch.Tensor
    longest: int
    rows: torch.Tensor
    suffix_k: torch.Tensor
    suffix_v: torch.Tensor


def prepare(model, prompts, sources, chosen, limit):
    d = model.decoder
    lengths = {r: kv[0][0].size(2) for r, kv in sources.items()}
    b = len(prompts)
    x, _ = model._pad_prompts(prompts, [lengths[True]] * b)
    w = x.size(1)
    heads = d.config.num_key_value_heads
    dim = d.layers[0].self_attn.head_dim
    device = x.device
    seq = torch.tensor([len(q) for q in prompts], device=device, dtype=torch.int32)
    starts = torch.cat([seq + lengths[raw] - w for raw in (True, False)]).long()
    positions = starts[:, None] + torch.arange(w + limit - 1, device=device)
    angles = d.rotary_emb(x, positions)
    cache = []
    prefix_bytes = suffix_bytes = 0
    for i, high in enumerate(chosen):
        raw = [j in high for j in range(heads)]
        sizes = [lengths[r] for r in raw]
        ends = torch.tensor([0, *sizes], device=device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        keys, values = [
            torch.cat([sources[r][i][f][0, j] for j, r in enumerate(raw)])[:, None] for f in (0, 1)
        ]
        rows = torch.arange(b, device=device)[:, None] + b * torch.tensor(
            [int(not r) for r in raw], device=device
        )
        suffix_k = x.new_empty((b, w + limit, heads, dim))
        suffix_v = torch.empty_like(suffix_k)
        prefix_bytes += keys.untyped_storage().nbytes() + values.untyped_storage().nbytes()
        suffix_bytes += suffix_k.untyped_storage().nbytes() + suffix_v.untyped_storage().nbytes()
        cache.append(Prefix(keys, values, ends, max(sizes), rows.flatten(), suffix_k, suffix_v))
    return (
        x,
        angles,
        cache,
        seq,
        dict(
            prefix_mib=prefix_bytes / 2**20,
            stored_mib=(prefix_bytes + suffix_bytes) / 2**20,
            private_mib=(prefix_bytes * b + suffix_bytes) / 2**20,
        ),
    )


def attention(layer, qkv, state, rotary, ends, seq, step, index):
    q, k, v = qkv
    b, h, w, d = k.shape
    g = q.size(1) // h
    a = [x.index_select(0, state.rows) for x in rotary]
    q, k = apply_rotary_pos_emb(q.reshape(b * h, g, w, d), k.reshape(b * h, 1, w, d), *a)
    # 变长序列的批次维是 KV 头。来自不同问题的查询行只读取同一头的文档 KV。
    all_q = q.view(b, h, g, w, d).permute(1, 0, 3, 2, 4).reshape(h * b * w, g, d)
    prefix, p_lse, _ = flash_attn_varlen_func(
        all_q,
        state.keys,
        state.values,
        ends,
        state.ends,
        b * w,
        state.longest,
        softmax_scale=layer.self_attn.scaling,
        causal=False,
        return_attn_probs=True,
    )
    prefix = prefix.view(h, b, w, g, d).permute(1, 2, 0, 3, 4)
    p_lse = p_lse.reshape(g, h, b, w).permute(2, 3, 1, 0)
    keys = k.view(b, h, w, d).transpose(1, 2)
    values = v.transpose(1, 2)
    if step == 0:
        batch, src, dst = index
        state.suffix_k[batch, dst] = keys[batch, src]
        state.suffix_v[batch, dst] = values[batch, src]
        keys = values = None
    suffix, s_lse = flash_attn_with_kvcache(
        q.reshape(b, h * g, w, d).transpose(1, 2),
        state.suffix_k,
        state.suffix_v,
        k=keys,
        v=values,
        cache_seqlens=seq if step == 0 else seq + step - 1,
        softmax_scale=layer.self_attn.scaling,
        causal=True,
        num_splits=1,
        return_softmax_lse=True,
    )
    suffix = suffix.view(b, w, h, g, d)
    s_lse = s_lse.view(b, h, g, w).permute(0, 3, 1, 2)
    weight = torch.sigmoid(s_lse - p_lse)[..., None]
    result = torch.lerp(prefix.float(), suffix.float(), weight)
    return result.to(q.dtype).flatten(2, 3)


def cascade_decode(model, prompts, sources, chosen, limit, eos, reference):
    prompt, rotary, cache, seq, size = prepare(model, prompts, sources, chosen, limit)
    b, width, _ = prompt.shape
    d = model.decoder
    position = torch.arange(width, device=prompt.device)[None, :] + seq[:, None] - width
    valid = position >= 0
    batch, src = valid.nonzero(as_tuple=True)
    index = (batch, src, position[batch, src])
    boundary = (
        torch.arange(d.config.num_key_value_heads + 1, device=prompt.device, dtype=torch.int32) * b
    )
    done = torch.zeros(b, device=prompt.device, dtype=torch.bool)
    hidden = prompt
    tokens = []
    errors = []
    for step in range(limit):
        start = 0 if step == 0 else width + step - 1
        angles = tuple(x[:, start : start + hidden.size(1)] for x in rotary)
        ends = boundary * hidden.size(1)
        for i, (layer, prefix) in enumerate(zip(d.layers, cache, strict=True)):
            projections = project(layer, hidden)
            result = attention(layer, projections, prefix, angles, ends, seq, step, index)
            if step == 0:
                result.masked_fill_(~valid[:, :, None, None], 0)
            if reference is not None:
                alt = grouped(
                    layer,
                    projections,
                    reference[1][i],
                    angles,
                    reference[3],
                    step - 1 if step else None,
                )
                if step == 0:
                    alt.masked_fill_(~valid[:, :, None, None], 0)
                errors.append((result.float() - alt.float()).norm() / alt.float().norm())
            hidden = finish_layer(layer, hidden, result)
        token = model.lm_head(d.norm(hidden)[:, -1]).argmax(-1).masked_fill(done, eos[0])
        tokens.append(token)
        done |= torch.isin(token, eos)
        if done.all():
            break
        hidden = d.embed_tokens(token[:, None])
    if errors:
        err = float(torch.stack(errors).max())
        if not err <= 0.015:
            raise ValueError(f"共享文档的两段与整页注意力差异过大 {err}")
        print(f"{b} 道题，{len(errors)} 次注意力，两段读出的最大相对 RMS {err:.6g}", flush=True)
    return torch.stack(tokens, 1), done, size
