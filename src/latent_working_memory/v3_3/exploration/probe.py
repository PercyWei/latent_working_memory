"""原生长前缀预填，显式计算短问题和新生成 token 的逐层注意力。"""

from dataclasses import dataclass
import math

import torch
from peft import PeftModel
from transformers import DynamicCache
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from . import REGIONS


@dataclass
class ProbeResult:
    token_ids: list[int]  # 遵循 benchmark 约定，包含实际生成的 EOS。
    stop_reason: str
    delta_eos: float
    first_logits: torch.Tensor
    hidden_state: torch.Tensor | None
    layers: list[dict]


def eos_margin(logits, eos_id):
    """输入只含生成允许的词表，EOS 可以是首个或末个词表项。"""
    values, indices = logits.float().topk(2)
    competitor = torch.where(indices[0] == eos_id, values[1], values[0])
    return (logits[eos_id].float() - competitor).item()


def value_bias_ratio(values):
    """[KV heads, slots, head_dim]，先按 head 求比值再取均值。"""
    v = values.float()
    bias = v.mean(dim=1).norm(dim=-1)
    scale = v.norm(dim=-1).mean(dim=1)
    return (bias / scale.clamp_min(torch.finfo(v.dtype).tiny)).mean()


def _lm(decoder):
    # LoRA 已注入基座的 q/k/v/o 及 MLP 模块。调用者持有 ICAE 的 disable_adapter 上下文。
    return decoder.get_base_model() if isinstance(decoder, PeftModel) else decoder


@torch.inference_mode()
def prefill(decoder, prefix, chunk_size=4096, before_chunk=None):
    """按块预填长前缀以控制 40GB 卡峰值显存；因果掩码下与整段预填等价。"""
    lm = _lm(decoder)
    cache = DynamicCache()
    for start in range(0, len(prefix), chunk_size):
        end = min(start + chunk_size, len(prefix))
        if before_chunk is not None:
            before_chunk(start, end)
        cache = lm.model(
            inputs_embeds=prefix[None, start:end],
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        ).past_key_values
    return cache


def _region_map(regions, prefix_length, suffix_length):
    length = prefix_length + suffix_length
    ids = torch.full((length,), -1, dtype=torch.int8)
    if set(regions) != set(REGIONS):
        raise ValueError(f"expected the four regions {REGIONS}")
    for label, name in enumerate(REGIONS):
        for start, end in regions[name]:
            if not 0 <= start < end <= length or (ids[start:end] >= 0).any():
                raise ValueError(f"overlapping or invalid {name} interval [{start}, {end})")
            ids[start:end] = label
    if (ids < 0).any() or (ids[:prefix_length] == 3).any() or (ids[prefix_length:] != 3).any():
        raise ValueError("regions must partition the prefix and terminate in the question suffix")
    return ids


def _working_cache(cache, capacity, soft, start_layer, demean):
    """预留本题问题和生成空间；校准使用私有缓存，同一原生前缀可复用于其他题或 γ。"""
    buffers = []
    for index, (prefix_keys, prefix_values) in enumerate(cache):
        keys, values = (
            x.new_empty(x.shape[1], capacity, x.shape[-1]) for x in (prefix_keys, prefix_values)
        )
        length = prefix_keys.size(2)
        keys[:, :length] = prefix_keys[0]
        values[:, :length] = prefix_values[0]
        if demean and index >= start_layer:
            selected = values.index_select(1, soft).float()
            selected -= selected.mean(dim=1, keepdim=True)
            values.index_copy_(1, soft, selected.to(values.dtype))
        buffers.append((keys, values))
    return buffers


def _read(lm, hidden, offset, cache, region_masks, soft, bias, start_layer, collect, observe=None):
    # 只构造 [短查询数, 有效 KV 长度] 的因果掩码，保留绝对 RoPE 位置。
    end = offset + len(hidden)
    positions = torch.arange(offset, end, device=hidden.device)
    key_positions = torch.arange(end, device=hidden.device)
    future = key_positions > positions[:, None]
    rotary = lm.model.rotary_emb(hidden, positions[None])
    metrics = []
    for index, (layer, (keys, values)) in enumerate(zip(lm.model.layers, cache, strict=True)):
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        shape = (len(x), -1, attn.head_dim)
        q = attn.q_proj(x).view(shape)
        k = attn.k_proj(x).view(shape)
        if lm.config.model_type == "qwen3":
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = apply_rotary_pos_emb(q[None], k[None], *rotary, unsqueeze_dim=2)
        keys[:, offset:end] = k[0].transpose(0, 1)
        values[:, offset:end] = attn.v_proj(x).view(shape).transpose(0, 1)

        # GQA 的每组查询共用一份 K/V，通过合并组内查询与时间维避免复制长缓存。
        heads = q.size(2)
        query = q[0].transpose(0, 1).reshape(keys.size(0), -1, attn.head_dim)
        scores = torch.bmm(query, keys[:, :end].transpose(1, 2)) * attn.scaling
        scores = scores.view(heads, len(x), end).float()
        if index >= start_layer and bias is not None:
            scores -= bias[:end]
        window = getattr(attn, "sliding_window", lm.config.sliding_window)
        mask = future if window is None else future | (key_positions <= positions[:, None] - window)
        scores.masked_fill_(mask, -math.inf)
        if observe is not None:
            observe(index, hidden, scores[:, -1], values[:, :end])
        weights = scores.softmax(dim=-1)
        del scores
        grouped = weights.to(values.dtype).view(values.size(0), -1, end)
        heads_out = torch.bmm(grouped, values[:, :end]).view(heads, len(x), attn.head_dim)
        projected = attn.o_proj(heads_out.transpose(0, 1).reshape(len(x), -1))
        if collect:
            mass = torch.mv(region_masks, weights[:, -1].mean(dim=0))
            metrics.append(torch.cat((
                mass, torch.stack((
                    heads_out[:, -1].float().norm(dim=-1).mean(),
                    projected[-1].float().norm(),
                    value_bias_ratio(values.index_select(1, soft)),
                )),
            )))
        del weights, grouped
        hidden = hidden + projected
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    return lm.model.norm(hidden[-1:]), metrics


def _layer_records(metrics):
    records = []
    for index, (sink, evidence, distractor, question, pre, post, bias) in enumerate(
        torch.stack(metrics).tolist()
    ):
        # 四区在同一 FP32 分布上求和，消除区域浮点累加的舍入误差。
        total = math.fsum((sink, evidence, distractor, question))
        mass = [v / total for v in (sink, evidence, distractor)]
        mass.append(1.0 - sum(mass))
        records.append(dict(
            zip(REGIONS, mass, strict=True),
            layer=index, pre_o_norm=pre, post_o_norm=post, r_bias=bias,
        ))
    return records


def _greedy(lm, hidden, offset, cache, eos_id, max_new_tokens, vocab_size, bias=None, start_layer=0):
    head = lm.get_output_embeddings()
    first = head(hidden)[0, :vocab_size]
    first_logits = first.float().cpu()
    token = first.argmax().item()
    token_ids = [token]
    while token != eos_id and len(token_ids) < max_new_tokens:
        embeds = lm.get_input_embeddings()(torch.tensor([token], device=hidden.device))
        hidden, _ = _read(lm, embeds, offset + len(token_ids) - 1, cache,
                          None, None, bias, start_layer, False)
        token = head(hidden)[0, :vocab_size].argmax().item()
        token_ids.append(token)
    return token_ids, "eos" if token == eos_id else "max_new_tokens", first_logits


@torch.inference_mode()
def decode(decoder, prefix, suffix, regions, eos_id, max_new_tokens, vocab_size=None,
           gamma=0.0, m0=128, start_layer=8, clamp_ratio=True, demean_soft_values=False,
           collect_metrics=True, text_control=False, prefix_cache=None):
    """单题贪心；区域为完整输入零起点半开区间，普通词替换保留干扰区坐标。"""
    lm = _lm(decoder)
    if lm.config.model_type not in {"mistral", "qwen3"} or lm.training:
        raise ValueError("probe requires a Mistral or Qwen3 decoder in evaluation mode")
    if not len(prefix) or not len(suffix) or max_new_tokens <= 0:
        raise ValueError("prefix, suffix and generation budget must be nonempty")
    if not math.isfinite(gamma) or m0 <= 0 or start_layer < 0:
        raise ValueError("gamma must be finite, m0 positive and start_layer nonnegative")
    ids = _region_map(regions, len(prefix), len(suffix))
    soft = torch.where((ids == 1) | ((ids == 2) & (not text_control)))[0].to(prefix.device)
    if not len(soft):
        raise ValueError("expected at least one soft token for calibration and value statistics")
    region_masks = (ids == torch.arange(4)[:, None]).to(prefix.device, torch.float32)
    capacity = len(ids) + max_new_tokens - 1
    bias = None
    if gamma:
        ratio = len(soft) / m0
        bias = prefix.new_zeros(capacity, dtype=torch.float32)
        bias[soft] = gamma * math.log(max(1.0, ratio) if clamp_ratio else ratio)

    if prefix_cache is None:
        prefix_cache = prefill(lm, prefix)
    if prefix_cache.get_seq_length() != len(prefix):
        raise ValueError("prefix cache length differs from the prepared prefix")
    cache = _working_cache(prefix_cache, capacity, soft, start_layer, demean_soft_values)
    del prefix_cache
    hidden, metrics = _read(
        lm, suffix, len(prefix), cache, region_masks, soft, bias, start_layer, collect_metrics,
    )
    hidden_state = hidden[0].float().cpu() if collect_metrics else None
    token_ids, stop_reason, first_logits = _greedy(
        lm, hidden, len(ids), cache, eos_id, max_new_tokens, vocab_size, bias, start_layer,
    )
    return ProbeResult(
        token_ids, stop_reason, eos_margin(first_logits, eos_id),
        first_logits, hidden_state, _layer_records(metrics) if collect_metrics else [],
    )
