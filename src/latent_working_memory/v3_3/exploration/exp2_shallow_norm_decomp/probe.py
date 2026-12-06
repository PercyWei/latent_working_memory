"""分块采集残差流模长，并分解末位问题 token 的逐层注意力输出。"""

import math

import torch
import torch.nn.functional as F
from torch.func import functional_call
from transformers import DynamicCache
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from .. import REGIONS
from ..probe import _lm, _region_map, _working_cache


@torch.inference_mode()
def prefill_with_residual_norms(decoder, prefix, region_ids_prefix, chunk_size=4096):
    """返回原生 KV cache 和 CPU [layers, 3] 区域平均残差 L2 模长。"""
    labels = torch.as_tensor(region_ids_prefix, device="cpu")
    if labels.shape != (len(prefix),) or not ((0 <= labels) & (labels < 3)).all():
        raise ValueError("prefix region IDs must assign every token to one of the three regions")
    if not len(prefix) or chunk_size < 1:
        raise ValueError("prefix and chunk size must be nonempty")
    lm = _lm(decoder)
    sums = prefix.new_zeros((len(lm.model.layers), 3), dtype=torch.float32)
    masks = None

    def capture(index):
        def accumulate(_module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            norms = torch.linalg.vector_norm(hidden[0], dim=-1, dtype=torch.float32)
            sums[index].add_(masks @ norms)

        return accumulate

    handles = []
    cache = DynamicCache()
    try:
        for index, layer in enumerate(lm.model.layers):
            handles.append(layer.register_forward_pre_hook(capture(index), with_kwargs=True))
        for start in range(0, len(prefix), chunk_size):
            end = start + chunk_size
            masks = (torch.arange(3)[:, None] == labels[start:end]).to(prefix.device, torch.float32)
            cache = lm.model(
                inputs_embeds=prefix[None, start:end], past_key_values=cache, use_cache=True,
                return_dict=True,
            ).past_key_values
    finally:
        for handle in handles:
            handle.remove()
    counts = (torch.arange(3)[:, None] == labels).sum(dim=1)
    return cache, sums.cpu() / counts.clamp_min(1)


def _ratio(numerator, denominator):
    return torch.where(denominator > 0, numerator / denominator, 0.0)


def _region_factors(scores_last, lse_all, values, groups):
    """从共享的全序列归一化常数得到逐头 A、S、R 和局部输出。"""
    values = values.float()
    weights = (scores_last - lse_all[:, None]).exp()
    grouped = weights.reshape(values.size(0), groups, -1)
    pre = torch.bmm(grouped, values).flatten(0, 1)
    weighted_norm = torch.bmm(grouped, values.norm(dim=-1, keepdim=True)).flatten()
    mass = weights.sum(dim=-1)
    return mass, _ratio(weighted_norm, mass), _ratio(pre.norm(dim=-1), weighted_norm), pre


def _project(attn, pre_o):
    """通过原投影模块以 FP32 计算纯线性部分，包含当前生效的 LoRA。"""
    projection = attn.o_proj
    heads = pre_o.size(-2)
    flat = pre_o.flatten(-2)
    diagonal = torch.eye(heads, device=pre_o.device, dtype=pre_o.dtype)
    blocks = (pre_o.unsqueeze(-2) * diagonal.unsqueeze(-1)).flatten(-2)
    inputs = torch.cat((flat.unsqueeze(-2), blocks), dim=-2)
    parameters = dict(projection.named_parameters())
    biased = any(name.rsplit(".", 1)[-1] == "bias" for name in parameters)
    if biased:
        inputs = torch.cat((inputs, torch.zeros_like(inputs[..., :1, :])), dim=-2)
    fp32 = {
        name: parameter.float()
        for name, parameter in parameters.items()
        if parameter.dtype != torch.float32
    }
    outputs = functional_call(projection, fp32, (inputs,)) if fp32 else projection(inputs)
    bias = outputs[..., -1, :] if biased else None
    if bias is not None:
        outputs = outputs[..., :-1, :] - bias.unsqueeze(-2)
    return outputs[..., 0, :], outputs[..., 1:, :], bias


def _output_metrics(scores_last, lse_all, values, indices, groups, attn, residual_norms):
    weights = (scores_last - lse_all[:, None]).exp().reshape(values.size(0), groups, -1)
    total_pre = torch.bmm(weights, values.float()).flatten(0, 1)
    rows = dict.fromkeys(REGIONS)
    pre_outputs, populated = [total_pre], []
    for name, positions in zip(REGIONS, indices, strict=True):
        if positions.numel() == 0:
            continue
        scores = scores_last.index_select(1, positions)
        region_values = values.index_select(1, positions).float()
        mass, s_attn, r_attn, pre = _region_factors(scores, lse_all, region_values, groups)
        lse = scores.logsumexp(dim=-1).mean()
        eligible = scores != -math.inf
        logit_mean = (scores.masked_fill(~eligible, 0).sum(dim=-1)
                      / eligible.sum(dim=-1).clamp_min(1)).mean()
        logit_max = scores.amax(dim=-1).mean()
        pre_norm = pre.norm(dim=-1)
        kv_v_norm = region_values.norm(dim=-1).mean(dim=1)
        kv_r_bias = region_values.mean(dim=1).norm(dim=-1) / kv_v_norm.clamp_min(
            torch.finfo(region_values.dtype).tiny
        )
        stats = torch.stack((
            mass.mean(), lse, logit_mean, logit_max, s_attn.mean(), r_attn.mean(),
            pre_norm.mean(), kv_v_norm.mean(), kv_r_bias.mean(),
        )).tolist()
        row = dict(zip((
            "mass", "lse", "mean_logit", "max_logit", "s_attn", "r_attn", "pre_o_norm",
            "unweighted_v_norm", "unweighted_r_bias",
        ), stats, strict=True))
        row["eff_per_token_logit"] = row["lse"] - math.log(len(positions))
        if row["lse"] == -math.inf:
            for key in ("lse", "eff_per_token_logit", "mean_logit", "max_logit"):
                row[key] = None
        row["residual_norm"] = residual_norms[name]
        rows[name] = row
        pre_outputs.append(pre)
        populated.append((name, pre_norm))
        if name == "distractor_soft":
            row["kv_head_unweighted_v_norm"] = kv_v_norm.tolist()
            row["kv_head_unweighted_r_bias"] = kv_r_bias.tolist()
            for key, values_per_head in zip(
                ("head_pre_norm", "head_mass", "head_s_attn", "head_r_attn"),
                torch.stack((pre_norm, mass, s_attn, r_attn)).tolist(), strict=True,
            ):
                row[key] = values_per_head
    post, head_post, bias = _project(attn, torch.stack(pre_outputs))
    total_post = post[0] if bias is None else post[0] + bias[0]
    post_norms = head_post[1:].norm(dim=-1)
    for (name, pre_norm), vector, head_vectors, norms in zip(
        populated, post[1:], head_post[1:], post_norms, strict=True,
    ):
        b, head_total = pre_norm.sum(), norms.sum()
        shares = _ratio(norms, head_total).topk(min(4, len(norms))).values
        rows[name].update(zip(
            ("post_o_norm", "b", "g", "c", "top1_head_share", "top4_head_share"),
            torch.stack((
                vector.norm(), b, _ratio(head_total, b),
                _ratio(head_vectors.sum(dim=0).norm(), head_total), shares[0], shares.sum(),
            )).tolist(), strict=True,
        ))
        if name == "distractor_soft":
            rows[name]["head_post_norm"] = norms.tolist()
    return {
        "regions": rows,
        "total_pre_o_norm": total_pre.norm(dim=-1).mean().item(),
        "total_post_o_norm": total_post.norm().item(),
    }


def _q_metrics(hidden, baseline):
    q = hidden.float()
    norm = q.norm(dim=-1).mean()
    n = len(q)
    intra = (F.normalize(q, dim=-1).sum(dim=0).square().sum() - n) / (n * (n - 1)) if n > 1 else None
    row = {
        "q_norm": norm.item(),
        "q_intra_cosine": intra.item() if intra is not None else None,
        "q_drift_cosine_mean": None,
        "q_drift_cosine_last": None,
        "q_norm_ratio_vs_k0": None,
    }
    if baseline is not None:
        baseline = baseline.to(q.device)
        drift = F.cosine_similarity(q, baseline, dim=-1).clamp(-1, 1)
        drift = torch.where((q == baseline).all(dim=-1), 1.0, drift)
        baseline_norm = baseline.norm(dim=-1).mean()
        mean, last, ratio = torch.stack((drift.mean(), drift[-1], norm / baseline_norm)).tolist()
        row.update(q_drift_cosine_mean=mean, q_drift_cosine_last=last,
                   q_norm_ratio_vs_k0=ratio if math.isfinite(ratio) else None)
    return row


@torch.inference_mode()
def analyze_single_step(decoder, prefix, suffix, regions, text_control=False,
                        baseline_q_hidden=None, prefix_cache=None, prefix_residual_stats=None):
    """读取已准备的前缀与问题，按物理区域统计；text 版保留同样的区域坐标。"""
    lm = _lm(decoder)
    if lm.config.model_type not in {"mistral", "qwen3"} or lm.training:
        raise ValueError("probe requires a Mistral or Qwen3 decoder in evaluation mode")
    if not len(prefix) or not len(suffix):
        raise ValueError("prefix and suffix must be nonempty")
    if baseline_q_hidden is not None and (
        baseline_q_hidden.shape != (len(lm.model.layers), *suffix.shape)
        or baseline_q_hidden.device.type != "cpu"
        or baseline_q_hidden.dtype != torch.float32
    ):
        raise ValueError("baseline Q must be CPU FP32 with the current layer and suffix dimensions")
    ids = _region_map(regions, len(prefix), len(suffix))
    if (prefix_cache is None) != (prefix_residual_stats is None):
        raise ValueError("prefix cache and residual statistics must be supplied together")
    if prefix_cache is None:
        prefix_cache, prefix_residual_stats = prefill_with_residual_norms(lm, prefix, ids[:len(prefix)])
    if prefix_cache.get_seq_length() != len(prefix):
        raise ValueError("prefix cache length differs from the prepared prefix")
    offset, end = len(prefix), len(ids)
    cache = _working_cache(prefix_cache, end, None, 0, False)
    del prefix_cache
    indices = [torch.where(ids == label)[0].to(prefix.device) for label in range(len(REGIONS))]
    positions = torch.arange(offset, end, device=prefix.device)
    key_positions = torch.arange(end, device=prefix.device)
    future = key_positions > positions[:, None]
    hidden = suffix
    rotary = lm.model.rotary_emb(hidden, positions[None])
    layers, q_hidden_states = [], []
    for index, (layer, (keys, values), prefix_norms) in enumerate(
        zip(lm.model.layers, cache, prefix_residual_stats.tolist(), strict=True)
    ):
        baseline = baseline_q_hidden[index] if baseline_q_hidden is not None else None
        row = _q_metrics(hidden, baseline)
        if baseline is None:
            q_hidden_states.append(hidden.to(device="cpu", dtype=torch.float32))

        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        shape = (len(x), -1, attn.head_dim)
        q, k = attn.q_proj(x).view(shape), attn.k_proj(x).view(shape)
        if lm.config.model_type == "qwen3":
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = apply_rotary_pos_emb(q[None], k[None], *rotary, unsqueeze_dim=2)
        keys[:, offset:end] = k[0].transpose(0, 1)
        values[:, offset:end] = attn.v_proj(x).view(shape).transpose(0, 1)
        heads = q.size(2)
        groups = heads // keys.size(0)
        query = q[0].transpose(0, 1).reshape(keys.size(0), groups, len(x), attn.head_dim)
        window = getattr(attn, "sliding_window", lm.config.sliding_window)
        mask = future if window is None else future | (key_positions <= positions[:, None] - window)

        # 读端沿用原探针精度，FP32 分解只跟踪末位 T。
        scores = torch.bmm(query.flatten(1, 2), keys.transpose(1, 2)) * attn.scaling
        scores = scores.view(heads, len(x), end).float().masked_fill_(mask, -math.inf)
        weights = scores.softmax(dim=-1)
        del scores
        grouped = weights.to(values.dtype).view(values.size(0), -1, end)
        heads_out = torch.bmm(grouped, values).view(heads, len(x), attn.head_dim)
        projected = attn.o_proj(heads_out.transpose(0, 1).reshape(len(x), -1))
        del weights, grouped
        scores_last = torch.bmm(query[:, :, -1].float(), keys.float().transpose(1, 2))
        scores_last = scores_last.view(heads, end).mul_(attn.scaling).masked_fill_(mask[-1], -math.inf)
        lse_all = scores_last.logsumexp(dim=-1)
        residual_norms = dict(zip(REGIONS, (*prefix_norms, row["q_norm"]), strict=True))
        row.update(layer=index, lse_all=lse_all.mean().item())
        row.update(_output_metrics(scores_last, lse_all, values, indices, groups, attn, residual_norms))
        layers.append(row)
        hidden = hidden + projected
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    return {"layers": layers,
            "q_hidden_states": torch.stack(q_hidden_states) if q_hidden_states else None}
