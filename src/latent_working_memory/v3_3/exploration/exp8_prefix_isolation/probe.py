"""原生问题前向和贪心生成。探针只读末位查询与 KV 缓存。"""

from contextlib import ExitStack
import math

import torch
from transformers.models.mistral.modeling_mistral import rotate_half

from .. import REGIONS
from ..exp7p_unified_xray_probe.probe import _post_o_norm
from ..probe import ProbeResult, _lm, _region_map, eos_margin, prefill, value_bias_ratio


EV, DI = "evidence_soft", "distractor_soft"


class VGeometryAccumulator:
    """单个队列的逐层 V 一阶矩与总能量，按位置加权。"""

    def __init__(self):
        self.question_ids = set()
        self._moments = {}

    def _add(self, key, count, vector_sum, energy):
        if key in self._moments:
            n, prev_sum, prev_energy = self._moments[key]
            count += n
            vector_sum = vector_sum + prev_sum.to(vector_sum)
            energy = energy + prev_energy.to(energy)
        self._moments[key] = count, vector_sum, energy

    def update(self, layer, region, values):
        """values 为 [KV heads, 位置数, head_dim] 的一个分块。"""
        if values.size(1):
            x = values.detach().double()
            self._add((region, layer), x.size(1), x.sum(dim=1), x.square().sum())

    def p_global(self, region, layer):
        if (region, layer) not in self._moments:
            return None
        count, vector_sum, energy = self._moments[region, layer]
        total = float(energy)
        if not total:
            return None
        return min(total, float((vector_sum / count).square().sum()) * count) / total

    def state_dict(self):
        return {
            "question_ids": sorted(self.question_ids),
            "moments": {
                key: (n, vector_sum.cpu(), energy.cpu())
                for key, (n, vector_sum, energy) in self._moments.items()
            },
        }

    def load_state_dict(self, state):
        self.question_ids = set(state["question_ids"])
        self._moments = dict(state["moments"])

    def merge_state_(self, state):
        ids = set(state["question_ids"])
        if ids and ids <= self.question_ids:
            return
        if ids & self.question_ids:
            raise ValueError("cannot merge partially overlapping question sets")
        for key, moments in state["moments"].items():
            self._add(key, *moments)
        self.question_ids.update(ids)


def _value_stats(values, positions, layer, region, accumulator, chunk_size):
    n = len(positions)
    if not n:
        return None
    if n <= chunk_size:
        part = values.index_select(1, positions)
        if accumulator is not None:
            accumulator.update(layer, region, part)
        return value_bias_ratio(part)

    # 长区域先按头累加分子和分母，不能平均各块的偏置比。
    vector_sum = values.new_zeros((values.size(0), values.size(2)), dtype=torch.float64)
    norm_sum = vector_sum.new_zeros(values.size(0))
    for block in positions.split(chunk_size):
        part = values.index_select(1, block).double()
        if accumulator is not None:
            accumulator.update(layer, region, part)
        vector_sum.add_(part.sum(dim=1))
        norm_sum.add_(part.norm(dim=-1).sum(dim=1))
        del part
    scale = (norm_sum / n).clamp_min(torch.finfo(torch.float32).tiny)
    return ((vector_sum / n).norm(dim=-1) / scale).mean().float()


def _read_suffix(lm, suffix, cache):
    """只抓取原生 RoPE 与各层末位 Q，离开本次前向即卸载钩子。"""
    rotary, queries = [], []

    def capture_rotary(_module, _inputs, output):
        rotary.extend(x[0, -1] for x in output)

    def capture_query(_module, _inputs, output):
        cos, sin = rotary
        q = output[0, -1].view(-1, cos.numel())
        queries.append(q * cos + rotate_half(q) * sin)

    with ExitStack() as hooks:
        hooks.enter_context(lm.model.rotary_emb.register_forward_hook(capture_rotary))
        for layer in lm.model.layers:
            attn = layer.self_attn
            projection = attn.q_norm if hasattr(attn, "q_norm") else attn.q_proj
            hooks.enter_context(projection.register_forward_hook(capture_query))
        out = lm.model(inputs_embeds=suffix[None], past_key_values=cache, use_cache=True,
                       return_dict=True)
    return out.last_hidden_state[:, -1, :], out.past_key_values, queries


def _score_regions(attn, q_last, cache_layer, indices, left, chunk_size):
    """按 GQA 分组算末位分数，只将当前块的 K、V 转为 FP32。"""
    keys, values = cache_layer.keys[0], cache_layer.values[0]
    heads, dim = q_last.shape
    kv_heads, end, _ = keys.shape
    query = q_last.float().reshape(kv_heads, -1, dim)
    scores = query.new_empty(kv_heads, query.size(1), end)
    for start in range(left, end, chunk_size):
        stop = min(start + chunk_size, end)
        torch.bmm(query, keys[:, start:stop].float().transpose(1, 2),
                  out=scores[:, :, start:stop])
    scores = scores.view(heads, end)
    scores[:, :left] = -math.inf
    scores[:, left:].mul_(attn.scaling)
    lse_all = scores.logsumexp(-1)

    mass, eff = dict.fromkeys(REGIONS), dict.fromkeys(REGIONS)
    for region, positions in indices.items():
        if len(positions):
            lse = scores.index_select(1, positions).logsumexp(-1)
            mass[region] = (lse - lse_all).exp().mean()
            eff[region] = lse.mean() - math.log(len(positions))
    gap = eff[EV] - eff[DI] if eff[EV] is not None and eff[DI] is not None else None

    post_o = 0.0
    if len(indices[DI]):
        pre = torch.zeros_like(query)
        for block in indices[DI].split(chunk_size):
            weights = scores.index_select(1, block).sub_(lse_all[:, None]).exp_()
            pre.baddbmm_(weights.view(kv_heads, -1, len(block)),
                         values.index_select(1, block).float())
        post_o = _post_o_norm(attn.o_proj, pre)
    return dict(mass=mass, eff_per_token_logit=eff, ev_minus_di_eff=gap, di_post_o_norm=post_o)


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def probe_and_decode(decoder, prefix, suffix, regions, eos_id, max_new_tokens=128,
                     vocab_size=None, chunk_size=8192, prefill_cache=None,
                     v_accumulator=None) -> ProbeResult:
    """消耗已预填的 DynamicCache，问题与续解均走原生模型。"""
    lm = _lm(decoder)
    if lm.training or lm.config.model_type not in {"qwen3", "mistral"}:
        raise ValueError("probe requires a Qwen3 or Mistral decoder in evaluation mode")
    if not len(prefix) or not len(suffix) or max_new_tokens < 1 or chunk_size < 1:
        raise ValueError("prefix, suffix, generation budget and chunk size must be nonempty")
    ids = _region_map(regions, len(prefix), len(suffix))
    if prefill_cache is None:
        prefill_cache = prefill(decoder, prefix, chunk_size)
    if prefill_cache.get_seq_length() != len(prefix):
        raise ValueError("prefix cache length differs from the prepared prefix")

    def visible_indices(left):
        return {
            name: (torch.where(ids[left:] == i)[0] + left).to(prefix.device)
            for i, name in enumerate(REGIONS)
        }

    indices = visible_indices(0)
    rows = []
    for i, layer in enumerate(prefill_cache.layers):
        row = {"layer": i}
        for label, region in (("di", DI), ("ev", EV)):
            row[f"{label}_v_r_bias_raw"] = _value_stats(
                layer.values[0], indices[region], i, region, v_accumulator, chunk_size,
            )
        rows.append(row)

    hidden, cache, queries = _read_suffix(lm, suffix, prefill_cache)
    windows = {0: indices}
    for row, layer, query, kv in zip(rows, lm.model.layers, queries, cache.layers, strict=True):
        attn = layer.self_attn
        window = attn.sliding_window if hasattr(attn, "sliding_window") else lm.config.sliding_window
        left = max(0, len(ids) - window) if window is not None else 0
        if left not in windows:
            windows[left] = visible_indices(left)
        row.update(_score_regions(attn, query, kv, windows[left], left, chunk_size))

    # 逐层标量一次性传回 CPU，保留空区域的 None。
    entries = [
        (fields, key)
        for row in rows for fields in (row, row["mass"], row["eff_per_token_logit"])
        for key, value in fields.items() if isinstance(value, torch.Tensor)
    ]
    scalars = torch.stack([fields[key] for fields, key in entries]).tolist()
    for (fields, key), value in zip(entries, scalars, strict=True):
        fields[key] = value

    embed, head = lm.get_input_embeddings(), lm.get_output_embeddings()
    first_logits = head(hidden)[0, :vocab_size]
    delta_eos = eos_margin(first_logits, eos_id)
    token = first_logits.argmax()
    token_ids = [token.item()]
    while token_ids[-1] != eos_id and len(token_ids) < max_new_tokens:
        out = lm.model(inputs_embeds=embed(token.view(1, 1)), past_key_values=cache,
                       use_cache=True, return_dict=True)
        cache = out.past_key_values
        token = head(out.last_hidden_state[:, -1, :])[0, :vocab_size].argmax()
        token_ids.append(token.item())
    reason = "eos" if token_ids[-1] == eos_id else "max_new_tokens"
    return ProbeResult(token_ids, reason, delta_eos, first_logits.float().cpu(),
                       hidden[0].float().cpu(), rows)
