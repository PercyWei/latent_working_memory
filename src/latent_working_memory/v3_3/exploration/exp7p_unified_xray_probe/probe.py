"""单次预填和问题前向，按四区采集几何统计并复用双折样本外回填。"""

from collections import defaultdict
import math

import torch
import torch.nn.functional as F
from torch.func import functional_call
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, eager_attention_forward

from .. import REGIONS
from ..exp3_soft_token_geometry.probe import mean_cosine
from ..exp7_unified_xray_probe.probe import (
    _KeyEnergy,
    _OOSCache,
    _accumulate_kv,
    OOSAccumulator as OOSAccumulator,
    backfill_oos as backfill_oos,
    distractor_phase_indices as distractor_phase_indices,
)
from ..probe import _lm, _region_map, prefill


PREFIX_REGIONS = REGIONS[:-1]


class L0HiddenAccumulator:
    """只为实际出现的 L0 区域和词表各建一张 FP64 Gram 矩阵。"""

    def __init__(self, hidden_size, device):
        self.count = 0
        self.sum = torch.zeros(hidden_size, dtype=torch.float64, device=device)
        self.sum_norm = self.sum.new_zeros(())
        self.gram = self.sum.new_zeros(hidden_size, hidden_size)

    def update(self, x):
        x = x.double()
        self.count += len(x)
        self.sum.add_(x.sum(0))
        self.sum_norm.add_(x.norm(dim=-1).sum())
        self.gram.addmm_(x.T, x)

    def state_dict(self):
        return {
            "count": self.count, "sum": self.sum.cpu(),
            "sum_norm": self.sum_norm.cpu(), "gram": self.gram.cpu(),
        }

    @classmethod
    def from_state_dict(cls, state):
        acc = cls(len(state["sum"]), "cpu")
        acc.merge_state_(state)
        return acc

    def merge_state_(self, state):
        self.count += state["count"]
        self.sum.add_(state["sum"].to(self.sum))
        self.sum_norm.add_(state["sum_norm"].to(self.sum_norm))
        self.gram.add_(state["gram"].to(self.gram))

    def centered_basis(self):
        mean = self.sum / max(1, self.count)
        if self.count < 2:
            return mean, None
        cov = (self.gram / self.count).addr_(mean, mean, alpha=-1)
        scale = self.gram.trace() / self.count
        if cov.trace() <= scale * 1e-12:
            return mean, None
        k = min(16, len(mean))
        _, basis = torch.linalg.eigh(cov)
        return mean, basis[:, -k:].clone()

    def summary(self, vocab):
        _, vocab_basis, vocab_norm = vocab
        _, basis = self.centered_basis()
        angle = None
        if basis is not None and vocab_basis is not None:
            singular = torch.linalg.svdvals(basis.T @ vocab_basis.to(basis)).clamp(0, 1)
            angle = float(singular.acos().rad2deg().mean())
        norm = float(self.sum_norm / self.count) if self.count else None
        return {
            "tokens": self.count,
            "mean_norm": norm,
            "norm_ratio_vs_vocab": norm / vocab_norm if norm is not None and vocab_norm else None,
            "subspace_angle_mean_vs_vocab": angle,
        }


@torch.inference_mode()
def vocab_baseline(weight, vocab_size=None):
    stats = L0HiddenAccumulator(weight.size(1), weight.device)
    for block in weight[:vocab_size].split(4096):
        stats.update(block)
    mean, basis = stats.centered_basis()
    mean_norm = float(stats.sum_norm / stats.count)
    return {
        "tokens": stats.count, "mean_norm": mean_norm, "mean_vector_norm": float(mean.norm()),
    }, (mean.cpu(), basis.cpu() if basis is not None else None, mean_norm)


class GeometryAccumulator:
    """一个条件、一个 cohort 的跨题统计。相位按题累计可见曝光与注意力质量。"""

    def __init__(self, phase_kind, phase_period):
        self.l0_hidden = {}
        self.keys = defaultdict(lambda: {region: _KeyEnergy() for region in REGIONS})
        self.phase_kind = phase_kind
        self.phase_period = phase_period
        self.phase = {}
        self.final_hidden_sum = None
        self.final_hidden_count = 0
        self.final_hidden_zero_count = 0

    def state_dict(self):
        return {
            "phase_kind": self.phase_kind, "phase_period": self.phase_period,
            "final_hidden_sum": self.final_hidden_sum,
            "final_hidden_count": self.final_hidden_count,
            "final_hidden_zero_count": self.final_hidden_zero_count,
            "l0_hidden": {name: acc.state_dict() for name, acc in self.l0_hidden.items()},
            "keys": {
                layer: {name: acc.state_dict() for name, acc in regions.items()}
                for layer, regions in self.keys.items()
            },
            "phase": {layer: data.cpu() for layer, data in self.phase.items()},
        }

    def merge_state_(self, state):
        phase = state["phase_kind"], state["phase_period"]
        if self.phase_kind is None and self.phase_period is None:
            self.phase_kind, self.phase_period = phase
        elif (self.phase_kind, self.phase_period) != phase:
            raise ValueError("phase_kind and phase_period must match across shards")
        if state["final_hidden_count"]:
            self._add_final_hidden(state["final_hidden_sum"], state["final_hidden_count"])
        self.final_hidden_zero_count += state["final_hidden_zero_count"]
        for name, hidden in state["l0_hidden"].items():
            if name in self.l0_hidden:
                self.l0_hidden[name].merge_state_(hidden)
            else:
                self.l0_hidden[name] = L0HiddenAccumulator.from_state_dict(hidden)
        for layer, regions in state["keys"].items():
            for name, energy in regions.items():
                self.keys[layer][name].merge_state_(energy)
        for layer, data in state["phase"].items():
            if layer in self.phase:
                self.phase[layer].add_(data)
            else:
                self.phase[layer] = data.clone()

    def _add_final_hidden(self, unit_sum, count):
        if self.final_hidden_sum is None:
            self.final_hidden_sum = unit_sum.clone()
        else:
            self.final_hidden_sum.add_(unit_sum)
        self.final_hidden_count += count

    def update_final_hidden(self, hidden):
        vector = hidden.to("cpu", torch.float64)
        norm = vector.norm()
        if norm:
            self._add_final_hidden(vector / norm, 1)
        else:
            self.final_hidden_zero_count += 1

    def update_hidden(self, region, vectors):
        if region not in self.l0_hidden:
            self.l0_hidden[region] = L0HiddenAccumulator(vectors.size(-1), vectors.device)
        self.l0_hidden[region].update(vectors)

    def update_phase(self, layer, phases, probs, head_mass):
        total = head_mass.double().sum()
        if not total:
            return
        if layer not in self.phase:
            self.phase[layer] = torch.zeros(2, self.phase_period, device=probs.device,
                                            dtype=torch.float64)
        mass, exposure = self.phase[layer]
        weights = head_mass.double() / total
        mass.index_add_(0, phases, weights @ probs)
        exposure.index_add_(0, phases, weights.new_full((len(phases),), 1 / len(phases)))

    def summary(self, vocab, text_reference=None):
        phases = {}
        for layer, data in self.phase.items():
            mass, exposure = data.tolist()
            phases[str(layer)] = {
                "phase_mass": mass, "phase_exposure": exposure,
                "phase_lift": [m / n if n else None for m, n in zip(mass, exposure, strict=True)],
            }
        # 单位向量和的平方模扣除自配对，即所有有序异题对的余弦之和。
        n = self.final_hidden_count
        pairs = n * (n - 1) // 2
        cosine = None
        if pairs:
            total = self.final_hidden_sum.square().sum() - n
            cosine = float((total / (2 * pairs)).clamp(-1, 1))
        return {
            "final_hidden_pair_cosine": cosine,
            "final_hidden_pairs": pairs,
            "zero_final_hidden_states": self.final_hidden_zero_count,
            "l0_hidden": {
                name: self.l0_hidden[name].summary(vocab) if name in self.l0_hidden else None
                for name in REGIONS
            },
            "k_pre_rope_p_global": {
                str(i): {name: acc.p_global() for name, acc in regions.items()}
                for i, regions in self.keys.items()
            },
            "k_pre_rope_erank_centered": {
                str(i): {name: acc.erank_centered() for name, acc in regions.items()}
                for i, regions in self.keys.items()
            },
            "k_pre_rope_mean_cos_vs_text": {
                str(i): (
                    mean_cosine(regions["distractor_soft"].mean(),
                                text_reference.keys[i]["distractor_soft"].mean())
                    if text_reference is not None and i in text_reference.keys else None
                )
                for i, regions in self.keys.items()
            },
            "distractor_phase_lift": {
                "phase_kind": self.phase_kind, "phase_period": self.phase_period, "layers": phases,
            },
        }


def _prefix_chunks(ids, session_spans, excluded_sessions, device, chunk_size):
    """预填和逐层 K/V 统计共用块内坐标。"""
    fit_mask = ids == REGIONS.index("distractor_soft")
    for session in excluded_sessions:
        fit_mask[session_spans[session].positions] = False
    chunks = {}
    for start in range(0, len(ids), chunk_size):
        sl = slice(start, min(start + chunk_size, len(ids)))
        positions = {name: torch.where(ids[sl] == i)[0].to(device)
                     for i, name in enumerate(PREFIX_REGIONS)}
        fit = (torch.where(fit_mask[sl])[0].to(device) if excluded_sessions
               else positions["distractor_soft"])
        chunks[start] = sl, positions, fit
    return chunks


def _prefill(lm, prefix, chunks, indices, accumulator, chunk_size):
    """按块累计逐位置余弦，最后按各区域的完整长度求均值。"""
    depth = len(lm.model.layers)
    sums = {name: prefix.new_zeros(depth, dtype=torch.float64) for name in PREFIX_REGIONS}
    positions = h0 = None

    def before_chunk(start, end):
        nonlocal positions, h0
        _, positions, _ = chunks[start]
        h0 = prefix[start:end].float()

    def capture(index):
        def accumulate(_module, args, kwargs):
            hidden = (args[0] if args else kwargs["hidden_states"])[0]
            cosine = F.cosine_similarity(hidden.float(), h0, dim=-1)
            for name, pos in positions.items():
                if len(pos):
                    if index == 0 and accumulator is not None:
                        accumulator.update_hidden(name, hidden.index_select(0, pos))
                    sums[name][index].add_(cosine.index_select(0, pos).sum(dtype=torch.float64))
        return accumulate

    handles = []
    try:
        for index, layer in enumerate(lm.model.layers):
            handles.append(layer.register_forward_pre_hook(capture(index), with_kwargs=True))
        cache = prefill(lm, prefix, chunk_size, before_chunk)
    finally:
        for handle in handles:
            handle.remove()
    return cache, {
        name: (total / len(indices[name])).tolist() if len(indices[name]) else [None] * depth
        for name, total in sums.items()
    }


def _post_o_norms(projection, pre):
    """四区及其向量和共用一次 FP32 投影，保留当前 adapter 并扣除偏置。"""
    params = {
        name: torch.zeros_like(p, dtype=torch.float32) if name.endswith("bias") else p.float()
        for name, p in projection.named_parameters()
    }
    batch = torch.cat((pre, pre.sum(dim=0, keepdim=True)))
    return functional_call(projection, params, (batch,)).norm(dim=-1).tolist()


def _score_regions(index, attn, q_last, keys, values, indices, left, cosines, accumulator,
                   phase_by_pos, cache_oos):
    """末位打分只看滑窗内的位置，V 偏置统计覆盖物理区域的全部位置。"""
    heads, dim = q_last.shape
    kv_heads, end, _ = keys.shape
    query = q_last.float().reshape(kv_heads, -1, dim)
    scores = torch.bmm(query, keys.float().transpose(1, 2)).view(heads, end)
    scores.mul_(attn.scaling)
    scores[:, :left] = -math.inf
    lse_all = scores.logsumexp(-1)
    pre = scores.new_zeros(len(REGIONS), heads * dim)
    regions = {}
    cache = None
    for i, name in enumerate(REGIONS):
        pos = indices[name]
        visible = pos[pos >= left] if left else pos
        region = regions[name] = {
            "tokens": len(pos), "eligible_tokens": len(visible),
            "head_lse": None, "head_mean_logit": None,
            "cos_to_l0": cosines[name], "v_r_bias_raw": None,
        }
        if name == "distractor_soft":
            region.update(
                top10_position=None, top10_logit=None, head_c10=None, head_r_eff=None,
                v_r_bias_debias_mean=None, head_lse_bias_only=None,
                head_mean_logit_bias_only=None, top10_bias_logit=None,
            )
        if not len(pos):
            continue
        raw = values.index_select(1, pos).float()
        v_mean = raw.mean(dim=1)
        v_raw_norm = raw.norm(dim=-1).mean(dim=1)
        ratio = v_mean.norm(dim=-1) / v_raw_norm.clamp_min(torch.finfo(raw.dtype).tiny)
        region["v_r_bias_raw"] = float(ratio.mean())
        if cache_oos and name == "distractor_soft":
            cache = _OOSCache(v_mean.cpu(), v_raw_norm.cpu(),
                              q_last.to("cpu", torch.bfloat16, copy=True) if len(visible) else None)
        if not len(visible):
            continue

        # 可见位置是原区域有序位置的后缀。用全序列分母保留每个头分到该区的质量。
        logits = scores.index_select(1, visible)
        lse = logits.logsumexp(-1)
        region["head_lse"] = lse.tolist()
        region["head_mean_logit"] = logits.mean(dim=-1).tolist()
        weights = (logits - lse_all[:, None]).exp().view(kv_heads, -1, len(visible))
        pre[i] = torch.bmm(weights, raw[:, -len(visible):]).flatten()
        if name != "distractor_soft":
            continue

        probs = logits.softmax(dim=-1, dtype=torch.float64)
        entropy = -torch.special.xlogy(probs, probs).sum(dim=-1)
        top, ranks = logits.topk(min(10, len(visible)), sorted=True)
        c10 = probs.gather(1, ranks).sum(dim=-1).clamp_max(1)
        if len(visible) <= 10:
            c10.fill_(1)
        region.update(
            top10_position=visible[ranks].tolist(), top10_logit=top.tolist(),
            head_c10=c10.tolist(),
            head_r_eff=(entropy.exp() / len(visible)).clamp(0, 1).tolist(),
        )
        if accumulator is not None and phase_by_pos is not None:
            accumulator.update_phase(index, phase_by_pos[visible], probs, (lse - lse_all).exp())

    norms = _post_o_norms(attn.o_proj, pre)
    for name, norm in zip(REGIONS, norms[:-1], strict=True):
        regions[name]["post_o_norm"] = norm
    return regions, norms[-1], cache


def _advance(layer, hidden, q, keys, values, positions, window):
    """沿用模型的 attention 实现。FlashAttention 2 原生处理右对齐因果掩码和滑窗。"""
    attn = layer.self_attn
    implementation = attn.config._attn_implementation
    attention = (eager_attention_forward if implementation == "eager"
                 else ALL_ATTENTION_FUNCTIONS[implementation])
    mask = None
    if implementation != "flash_attention_2":
        query_pos = positions[-len(hidden):, None]
        blocked = positions > query_pos
        if window is not None:
            blocked |= positions <= query_pos - window
        mask = hidden.new_zeros(blocked.shape).masked_fill_(blocked, -math.inf)[None, None]
    out, _ = attention(attn, q[None], keys[None], values[None], mask,
                       scaling=attn.scaling, sliding_window=window)
    h_mid = hidden + attn.o_proj(out.reshape(len(hidden), -1))
    return h_mid, h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))


@torch.inference_mode()
def analyze_single_step(decoder, prefix, suffix, regions, session_spans, baseline_in=None,
                        baseline_mid=None, accumulator=None, oos_accumulator=None,
                        excluded_sessions=(), chunk_size=8192, phase_by_pos=None):
    """只预填一次。D=0 暂存各层输入、注意力后残差和末层输出，供同题复用。"""
    lm = _lm(decoder)
    if lm.config.model_type not in {"mistral", "qwen3"} or lm.training:
        raise ValueError("probe requires a Mistral or Qwen3 decoder in evaluation mode")
    if not len(prefix) or not len(suffix) or chunk_size < 1:
        raise ValueError("prefix, suffix and chunk size must be nonempty")
    layers = lm.model.layers
    if baseline_in is not None or baseline_mid is not None:
        if (baseline_in is None or baseline_mid is None
                or baseline_in.shape != (len(layers) + 1, *suffix.shape)
                or baseline_mid.shape != (len(layers), *suffix.shape)):
            raise ValueError("D=0 baseline must match the layer and question suffix dimensions")
        ref_in = baseline_in.norm(dim=-1).mean(dim=-1).tolist()
        ref_mid = baseline_mid.norm(dim=-1).mean(dim=-1).tolist()

    offset, device = len(prefix), prefix.device
    ids = _region_map(regions, offset, len(suffix))
    indices = {name: torch.where(ids == i)[0].to(device) for i, name in enumerate(REGIONS)}
    if phase_by_pos is not None:
        phase_by_pos = phase_by_pos.to(device)
    if accumulator is not None:
        accumulator.update_hidden("question_suffix", suffix)
    chunks = _prefix_chunks(ids[:offset], session_spans, excluded_sessions, device, chunk_size)
    cache, prefix_cosines = _prefill(lm, prefix, chunks, indices, accumulator, chunk_size)
    positions = torch.arange(len(ids), device=device)
    rotary_query = lm.model.rotary_emb(suffix, positions[None, offset:])
    rotary_prefix = (lm.model.rotary_emb(prefix, positions[None, :offset])
                     if accumulator is not None or oos_accumulator is not None else None)

    hidden, suffix_h0 = suffix, suffix.float()
    q_norm = float(suffix_h0.norm(dim=-1).mean())
    inputs, mids = [], []
    rows, oos_cache = [], []
    for index, (layer, (prefix_keys, prefix_values)) in enumerate(zip(layers, cache, strict=True)):
        if rotary_prefix is not None:
            _accumulate_kv(index, prefix_keys, prefix_values, rotary_prefix, chunks,
                           accumulator, oos_accumulator)
        h = hidden.float()
        cosines = {name: values[index] for name, values in prefix_cosines.items()}
        cosines["question_suffix"] = float(F.cosine_similarity(h, suffix_h0, dim=-1).mean())
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        shape = (len(x), -1, attn.head_dim)
        q, k = attn.q_proj(x).view(shape), attn.k_proj(x).view(shape)
        if lm.config.model_type == "qwen3":
            q, k = attn.q_norm(q), attn.k_norm(k)
        if accumulator is not None:
            accumulator.keys[index]["question_suffix"].update(k.transpose(0, 1))
        q, k = apply_rotary_pos_emb(q[None], k[None], *rotary_query, unsqueeze_dim=2)
        keys = torch.cat((prefix_keys[0], k[0].transpose(0, 1)), dim=1)
        values = torch.cat((prefix_values[0], attn.v_proj(x).view(shape).transpose(0, 1)), dim=1)
        window = getattr(attn, "sliding_window", lm.config.sliding_window)
        left = max(0, len(ids) - window) if window is not None else 0
        regions_row, post_all, saved = _score_regions(
            index, attn, q[0, -1], keys, values, indices, left, cosines,
            accumulator, phase_by_pos, oos_accumulator is not None,
        )
        if saved is not None:
            oos_cache.append(saved)
        h_mid, hidden = _advance(layer, hidden, q[0].transpose(0, 1), keys, values, positions, window)
        del keys, values

        out_norm = float(hidden.float().norm(dim=-1).mean())
        cosine = ratio = mid_ratio = out_ratio = None
        if baseline_in is None:
            inputs.append(h.cpu())
            mids.append(h_mid.to("cpu", torch.float32))
        else:
            ref = baseline_in[index].to(device)
            cosine = float(F.cosine_similarity(h, ref, dim=-1).clamp(-1, 1).mean())
            ratio = q_norm / ref_in[index] if ref_in[index] else None
            mid_norm = float(h_mid.float().norm(dim=-1).mean())
            mid_ratio = mid_norm / ref_mid[index] if ref_mid[index] else None
            out_ratio = out_norm / ref_in[index + 1] if ref_in[index + 1] else None
        rows.append({
            "layer": index, "regions": regions_row, "post_o_norm_all": post_all,
            "q_norm": q_norm, "q_cosine_vs_d0": cosine, "q_norm_ratio_vs_d0": ratio,
            "q_mid_norm_ratio_vs_d0": mid_ratio, "q_out_norm_ratio_vs_d0": out_ratio,
        })
        q_norm = out_norm

    if accumulator is not None:
        accumulator.update_final_hidden(lm.model.norm(hidden[-1:])[0].float())
    if baseline_in is None:
        inputs.append(hidden.to("cpu", torch.float32))
    return {
        "layers": rows, "oos_cache": oos_cache,
        "baseline_in": torch.stack(inputs) if inputs else None,
        "baseline_mid": torch.stack(mids) if mids else None,
    }
