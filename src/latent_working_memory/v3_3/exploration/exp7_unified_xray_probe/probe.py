"""单次分块预填和问题前向，离线回填对侧折的静态 K/V 偏置。"""

from collections import defaultdict
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.func import functional_call
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.mistral.modeling_mistral import (
    apply_rotary_pos_emb,
    eager_attention_forward,
    rotate_half,
)

from .. import REGIONS
from ..exp3_soft_token_geometry.probe import SOFT_REGIONS, inverse_prefix_rope, mean_cosine
from ..probe import _lm, _region_map, prefill

_WINDOW_PHASES = {
    "compressed": "lclm_window", "simple": "latentpress_window", "gmsa": "gmsa_window",
    "cocom": "cocom_window", "pisco": "pisco_window",
}


def distractor_phase_indices(history, session_spans, regions):
    """返回周期类型、周期及按解码器绝对位置索引的相位，非干扰位置填 -1。"""
    meta = history.metadata
    if "session_encoder_tokens" in meta:
        kind, period = "icae_segment", 128
    elif meta.get("mode") in _WINDOW_PHASES:
        kind = _WINDOW_PHASES[meta["mode"]]
        window, ratio = meta.get("encoder_window_size"), meta.get("compression_ratio")
        if (type(window) is not int or type(ratio) is not int
                or ratio < 1 or window < ratio or (kind != "pisco_window" and window % ratio)):
            return None, None, None
        period = window // ratio
        if kind == "pisco_window" or (kind == "cocom_window" and meta.get("sep")):
            period += 1
    else:
        return None, None, None

    offset = regions["sink_or_system"][0][1]
    phases = torch.full((offset + len(history.slots),), -1, dtype=torch.long)
    for span in session_spans.values():
        if span.region == "distractor_soft":
            phases[span.positions] = (
                span.pos_idx if kind == "icae_segment" else (span.positions - offset) % period
            )
    return kind, period, phases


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
        mean = self.sum / self.count
        cov = (self.gram / self.count).addr_(mean, mean, alpha=-1)
        _, basis = torch.linalg.eigh(cov)
        return mean, basis[:, -16:].clone()

    def summary(self, vocab):
        _, vocab_basis, vocab_norm = vocab
        _, basis = self.centered_basis()
        singular = torch.linalg.svdvals(basis.T @ vocab_basis.to(basis)).clamp(0, 1)
        norm = float(self.sum_norm / self.count)
        return {
            "tokens": self.count,
            "mean_norm": norm,
            "norm_ratio_vs_vocab": norm / vocab_norm if vocab_norm else None,
            "subspace_angle_mean_vs_vocab": float(singular.acos().rad2deg().mean()),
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
    }, (mean.cpu(), basis.cpu(), mean_norm)


class _KeyEnergy:
    def __init__(self):
        self.count = 0
        self.sum = None
        self.gram = None

    def update(self, keys):
        if keys.size(1) == 0:
            return
        x = keys.detach().double()
        self.merge_state_({
            "count": x.size(1), "sum": x.sum(dim=1).cpu(),
            "gram": torch.bmm(x.transpose(1, 2), x).cpu(),
        })

    def state_dict(self):
        return {"count": self.count, "sum": self.sum, "gram": self.gram}

    def merge_state_(self, state):
        if not state["count"]:
            return
        if self.count:
            self.sum.add_(state["sum"])
            self.gram.add_(state["gram"])
        else:
            self.sum = state["sum"].clone()
            self.gram = state["gram"].clone()
        self.count += state["count"]

    def mean(self):
        return self.sum / self.count if self.count else None

    def p_global(self):
        if not self.count:
            return None
        total = float(self.gram.diagonal(dim1=-2, dim2=-1).sum())
        if not total:
            return None
        return min(total, float(self.mean().square().sum()) * self.count) / total

    def erank_centered(self):
        if self.count < 2:
            return None
        mean = self.sum / self.count
        cov = self.gram / self.count - mean.unsqueeze(-1) * mean.unsqueeze(-2)
        cov = 0.5 * (cov + cov.transpose(-1, -2))
        eigenvalues = torch.linalg.eigvalsh(cov).clamp_min(0)
        scale = (self.gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / self.count).clamp_min(0)
        totals = eigenvalues.sum(dim=-1)
        valid = totals > scale * 1e-12
        if not valid.any():
            return None
        probs = eigenvalues[valid] / totals[valid, None]
        entropy = -torch.special.xlogy(probs, probs).sum(dim=-1)
        return float(entropy.exp().mean())


class GeometryAccumulator:
    """一个条件、一个 cohort 的跨题统计。相位按题累计可见曝光与注意力质量。"""

    def __init__(self, phase_kind, phase_period):
        self.l0_hidden = {}
        self.keys = defaultdict(lambda: {region: _KeyEnergy() for region in SOFT_REGIONS})
        self.phase_kind = phase_kind
        self.phase_period = phase_period
        self.phase = {}

    def state_dict(self):
        return {
            "phase_kind": self.phase_kind, "phase_period": self.phase_period,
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
        return {
            "l0_hidden": {
                name: self.l0_hidden[name].summary(vocab) if name in self.l0_hidden else None
                for name in SOFT_REGIONS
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


class OOSAccumulator:
    """一个 D=all 条件的一折。拟合前已根据会话归属排除跨折重复。"""

    def __init__(self):
        self.sums = {}

    def state_dict(self):
        return {i: (k.cpu(), v.cpu(), count) for i, (k, v, count) in self.sums.items()}

    def merge_state_(self, state):
        for i, (k, v, count) in state.items():
            prev_k, prev_v, prev_count = self.sums.get(i, (0, 0, 0))
            self.sums[i] = (prev_k + k, prev_v + v, prev_count + count)

    def update(self, layer, keys, values):
        k, v, count = self.sums.get(layer, (0, 0, 0))
        self.sums[layer] = (
            k + keys.sum(dim=1, dtype=torch.float64),
            v + values.sum(dim=1, dtype=torch.float64),
            count + keys.size(1),
        )

    def means(self):
        return {i: (k / n, (v / n).cpu()) for i, (k, v, n) in self.sums.items()}


class _OOSCache(NamedTuple):
    v_mean: torch.Tensor
    v_raw_norm: torch.Tensor
    q_last: torch.Tensor | None


def _prefix_chunks(ids, session_spans, excluded_sessions, device, chunk_size):
    """预填和逐层 K/V 统计共用块内坐标。"""
    fit_mask = ids == 2
    for session in excluded_sessions:
        fit_mask[session_spans[session].positions] = False
    chunks = {}
    for start in range(0, len(ids), chunk_size):
        sl = slice(start, min(start + chunk_size, len(ids)))
        positions = {name: torch.where(ids[sl] == i)[0].to(device)
                     for i, name in enumerate(SOFT_REGIONS, 1)}
        fit = (torch.where(fit_mask[sl])[0].to(device) if excluded_sessions
               else positions["distractor_soft"])
        chunks[start] = sl, positions, fit
    return chunks


def _prefill(lm, prefix, chunks, accumulator, chunk_size, di_count):
    """pre-hook 只读当前块的层输入，L0 以外只累计干扰区余弦。"""
    sums = prefix.new_zeros(len(lm.model.layers), dtype=torch.float64)
    ev = di = h0 = None

    def before_chunk(start, end):
        nonlocal ev, di, h0
        _, positions, _ = chunks[start]
        ev, di = positions["evidence_soft"], positions["distractor_soft"]
        h0 = prefix[start:end].float().index_select(0, di)

    def capture(index):
        def accumulate(_module, args, kwargs):
            hidden = (args[0] if args else kwargs["hidden_states"])[0]
            if index == 0 and accumulator is not None and len(ev):
                accumulator.update_hidden("evidence_soft", hidden.index_select(0, ev))
            if len(di):
                x = hidden.index_select(0, di).float()
                if index == 0 and accumulator is not None:
                    accumulator.update_hidden("distractor_soft", x)
                cos = F.cosine_similarity(x, h0, dim=-1)
                sums[index].add_(cos.sum(dtype=torch.float64))
        return accumulate

    handles = []
    try:
        for index, layer in enumerate(lm.model.layers):
            handles.append(layer.register_forward_pre_hook(capture(index), with_kwargs=True))
        cache = prefill(lm, prefix, chunk_size, before_chunk)
    finally:
        for handle in handles:
            handle.remove()
    return cache, (sums / max(1, di_count)).tolist()


def _accumulate_kv(index, keys, values, rotary, chunks, accumulator, oos):
    """按块还原旋转前 K。跨折排除只作用于拟合，不改变物理区域统计。"""
    for sl, positions, fit in chunks.values():
        angles = tuple(x[:, sl] for x in rotary)
        k_pre = inverse_prefix_rope(keys[:, :, sl], angles)[0]
        if accumulator is not None:
            for name, pos in positions.items():
                if len(pos):
                    accumulator.keys[index][name].update(k_pre.index_select(1, pos))
        if oos is not None and len(fit):
            oos.update(index, k_pre.index_select(1, fit), values[0, :, sl].index_select(1, fit))


def _q_metrics(hidden, baseline):
    h = hidden.float()
    norm = float(h.norm(dim=-1).mean())
    drift, ratio = None, None
    if baseline is not None:
        ref = baseline.to(h.device)
        drift = float(F.cosine_similarity(h, ref, dim=-1).clamp(-1, 1).mean())
        ref_norm = float(ref.norm(dim=-1).mean())
        ratio = norm / ref_norm if ref_norm else None
    return {"q_norm": norm, "q_cosine_vs_d0": drift, "q_norm_ratio_vs_d0": ratio}


def _post_o_norm(projection, pre_di):
    """在原模块当前 adapter 状态下投影单个合并向量，线性层偏置置零。"""
    params = {
        name: torch.zeros_like(p, dtype=torch.float32) if name.endswith("bias") else p.float()
        for name, p in projection.named_parameters()
    }
    post = functional_call(projection, params, (pre_di.reshape(1, -1),))
    return float(post.norm())


def _score_regions(index, attn, q_last, keys, values, indices, left, cosine, accumulator,
                   phase_by_pos, cache_oos):
    """只为末位 T 计算 FP32 分数。T 之前的滑窗左界为 left，右界即序列末尾。"""
    heads, dim = q_last.shape
    kv_heads, end, _ = keys.shape
    query = q_last.float().reshape(kv_heads, -1, dim)
    scores = torch.bmm(query, keys.float().transpose(1, 2)).view(heads, end)
    scores.mul_(attn.scaling)
    scores[:, :left] = -math.inf
    lse_all = scores.logsumexp(-1)
    regions = dict.fromkeys(REGIONS)
    cache = None
    for name, pos in indices.items():
        if not len(pos):
            continue
        visible = pos[pos >= left] if left else pos
        region = regions[name] = {
            "tokens": len(pos), "eligible_tokens": len(visible), "head_lse": None,
        }
        if len(visible):
            logits = scores.index_select(1, visible)
            lse = logits.logsumexp(-1)
            region["head_lse"] = lse.tolist()
        if name != "distractor_soft":
            continue

        # V 的原始偏置覆盖全部干扰位置，注意力分布只覆盖可见位置。
        raw = values.index_select(1, pos).float()
        v_mean = raw.mean(dim=1)
        v_raw_norm = raw.norm(dim=-1).mean(dim=1)
        ratio = v_mean.norm(dim=-1) / v_raw_norm.clamp_min(torch.finfo(raw.dtype).tiny)
        region.update(
            v_r_bias_raw=float(ratio.mean()), cos_to_l0=cosine, post_o_norm=0.0,
            head_mean_logit=None, top10_position=None, top10_logit=None, head_c10=None,
            head_r_eff=None, v_r_bias_debias_mean=None, head_lse_bias_only=None,
            head_mean_logit_bias_only=None, top10_bias_logit=None,
        )
        if cache_oos:
            cache = _OOSCache(v_mean.cpu(), v_raw_norm.cpu(),
                              q_last.to("cpu", torch.bfloat16, copy=True) if len(visible) else None)
        if not len(visible):
            continue

        # visible 是按位置升序排列的 pos 的后缀。投影使用全序列归一化权重。
        weights = (logits - lse_all[:, None]).exp().view(kv_heads, -1, len(visible))
        pre_di = torch.bmm(weights, raw[:, -len(visible):]).view(heads, dim)
        probs = logits.softmax(dim=-1, dtype=torch.float64)
        entropy = -torch.special.xlogy(probs, probs).sum(dim=-1)
        top, ranks = logits.topk(min(10, len(visible)), sorted=True)
        c10 = probs.gather(1, ranks).sum(dim=-1).clamp_max(1)
        if len(visible) <= 10:
            c10.fill_(1)
        region.update(
            post_o_norm=_post_o_norm(attn.o_proj, pre_di),
            head_mean_logit=logits.mean(dim=-1).tolist(),
            top10_position=visible[ranks].tolist(), top10_logit=top.tolist(),
            head_c10=c10.tolist(),
            head_r_eff=(entropy.exp() / len(visible)).clamp(0, 1).tolist(),
        )
        if accumulator is not None and phase_by_pos is not None:
            accumulator.update_phase(index, phase_by_pos[visible], probs, (lse - lse_all).exp())
    return regions, cache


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
    hidden = hidden + attn.o_proj(out.reshape(len(hidden), -1))
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


@torch.inference_mode()
def analyze_single_step(decoder, prefix, suffix, regions, session_spans, baseline_q_hidden=None,
                        accumulator=None, oos_accumulator=None, excluded_sessions=(),
                        chunk_size=8192, phase_by_pos=None):
    """前缀只预填一次，逐层拼接该层后缀 KV。未给基准时返回问题隐态供同题复用。"""
    lm = _lm(decoder)
    if lm.config.model_type not in {"mistral", "qwen3"} or lm.training:
        raise ValueError("probe requires a Mistral or Qwen3 decoder in evaluation mode")
    if not len(prefix) or not len(suffix) or chunk_size < 1:
        raise ValueError("prefix, suffix and chunk size must be nonempty")
    layers = lm.model.layers
    if baseline_q_hidden is not None and baseline_q_hidden.shape != (len(layers), *suffix.shape):
        raise ValueError("D=0 baseline must match the layer and question suffix dimensions")
    offset, device = len(prefix), prefix.device
    ids = _region_map(regions, offset, len(suffix))
    indices = {name: torch.where(ids == i)[0].to(device) for i, name in enumerate(REGIONS)}
    if phase_by_pos is not None:
        phase_by_pos = phase_by_pos.to(device)
    chunks = _prefix_chunks(ids[:offset], session_spans, excluded_sessions, device, chunk_size)
    cache, cosines = _prefill(lm, prefix, chunks, accumulator, chunk_size,
                              len(indices["distractor_soft"]))
    positions = torch.arange(len(ids), device=device)
    rotary_query = lm.model.rotary_emb(suffix, positions[None, offset:])
    rotary_prefix = (lm.model.rotary_emb(prefix, positions[None, :offset])
                     if accumulator is not None or oos_accumulator is not None else None)

    hidden = suffix
    rows, states, oos_cache = [], [], []
    for index, (layer, (prefix_keys, prefix_values)) in enumerate(zip(layers, cache, strict=True)):
        if rotary_prefix is not None:
            _accumulate_kv(index, prefix_keys, prefix_values, rotary_prefix, chunks,
                           accumulator, oos_accumulator)
        baseline = baseline_q_hidden[index] if baseline_q_hidden is not None else None
        if baseline is None:
            states.append(hidden.to("cpu", torch.float32))
        row = _q_metrics(hidden, baseline)
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        shape = (len(x), -1, attn.head_dim)
        q, k = attn.q_proj(x).view(shape), attn.k_proj(x).view(shape)
        if lm.config.model_type == "qwen3":
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = apply_rotary_pos_emb(q[None], k[None], *rotary_query, unsqueeze_dim=2)
        keys = torch.cat((prefix_keys[0], k[0].transpose(0, 1)), dim=1)
        values = torch.cat((prefix_values[0], attn.v_proj(x).view(shape).transpose(0, 1)), dim=1)
        window = getattr(attn, "sliding_window", lm.config.sliding_window)
        left = max(0, len(ids) - window) if window is not None else 0
        regions_row, saved = _score_regions(
            index, attn, q[0, -1], keys, values, indices, left, cosines[index],
            accumulator, phase_by_pos, oos_accumulator is not None,
        )
        rows.append({"layer": index, **row, "regions": regions_row})
        if saved is not None:
            oos_cache.append(saved)
        if index + 1 < len(layers):
            hidden = _advance(layer, hidden, q[0].transpose(0, 1), keys, values, positions, window)
        del keys, values
    return {"layers": rows, "q_hidden_states": torch.stack(states) if states else None,
            "oos_cache": oos_cache}


def _bias_scores(rotary, mu_k, q_last, scaling, positions, top_positions, chunk_size):
    """同一块分数同时参与 LSE、均值和原始 Top-10 位置的偏置读出。"""
    mu = mu_k.float()
    heads, dim = q_last.shape
    query = (q_last.to(mu) * scaling).view(len(mu), -1, dim)
    ranks = torch.searchsorted(positions, torch.tensor(top_positions)).to(mu.device)
    top = mu.new_zeros(ranks.shape)
    lse = mu.new_full((heads,), -math.inf, dtype=torch.float64)
    total = torch.zeros_like(lse)
    rotated_half = rotate_half(mu)
    for start in range(0, len(positions), chunk_size):
        block = positions[start:start + chunk_size].to(mu.device)
        cos, sin = rotary(mu, block[None])
        keys = mu[:, None, :] * cos + rotated_half[:, None, :] * sin
        scores = torch.bmm(query, keys.transpose(1, 2)).view(heads, -1)
        lse = torch.logaddexp(lse, scores.double().logsumexp(-1))
        total.add_(scores.sum(-1, dtype=torch.float64))
        local = ranks - start
        selected = scores.gather(1, local.clamp(0, len(block) - 1))
        top = torch.where((local >= 0) & (local < len(block)), selected, top)
    return {
        "head_lse_bias_only": lse.tolist(),
        "head_mean_logit_bias_only": (total / len(positions)).tolist(),
        "top10_bias_logit": top.tolist(),
    }


@torch.inference_mode()
def backfill_oos(decoder, record, oos_cache, means, chunk_size=8192):
    """仅使用对侧折均值、末位旋转查询和区域均值，不重放模型或读取 KV 缓存。"""
    if not means or not oos_cache:
        return
    lm = _lm(decoder)
    regions = record["regions"]
    positions = torch.cat([torch.arange(a, b) for a, b in regions["distractor_soft"]])
    end = regions["question_suffix"][0][1]
    for row, saved in zip(record["layers"], oos_cache, strict=True):
        index = row["layer"]
        di = row["regions"]["distractor_soft"]
        mu_k, mu_v = means[index]
        axis = F.normalize(mu_v, dim=-1, eps=torch.finfo(torch.float64).tiny)
        v = saved.v_mean.double()
        residual = v - (v * axis).sum(-1, keepdim=True) * axis
        scale = saved.v_raw_norm.double().clamp_min(torch.finfo(torch.float64).tiny)
        di["v_r_bias_debias_mean"] = float((residual.norm(dim=-1) / scale).mean())
        if saved.q_last is not None:
            attn = lm.model.layers[index].self_attn
            window = getattr(attn, "sliding_window", lm.config.sliding_window)
            visible = positions if window is None else positions[positions >= end - window]
            di.update(_bias_scores(lm.model.rotary_emb, mu_k.to(lm.device), saved.q_last,
                                   attn.scaling, visible, di["top10_position"], chunk_size))
