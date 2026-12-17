"""单次预填和问题前向，按四区采集几何统计并进行双折样本外回填。"""

from collections import defaultdict
import math

import torch
import torch.nn.functional as F
from torch.func import functional_call
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, rotate_half

from .. import REGIONS
from ..exp3_soft_token_geometry.probe import mean_cosine
from ..exp7_unified_xray_probe.probe import (
    _OOSCache,
    OOSAccumulator as OOSAccumulator,
    distractor_phase_indices as distractor_phase_indices,
)
from ..probe import _lm, _region_map, prefill


PREFIX_REGIONS = REGIONS[:-1]


@torch.inference_mode()
def backfill_oos(decoder, record, oos_cache, means, chunk_size=8192):
    """在 CPU 上跨层去除 V 偏置，同一滑窗和 Top-K 长度的层共享分块 RoPE。"""
    if not means or not oos_cache:
        return
    lm = _lm(decoder)
    layers = record["layers"]
    tiny = torch.finfo(torch.float64).tiny
    mu_v = torch.stack([means[row["layer"]][1] for row in layers]).to("cpu", torch.float64)
    axis = F.normalize(mu_v, dim=-1, eps=tiny)
    v = torch.stack([saved.v_mean for saved in oos_cache]).double()
    residual = v - (v * axis).sum(-1, keepdim=True) * axis
    scale = torch.stack([saved.v_raw_norm for saved in oos_cache]).double().clamp_min(tiny)
    debiased = (residual.norm(dim=-1) / scale).mean(-1).tolist()

    groups = defaultdict(list)
    for row, saved, bias in zip(layers, oos_cache, debiased, strict=True):
        di = row["regions"]["distractor_soft"]
        di["v_r_bias_debias_mean"] = bias
        if saved.q_last is not None:
            index = row["layer"]
            attn = lm.model.layers[index].self_attn
            window = getattr(attn, "sliding_window", lm.config.sliding_window)
            k = len(di["top10_position"][0])
            groups[window, k].append((di, saved.q_last, means[index][0], attn.scaling))

    regions = record["regions"]
    end = regions["question_suffix"][0][1]
    device = lm.device
    for (window, k), group in groups.items():
        rows, queries, keys, scales = zip(*group, strict=True)
        left = 0 if window is None else end - window
        visible = torch.cat([torch.arange(max(a, left), b, device=device)
                             for a, b in regions["distractor_soft"] if b > left])
        top_positions = torch.tensor([di["top10_position"] for di in rows], device=device)
        ranks = torch.searchsorted(visible, top_positions).view(-1, k)

        # 按 KV 头分组，将 μ 和 rotate_half(μ) 乘到查询上，避免逐位置展开 K。
        mu_k = torch.stack(keys).to(device, torch.float32)
        q = torch.stack(queries).to(device, torch.float32)
        depth, heads, dim = q.shape
        q.mul_(q.new_tensor(scales)[:, None, None])
        q = q.view(depth, mu_k.size(1), -1, dim)
        mu = mu_k[:, :, None]
        coeff = torch.cat((q * mu, q * rotate_half(mu)), dim=-1).view(-1, 2 * dim)
        lse = coeff.new_full((depth * heads,), -math.inf, dtype=torch.float64)
        total = torch.zeros_like(lse)
        top = coeff.new_zeros(ranks.shape)
        for start in range(0, len(visible), chunk_size):
            block = visible[start:start + chunk_size]
            cos, sin = lm.model.rotary_emb(mu_k[0], block[None])
            basis = torch.cat((cos[0], sin[0]), dim=-1)
            scores = coeff @ basis.T
            lse = torch.logaddexp(lse, scores.double().logsumexp(-1))
            total.add_(scores.sum(-1, dtype=torch.float64))
            local = ranks - start
            selected = scores.gather(1, local.clamp(0, len(block) - 1))
            top = torch.where((local >= 0) & (local < len(block)), selected, top)

        packed = torch.cat((lse[:, None], (total / len(visible))[:, None], top), dim=1)
        results = packed.view(depth, heads, k + 2).cpu().tolist()
        for di, values in zip(rows, results, strict=True):
            di.update(
                head_lse_bias_only=[h[0] for h in values],
                head_mean_logit_bias_only=[h[1] for h in values],
                top10_bias_logit=[h[2:] for h in values],
            )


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

    def centered_basis(self, device=None):
        mean = self.sum / max(1, self.count)
        if self.count < 2:
            return mean, None
        cov = (self.gram / self.count).addr_(mean, mean, alpha=-1)
        scale = self.gram.trace() / self.count
        if cov.trace() <= scale * 1e-12:
            return mean, None
        k = min(16, len(mean))
        target = self.gram.device if device is None else torch.device(device)
        _, basis = torch.linalg.eigh(cov.to(target))
        return mean, basis[:, -k:].to(self.gram.device, copy=True)

    def summary(self, vocab, device=None):
        _, vocab_basis, vocab_norm = vocab
        _, basis = self.centered_basis(device)
        cos = None
        if basis is not None and vocab_basis is not None:
            singular = torch.linalg.svdvals(basis.T @ vocab_basis.to(basis)).clamp(0, 1)
            cos = float(singular.mean())
        norm = float(self.sum_norm / self.count) if self.count else None
        return {
            "tokens": self.count,
            "mean_norm": norm,
            "norm_ratio_vs_vocab": norm / vocab_norm if norm is not None and vocab_norm else None,
            "subspace_cos_vs_vocab": cos,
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


class _KeyEnergy:
    """逐 KV 头在输入设备上累计 FP64 一阶矩与 Gram，仅导出分片时转到 CPU。"""

    def __init__(self):
        self.count = 0
        self.sum = None
        self.gram = None

    def update(self, keys):
        if not keys.size(1):
            return
        x = keys.detach().double()
        if self.count:
            if self.sum.device != x.device:
                self.sum = self.sum.to(x.device)
                self.gram = self.gram.to(x.device)
            self.sum.add_(x.sum(dim=1))
            self.gram.baddbmm_(x.transpose(1, 2), x)
        else:
            self.sum = x.sum(dim=1)
            self.gram = torch.bmm(x.transpose(1, 2), x)
        self.count += x.size(1)

    def state_dict(self):
        return {
            "count": self.count,
            "sum": self.sum.cpu() if self.sum is not None else None,
            "gram": self.gram.cpu() if self.gram is not None else None,
        }

    def merge_state_(self, state):
        if not state["count"]:
            return
        if self.count:
            self.sum.add_(state["sum"].to(self.sum))
            self.gram.add_(state["gram"].to(self.gram))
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

    def erank_centered(self, device=None):
        if self.count < 2:
            return None
        mean = self.sum / self.count
        cov = self.gram / self.count - mean.unsqueeze(-1) * mean.unsqueeze(-2)
        cov = 0.5 * (cov + cov.transpose(-1, -2))
        target = self.gram.device if device is None else torch.device(device)
        eigenvalues = torch.linalg.eigvalsh(cov.to(target)).clamp_min(0)
        scale = (self.gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / self.count).clamp_min(0)
        totals = eigenvalues.sum(dim=-1)
        valid = totals > scale.to(target) * 1e-12
        if not valid.any():
            return None
        probs = eigenvalues[valid] / totals[valid, None]
        entropy = -torch.special.xlogy(probs, probs).sum(dim=-1)
        return float(entropy.exp().mean())


class _LastHiddenAccumulator:
    """在 CPU 上以 FP64 保存非零末位隐态，合并后计算异题余弦和中心化有效秩。"""

    def __init__(self):
        self.vectors = []
        self.zero_count = 0

    @property
    def count(self):
        return len(self.vectors)

    def update(self, vector):
        norm = vector.norm()
        if norm:
            self.vectors.append(vector.detach().to("cpu", torch.float64).clone())
        else:
            self.zero_count += 1

    def state_dict(self):
        return {
            "vectors": torch.stack(self.vectors) if self.vectors else None,
            "zero_count": self.zero_count,
        }

    def merge_state_(self, state):
        if state["vectors"] is not None:
            self.vectors.extend(state["vectors"].to("cpu", torch.float64).clone().unbind(0))
        self.zero_count += state["zero_count"]

    def cosine(self):
        n = self.count
        if n < 2:
            return None
        x = torch.stack(self.vectors)
        u = x / x.norm(dim=-1, keepdim=True)
        s = u.sum(dim=0)
        # 单位向量和的平方模扣除自配对，即所有有序异题对的余弦之和。
        return float(((s.square().sum() - n) / (n * (n - 1))).clamp(-1, 1))

    def erank_centered(self):
        n = self.count
        if n < 2:
            return None
        x = torch.stack(self.vectors)
        centered = x - x.mean(dim=0, keepdim=True)
        scale = float(x.square().sum() / n)
        eigenvalues = torch.linalg.svdvals(centered).square() / n
        total = float(eigenvalues.sum())
        if total <= scale * 1e-12:
            return None
        probs = eigenvalues / total
        return float((-torch.special.xlogy(probs, probs).sum()).exp())


class GeometryAccumulator:
    """一个条件、一个 cohort 的跨题统计。相位按题累计可见曝光与注意力质量。"""

    def __init__(self, phase_kind, phase_period):
        self.l0_hidden = {}
        self.keys = defaultdict(lambda: {region: _KeyEnergy() for region in REGIONS})
        self.phase_kind = phase_kind
        self.phase_period = phase_period
        self.phase = {}
        self.ques_h_last_hidden = defaultdict(_LastHiddenAccumulator)
        self.final_hidden = _LastHiddenAccumulator()

    def state_dict(self):
        return {
            "phase_kind": self.phase_kind, "phase_period": self.phase_period,
            "ques_h_last_hidden": {
                i: acc.state_dict() for i, acc in self.ques_h_last_hidden.items()
            },
            "final_hidden": self.final_hidden.state_dict(),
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
        for i, hidden in state["ques_h_last_hidden"].items():
            self.ques_h_last_hidden[i].merge_state_(hidden)
        self.final_hidden.merge_state_(state["final_hidden"])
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

    def update_ques_h_last_hidden(self, hidden):
        for i, vector in enumerate(hidden):
            self.ques_h_last_hidden[i].update(vector)

    def update_final_hidden(self, hidden):
        self.final_hidden.update(hidden.to("cpu", torch.float64))

    def update_hidden(self, region, vectors):
        if region not in self.l0_hidden:
            self.l0_hidden[region] = L0HiddenAccumulator(vectors.size(-1), vectors.device)
        self.l0_hidden[region].update(vectors)

    def update_phase(self, layer, phases, probs, head_mass):
        head_mass = head_mass.double()
        total = head_mass.sum()
        active = (total > 0).to(torch.float64)
        safe_total = total.clamp_min(torch.finfo(torch.float64).tiny)
        if layer not in self.phase:
            self.phase[layer] = torch.zeros(2, self.phase_period, device=probs.device,
                                            dtype=torch.float64)
        mass, exposure = self.phase[layer]
        weights = head_mass / safe_total
        mass.index_add_(0, phases, weights @ probs)
        exposure.index_add_(0, phases, (active / len(phases)).expand_as(phases))

    def summary(self, vocab, text_reference=None, device=None):
        phases = {}
        for layer, data in self.phase.items():
            mass, exposure = data.tolist()
            if not any(exposure):
                continue
            phases[str(layer)] = {
                "phase_mass": mass, "phase_exposure": exposure,
                "phase_lift": [m / n if n else None for m, n in zip(mass, exposure, strict=True)],
            }
        n = self.final_hidden.count
        return {
            "ques_last_ln_h_pair_cos": {
                str(i): acc.cosine() for i, acc in sorted(self.ques_h_last_hidden.items())
            },
            "ques_last_ln_h_erank_centered": {
                str(i): acc.erank_centered() for i, acc in sorted(self.ques_h_last_hidden.items())
            },
            "final_last_ln_h_pair_cos": self.final_hidden.cosine(),
            "final_last_ln_h_erank_centered": self.final_hidden.erank_centered(),
            "final_hidden_pairs": n * (n - 1) // 2,
            "zero_final_hidden_states": self.final_hidden.zero_count,
            "l0_hidden": {
                name: (
                    self.l0_hidden[name].summary(vocab, device) if name in self.l0_hidden else None
                )
                for name in REGIONS
            },
            "k_pre_rope_p_global": {
                str(i): {name: acc.p_global() for name, acc in regions.items()}
                for i, regions in self.keys.items()
            },
            "k_pre_rope_erank_centered": {
                str(i): {name: acc.erank_centered(device) for name, acc in regions.items()}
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
        name: total / len(indices[name]) if len(indices[name]) else [None] * depth
        for name, total in sums.items()
    }


def _accumulate_kv(index, keys, values, rotary, chunks, accumulator, oos):
    """每块只逆旋转一次 K，跨折排除只作用于拟合。"""
    for sl, positions, fit in chunks.values():
        cos, sin = (angle[:, sl] for angle in rotary)
        k = keys[:, :, sl].float()
        k_pre = k * cos[:, None].float() - rotate_half(k) * sin[:, None].float()
        if accumulator is not None:
            for name, pos in positions.items():
                if len(pos):
                    accumulator.keys[index][name].update(k_pre[0].index_select(1, pos))
        if oos is not None and len(fit):
            oos.update(index, k_pre[0].index_select(1, fit), values[0, :, sl].index_select(1, fit))
        del k, k_pre


def _post_o_norms(projection, pre):
    """四区及其向量和共用一次 FP32 投影，保留当前 adapter 并扣除偏置。"""
    params = {
        name: torch.zeros_like(p, dtype=torch.float32) if name.endswith("bias") else p.float()
        for name, p in projection.named_parameters()
    }
    batch = torch.cat((pre, pre.sum(dim=0, keepdim=True)))
    return functional_call(projection, params, (batch,)).norm(dim=-1)


def _score_regions(index, attn, q_last, prefix_k, prefix_v, suffix_k, suffix_v, regions,
                   indices, left, cosines, accumulator, phase_by_pos, cache_oos, chunk_size):
    """末位打分只看滑窗内的位置，V 偏置统计覆盖物理区域的全部位置。"""
    heads, dim = q_last.shape
    kv_heads, offset, _ = prefix_k.shape
    end = offset + suffix_k.size(1)
    query = q_last.float().reshape(kv_heads, -1, dim)
    scores = query.new_empty(kv_heads, query.size(1), end)
    for start in range(0, offset, chunk_size):
        stop = min(start + chunk_size, offset)
        if stop <= left:
            continue
        torch.bmm(query, prefix_k[:, start:stop].float().transpose(1, 2),
                  out=scores[:, :, start:stop])
    torch.bmm(query, suffix_k.float().transpose(1, 2), out=scores[:, :, offset:])
    scores = scores.view(heads, end)
    scores[:, left:].mul_(attn.scaling)
    scores[:, :left] = -math.inf
    lse_all = scores.logsumexp(-1)
    pre = scores.new_zeros(len(REGIONS), heads * dim)
    result = {}
    cache = None
    for i, name in enumerate(REGIONS):
        pos = indices[name]
        # pos 按全局位置升序排列。用区间算出左侧遮蔽数，避免在 GPU 上做布尔筛选。
        masked = sum(max(0, min(b, left) - a) for a, b in regions[name]) if left else 0
        visible = pos[masked:]
        region = result[name] = {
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
        values, base = (suffix_v, offset) if name == "question_suffix" else (prefix_v, 0)
        v_sum = scores.new_zeros(kv_heads, dim)
        v_norm_sum = scores.new_zeros(kv_heads)
        pre_acc = pre[i].view(kv_heads, -1, dim)
        for a, b in regions[name]:
            for s in range(a, b, chunk_size):
                e = min(s + chunk_size, b)
                raw = values[:, s - base:e - base].float()
                v_sum.add_(raw.sum(dim=1))
                v_norm_sum.add_(raw.norm(dim=-1).sum(dim=1))
                if e > left:
                    start = max(s, left)
                    weights = (scores[:, start:e] - lse_all[:, None]).exp_()
                    pre_acc.baddbmm_(weights.view(kv_heads, -1, e - start), raw[:, start - s:])
                del raw
        v_mean = v_sum / len(pos)
        v_raw_norm = v_norm_sum / len(pos)
        ratio = v_mean.norm(dim=-1) / v_raw_norm.clamp_min(torch.finfo(v_mean.dtype).tiny)
        region["v_r_bias_raw"] = ratio.mean()
        if cache_oos and name == "distractor_soft":
            query_last = q_last.to(torch.bfloat16, copy=True) if len(visible) else None
            cache = _OOSCache(v_mean, v_raw_norm, query_last)
        if not len(visible):
            continue

        logits = scores.index_select(1, visible)
        lse = logits.logsumexp(-1)
        region["head_lse"] = lse
        region["head_mean_logit"] = logits.mean(dim=-1)
        if name != "distractor_soft":
            continue

        probs = logits.softmax(dim=-1, dtype=torch.float64)
        entropy = -torch.special.xlogy(probs, probs).sum(dim=-1)
        top, ranks = logits.topk(min(10, len(visible)), sorted=True)
        c10 = probs.gather(1, ranks).sum(dim=-1).clamp_max(1)
        if len(visible) <= 10:
            c10.fill_(1)
        region.update(
            top10_position=visible[ranks], top10_logit=top, head_c10=c10,
            head_r_eff=(entropy.exp() / len(visible)).clamp(0, 1),
        )
        if accumulator is not None and phase_by_pos is not None:
            accumulator.update_phase(index, phase_by_pos[visible], probs, (lse - lse_all).exp())
        del probs

    norms = _post_o_norms(attn.o_proj, pre)
    for name, norm in zip(REGIONS, norms[:-1], strict=True):
        result[name]["post_o_norm"] = norm
    return result, norms[-1], cache


def _advance(layer, hidden, q, prefix_k, prefix_v, suffix_k, suffix_v, positions, window,
             chunk_size):
    """分块在线归一化。前后缀共用每个查询头的最大值、分母和加权和。"""
    attn = layer.self_attn
    heads, q_len, dim = q.shape
    kv_heads, offset, _ = prefix_k.shape
    out = q.new_empty(q_len, heads, dim)
    q_block = 64
    for q_start in range(0, q_len, q_block):
        q_end = min(q_start + q_block, q_len)
        q_pos = positions[offset + q_start:offset + q_end, None]
        query = q[:, q_start:q_end].reshape(kv_heads, -1, dim)
        acc = torch.zeros_like(query, dtype=torch.float32)
        m = acc.new_full((*query.shape[:2], 1), -math.inf)
        denom = torch.zeros_like(m)
        for base, keys, values in ((0, prefix_k, prefix_v), (offset, suffix_k, suffix_v)):
            end = min(base + keys.size(1), offset + q_end)
            for s in range(base, end, chunk_size):
                e = min(s + chunk_size, end)
                if window is not None and e <= offset + q_start - window + 1:
                    continue
                block = slice(s - base, e - base)
                scores = torch.bmm(query, keys[:, block].transpose(1, 2)).float()
                scores.mul_(attn.scaling)
                if base == offset or window is not None:
                    k_pos = positions[s:e]
                    blocked = k_pos > q_pos
                    if window is not None:
                        blocked |= k_pos <= q_pos - window
                    scores.view(heads, q_end - q_start, -1).masked_fill_(blocked, -math.inf)

                # 尚无可见键时保留 m=-inf，只在做减法时用 0 避免 -inf - (-inf)。
                new_m = torch.maximum(m, scores.amax(dim=-1, keepdim=True))
                shift = new_m.masked_fill(new_m.isneginf(), 0)
                scale = (m - shift).exp_()
                weights = scores.sub_(shift).exp_()
                denom.mul_(scale).add_(weights.sum(dim=-1, keepdim=True))
                acc.mul_(scale).add_(torch.bmm(weights.to(q.dtype), values[:, block]))
                del scores, weights
                m = new_m
        result = (acc / denom).view(heads, q_end - q_start, dim)
        out[q_start:q_end] = result.transpose(0, 1).to(q.dtype)
    h_mid = hidden + attn.o_proj(out.reshape(q_len, -1))
    return h_mid, h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))


def _materialize_rows(rows):
    """按原 dtype 各传输一次，保留标量、逐头列表和 Top-10 整数位置的类型。"""
    groups = defaultdict(list)
    for row in rows:
        for fields in (row, *row["regions"].values()):
            for name, value in fields.items():
                if isinstance(value, torch.Tensor):
                    groups[value.dtype].append((fields, name, value))
    for entries in groups.values():
        packed = torch.cat([value.reshape(-1) for _, _, value in entries]).cpu()
        start = 0
        for fields, name, value in entries:
            end = start + value.numel()
            data = packed[start:end].view(value.shape)
            fields[name] = data.item() if data.ndim == 0 else data.tolist()
            start = end


def _oos_cache_to_cpu(cache):
    """按层批量传输 V 统计和可见干扰区的末位查询。"""
    means = torch.stack([item.v_mean for item in cache])
    norms = torch.stack([item.v_raw_norm for item in cache])
    values = torch.cat((means, norms[..., None]), dim=-1).cpu()
    queries = [item.q_last for item in cache if item.q_last is not None]
    visible = iter(torch.stack(queries).cpu()) if queries else iter(())
    return [
        _OOSCache(v[:, :-1], v[:, -1], next(visible) if item.q_last is not None else None)
        for v, item in zip(values, cache, strict=True)
    ]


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
    offset, device = len(prefix), prefix.device
    if baseline_in is not None or baseline_mid is not None:
        if (baseline_in is None or baseline_mid is None
                or baseline_in.shape != (len(layers) + 1, *suffix.shape)
                or baseline_mid.shape != (len(layers), *suffix.shape)):
            raise ValueError("D=0 baseline must match the layer and question suffix dimensions")
        baseline_in, baseline_mid = baseline_in.cpu(), baseline_mid.cpu()
        ref_in = baseline_in[:-1].norm(dim=-1).mean(dim=-1).tolist()
        ref_attn_delta_norm = (baseline_mid - baseline_in[:-1]).norm(dim=-1).mean(dim=-1).tolist()
        ref_mlp_delta_norm = (baseline_in[1:] - baseline_mid).norm(dim=-1).mean(dim=-1).tolist()
        baseline_in_dev = baseline_in.to(device)
        baseline_mid_dev = baseline_mid.to(device)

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

    hidden = suffix
    h = suffix_h0 = suffix.float()
    inputs, mids, ques_h_last_hidden = [], [], []
    rows, oos_cache = [], []
    for index, (layer, (prefix_keys, prefix_values)) in enumerate(zip(layers, cache, strict=True)):
        if rotary_prefix is not None:
            _accumulate_kv(index, prefix_keys, prefix_values, rotary_prefix, chunks,
                           accumulator, oos_accumulator)
        cosines = {name: values[index] for name, values in prefix_cosines.items()}
        cosines["question_suffix"] = F.cosine_similarity(h, suffix_h0, dim=-1).mean()
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        shape = (len(x), -1, attn.head_dim)
        q, k = attn.q_proj(x).view(shape), attn.k_proj(x).view(shape)
        if lm.config.model_type == "qwen3":
            q, k = attn.q_norm(q), attn.k_norm(k)
        if accumulator is not None:
            ques_h_last_hidden.append(x[-1].clone())
            accumulator.keys[index]["question_suffix"].update(k.transpose(0, 1))
        q, k = apply_rotary_pos_emb(q[None], k[None], *rotary_query, unsqueeze_dim=2)
        prefix_k, prefix_v = prefix_keys[0], prefix_values[0]
        suffix_k = k[0].transpose(0, 1)
        suffix_v = attn.v_proj(x).view(shape).transpose(0, 1)
        window = getattr(attn, "sliding_window", lm.config.sliding_window)
        left = max(0, len(ids) - window) if window is not None else 0
        regions_row, post_all, saved = _score_regions(
            index, attn, q[0, -1], prefix_k, prefix_v, suffix_k, suffix_v, regions,
            indices, left, cosines, accumulator, phase_by_pos, oos_accumulator is not None,
            chunk_size,
        )
        if saved is not None:
            oos_cache.append(saved)
        h_mid, hidden = _advance(
            layer, hidden, q[0].transpose(0, 1), prefix_k, prefix_v, suffix_k, suffix_v,
            positions, window, chunk_size,
        )

        h_mid_f, h_out_f = h_mid.float(), hidden.float()
        row = {
            "layer": index, "regions": regions_row, "post_o_norm_all": post_all,
            "ques_h_norm": h.norm(dim=-1).mean(),
            "ques_h_cosine_vs_d0": None, "ques_h_norm_ratio_vs_d0": None,
            "ques_h_attn_delta_cos_vs_d0": None, "ques_h_mlp_delta_cos_vs_d0": None,
            "ques_h_attn_delta_norm_ratio_vs_d0": None, "ques_h_mlp_delta_norm_ratio_vs_d0": None,
        }
        if baseline_in is None:
            inputs.append(h)
            mids.append(h_mid_f)
        else:
            delta_attn = h_mid_f - h
            delta_mlp = h_out_f - h_mid_f
            ref_delta_attn = baseline_mid_dev[index] - baseline_in_dev[index]
            ref_delta_mlp = baseline_in_dev[index + 1] - baseline_mid_dev[index]
            row["ques_h_cosine_vs_d0"] = F.cosine_similarity(
                h, baseline_in_dev[index], dim=-1,
            ).clamp(-1, 1).mean()
            row["ques_h_attn_delta_cos_vs_d0"] = F.cosine_similarity(
                delta_attn, ref_delta_attn, dim=-1,
            ).clamp(-1, 1).mean()
            row["ques_h_mlp_delta_cos_vs_d0"] = F.cosine_similarity(
                delta_mlp, ref_delta_mlp, dim=-1,
            ).clamp(-1, 1).mean()
            row["_attn_delta_norm"] = delta_attn.norm(dim=-1).mean()
            row["_mlp_delta_norm"] = delta_mlp.norm(dim=-1).mean()
        rows.append(row)
        h = h_out_f

    if accumulator is not None:
        accumulator.update_ques_h_last_hidden(
            torch.stack(ques_h_last_hidden).to("cpu", torch.float64)
        )
        accumulator.update_final_hidden(lm.model.norm(hidden[-1:])[0])
    _materialize_rows(rows)
    if baseline_in is None:
        inputs.append(h)
    else:
        for i, row in enumerate(rows):
            attn_norm = row.pop("_attn_delta_norm")
            mlp_norm = row.pop("_mlp_delta_norm")
            row["ques_h_norm_ratio_vs_d0"] = row["ques_h_norm"] / ref_in[i] if ref_in[i] else None
            if ref_attn_delta_norm[i]:
                row["ques_h_attn_delta_norm_ratio_vs_d0"] = attn_norm / ref_attn_delta_norm[i]
            if ref_mlp_delta_norm[i]:
                row["ques_h_mlp_delta_norm_ratio_vs_d0"] = mlp_norm / ref_mlp_delta_norm[i]
    return {
        "layers": rows, "oos_cache": _oos_cache_to_cpu(oos_cache) if oos_cache else [],
        "baseline_in": torch.stack(inputs).cpu() if inputs else None,
        "baseline_mid": torch.stack(mids).cpu() if mids else None,
    }
