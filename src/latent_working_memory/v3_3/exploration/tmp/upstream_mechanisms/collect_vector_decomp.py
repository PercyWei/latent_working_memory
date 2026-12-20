"""按 exp7p 设置采集 D=all 的 L0 隐态、全层 K/V、周期槽位和问题区 MLP 写入。"""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, rotate_half

from benchmarks.longmemeval.data import format_history, format_question

from ... import REGIONS, diagnostic_variants
from ...backends import load_backend
from ...exp3_soft_token_geometry.probe import (
    assign_disjoint_session_spans,
    prepare_session_aligned_text_control,
)
from ...exp7_unified_xray_probe.run import _session_assembler, _wait_workers
from ...exp7p_unified_xray_probe.probe import (
    L0HiddenAccumulator,
    PREFIX_REGIONS,
    _KeyEnergy,
    _advance,
    distractor_phase_indices,
    mean_cosine,
)
from ...probe import _lm, _region_map, prefill
from ...runtime import backend_info, resolve_devices, save_state, shard_questions
from . import DEFAULT_VECTOR_DECOMP_ROOT
from .collect_l0_hist import _settings


DI = "distractor_soft"


def _valid_mean(values):
    valid = [v for v in values if v is not None]
    return sum(valid) / len(valid) if valid else None


def _eranks(cov, scale, device):
    """最后两维为协方差矩阵，隐态视为单头。阈值相对未中心化的能量。"""
    cov = 0.5 * (cov + cov.mT)
    eig = torch.linalg.eigvalsh(cov.to(device)).clamp_min_(0).reshape(-1, cov.size(-1))
    totals = eig.sum(-1)
    valid = totals > scale.to(device).reshape(-1) * 1e-12
    probs = eig[valid] / totals[valid, None]
    ranks = (-torch.special.xlogy(probs, probs).sum(-1)).exp().tolist()
    it = iter(ranks)
    return [next(it) if ok else None for ok in valid.tolist()]


def _cos(a, b):
    a, b = a.flatten(), b.flatten()
    denom = a.norm() * b.norm()
    return float((a.dot(b) / denom).clamp(-1, 1)) if denom else None


def _r_perp(cos, mean_energy, centered, total):
    if cos is None or centered <= total * 1e-12:
        return None
    return math.sqrt(mean_energy * (1 - cos * cos) / centered)


def _mean(acc):
    return acc.sum / acc.count if acc is not None else None


def _region_summary(acc, ref, heads, detail, device):
    """K/V 的整体能量跨头求和，谱秩和逐头余弦只对有效头取均值。"""
    kv = heads is not None
    row = dict.fromkeys((
        "total_energy", "mean_energy", "p_global", "centered_energy", "erank_centered",
        "mean_cos_vs_text", "mean_shift_energy_vs_text", "total_mse_vs_text_mean",
    ))
    row["tokens"] = acc.count if acc is not None else 0
    if kv:
        row.update(mean_cos_vs_text_concat=None, r_perp_concat=None, r_perp_head_mean=None)
        if detail:
            row.update(per_head_p_global=[None] * heads, per_head_erank_centered=[None] * heads,
                       per_head_mean_cos_vs_text=[None] * heads, per_head_r_perp=[None] * heads)
    else:
        row.update(mean_norm=None, r_perp=None)
    if acc is None:
        return row

    mu = _mean(acc)
    n, gram = acc.count, acc.gram
    scale = gram.diagonal(dim1=-2, dim2=-1).sum(-1) / n
    total, energy = float(scale.sum()), float(mu.square().sum())
    centered = max(0.0, total - energy)
    row.update(total_energy=total, mean_energy=energy, centered_energy=centered)
    if kv:
        row.update(p_global=acc.p_global(), erank_centered=acc.erank_centered(device))
    else:
        row.update(mean_norm=float(acc.sum_norm / n),
                   p_global=min(energy, total) / total if total > 0 else None)
    if n >= 2 and (not kv or detail):
        cov = gram / n - mu.unsqueeze(-1) * mu.unsqueeze(-2)
        ranks = _eranks(cov, scale, device)
        if kv:
            row["per_head_erank_centered"] = ranks
        else:
            row["erank_centered"] = ranks[0]
    if ref is not None:
        shift = float((mu - ref).square().sum())
        cos = _cos(mu, ref)
        perp = _r_perp(cos, energy, centered, total)
        row.update(mean_shift_energy_vs_text=shift, total_mse_vs_text_mean=shift + centered,
                   mean_cos_vs_text=mean_cosine(mu, ref) if kv else cos)
        if kv:
            row.update(mean_cos_vs_text_concat=cos, r_perp_concat=perp)
        else:
            row["r_perp"] = perp
    if kv and (detail or ref is not None):
        totals, energies = scale.tolist(), mu.square().sum(-1).tolist()
        if detail:
            row["per_head_p_global"] = [
                min(t, e) / t if t > 0 else None for t, e in zip(totals, energies, strict=True)
            ]
        if ref is not None:
            cosines = [_cos(a, b) for a, b in zip(mu.cpu(), ref.cpu(), strict=True)]
            perps = [_r_perp(c, e, t - e, t)
                     for c, e, t in zip(cosines, energies, totals, strict=True)]
            row["r_perp_head_mean"] = _valid_mean(perps)
            if detail:
                row.update(per_head_mean_cos_vs_text=cosines, per_head_r_perp=perps)
    return row


class _Slots:
    """只保存分槽的一阶矩与标量二阶矩。槽内谱复用整个干扰区的 Gram。"""

    def __init__(self, period, shape, device):
        self.counts = torch.zeros(period, dtype=torch.long, device=device)
        self.sum = torch.zeros(period, *shape, dtype=torch.float64, device=device)
        self.sum_sq = self.sum.new_zeros(period)

    def update(self, x, phases):
        self.counts.index_add_(0, phases, torch.ones_like(phases))
        self.sum.index_add_(0, phases, x)
        self.sum_sq.index_add_(0, phases, x.flatten(1).square().sum(1))

    def state_dict(self):
        return {"counts": self.counts.cpu(), "sum": self.sum.cpu(), "sum_sq": self.sum_sq.cpu()}

    def merge_state_(self, state):
        self.counts.add_(state["counts"])
        self.sum.add_(state["sum"])
        self.sum_sq.add_(state["sum_sq"])

    def summary(self, kind, acc, ref, row, device):
        counts = self.counts.tolist()
        n = row["tokens"]
        exposure = self.counts.double() / max(1, n)
        result = {
            "phase_kind": kind, "phase_period": len(counts), "tokens": n,
            "counts": counts, "exposure": exposure.tolist(),
            "between_energy": None, "within_energy": None, "between_share": None,
            "mean_shift_energy_vs_text": row["mean_shift_energy_vs_text"],
            "total_mse_vs_text_mean": row["total_mse_vs_text_mean"],
            "erank_centered": row["erank_centered"], "erank_within_slot": None,
            "per_slot_variance_share": [None] * len(counts),
            "per_slot_shift_energy": [None] * len(counts),
            "per_slot_within_energy": [None] * len(counts),
            "per_slot_mean_norm": [None] * len(counts),
            "per_slot_rms_norm": [None] * len(counts),
            "per_slot_cos_vs_mean": [None] * len(counts),
            "per_slot_cos_vs_mean_concat": [None] * len(counts),
            "per_slot_cos_vs_text_mean": None,
        }
        if not n:
            return result

        mu = _mean(acc)
        divisor = self.counts.clamp_min(1).double()
        means = self.sum / divisor.view(-1, *([1] * mu.ndim))
        shifts = (means - mu).flatten(1).square().sum(1)
        within = self.sum_sq / divisor - means.flatten(1).square().sum(1)
        contrib = exposure * shifts
        result.update(between_energy=float(contrib.sum()),
                      within_energy=max(0.0, float(exposure @ within)))

        def exposed(values):
            return [v if c else None for c, v in zip(counts, values, strict=True)]

        centered = row["centered_energy"]
        if centered > row["total_energy"] * 1e-12:
            result["between_share"] = result["between_energy"] / centered
            result["per_slot_variance_share"] = exposed((contrib / centered).tolist())
        result["per_slot_shift_energy"] = exposed(shifts.tolist())
        result["per_slot_within_energy"] = exposed(within.clamp_min(0).tolist())
        result["per_slot_mean_norm"] = exposed(means.flatten(1).norm(dim=1).tolist())
        result["per_slot_rms_norm"] = exposed((self.sum_sq / divisor).clamp_min(0).sqrt().tolist())

        if n >= 2:
            # 先从未归一化的 Gram 扣除 Σ_s (Σ_{i∈s} x_i) μ_sᵀ，再统一除以 N。
            gram = acc.gram
            correction = torch.einsum("s...i,s...j->...ij", self.sum, means)
            scale = gram.diagonal(dim1=-2, dim2=-1).sum(-1) / n
            result["erank_within_slot"] = _valid_mean(_eranks((gram - correction) / n, scale, device))

        means, mu = means.cpu(), mu.cpu()
        cosine = mean_cosine if mu.ndim == 2 else _cos
        result["per_slot_cos_vs_mean"] = exposed([cosine(x, mu) for x in means])
        result["per_slot_cos_vs_mean_concat"] = exposed([_cos(x, mu) for x in means])
        if ref is not None:
            ref = ref.cpu()
            result["per_slot_cos_vs_text_mean"] = exposed([cosine(x, ref) for x in means])
        return result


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


class _MLP:
    """标量先在题内归约，题间等权。两个比值各自跳过零分母的题。"""

    def __init__(self):
        self.sums = defaultdict(float)
        self.counts = defaultdict(int)
        self.qmean = _LastHiddenAccumulator()
        self.last = _LastHiddenAccumulator()
        self.question_energies: list[float] = []
        self.rank_norm_sums: list[float] = []
        self.rank_norm_counts: list[int] = []

    def _add(self, name, value):
        self.sums[name] += value
        self.counts[name] += 1

    def _extend_ranks(self, size):
        extra = size - len(self.rank_norm_sums)
        if extra > 0:
            self.rank_norm_sums.extend([0.0] * extra)
            self.rank_norm_counts.extend([0] * extra)

    def update(self, mid, out):
        x, y = mid.double(), out.double()
        m = y - x
        x_sq, m_sq = x.square().sum(-1), m.square().sum(-1)
        cross = 2 * (x * m).sum(-1)
        delta = y.square().sum(-1) - x_sq
        norms = m_sq.sqrt()
        avg = m.mean(0)
        values = {
            "x_energy": x_sq.mean(), "m_energy": m_sq.mean(),
            "cross_term": cross.mean(), "delta_energy": delta.mean(),
            "m_norm_mean": norms.mean(), "m_norm_max": norms.max(),
            "m_last_energy": m_sq[-1], "m_last_cross_term": cross[-1],
            "m_last_delta_energy": delta[-1],
        }
        scalars = dict(zip(values, torch.stack(list(values.values())).tolist(), strict=True))
        self.question_energies.append(scalars["m_energy"])
        ranked_norms = torch.sort(norms, descending=True).values.tolist()
        self._extend_ranks(len(ranked_norms))
        for rank, norm in enumerate(ranked_norms):
            self.rank_norm_sums[rank] += norm
            self.rank_norm_counts[rank] += 1
        avg, last = torch.stack((avg, m[-1])).cpu()
        if scalars["m_energy"] > 0:
            scalars["m_within_q_p_global"] = float(avg.square().sum()) / scalars["m_energy"]
            scalars["m_norm_max_to_mean"] = scalars["m_norm_max"] / scalars["m_norm_mean"]
        for name, value in scalars.items():
            self._add(name, value)
        self.qmean.update(avg)
        self.last.update(last)
        return m

    def pair(self, full, text):
        cos = F.cosine_similarity(full, text, dim=-1, eps=torch.finfo(full.dtype).tiny).clamp(-1, 1)
        avg, last = torch.stack((cos.mean(), cos[-1])).tolist()
        self._add("m_all_pos_cos_vs_text_mean", avg)
        self._add("m_last_pos_cos_vs_text_mean", last)

    def state_dict(self):
        return {
            "sums": dict(self.sums), "counts": dict(self.counts),
            "qmean": self.qmean.state_dict(), "last": self.last.state_dict(),
            "question_energies": list(self.question_energies),
            "rank_norm_sums": list(self.rank_norm_sums),
            "rank_norm_counts": list(self.rank_norm_counts),
        }

    def merge_state_(self, state):
        for name, value in state["sums"].items():
            self.sums[name] += value
            self.counts[name] += state["counts"][name]
        self.qmean.merge_state_(state["qmean"])
        self.last.merge_state_(state["last"])
        self.question_energies.extend(state["question_energies"])
        self._extend_ranks(len(state["rank_norm_sums"]))
        for rank, (total, count) in enumerate(
            zip(state["rank_norm_sums"], state["rank_norm_counts"], strict=True)
        ):
            self.rank_norm_sums[rank] += total
            self.rank_norm_counts[rank] += count

    def _avg(self, name):
        return self.sums[name] / self.counts[name] if self.counts.get(name) else None

    def summary(self, text):
        result = dict.fromkeys((
            "m_within_q_p_global", "m_norm_max_to_mean", "m_last_top10_channel_energy_share",
            "m_all_pos_cos_vs_text_mean", "m_last_pos_cos_vs_text_mean",
            "m_energy_ratio_vs_text", "delta_energy_diff_vs_text",
        ))
        result.update({name: self._avg(name) for name in self.sums})
        result["m_question_energies_sorted"] = sorted(self.question_energies, reverse=True)
        result["m_within_q_ranked_norm_mean"] = [
            total / count
            for total, count in zip(self.rank_norm_sums, self.rank_norm_counts, strict=True)
        ]
        result["m_within_q_ranked_norm_counts"] = list(self.rank_norm_counts)
        for name in ("qmean", "last"):
            acc = getattr(self, name)
            result[f"m_{name}_pair_cos"] = acc.cosine()
            result[f"m_{name}_erank_centered"] = acc.erank_centered()
            result[f"m_{name}_p_global"] = result[f"m_{name}_cos_vs_text"] = None
            if not acc.count:
                continue
            # _LastHiddenAccumulator 单独计数零向量，跨题能量仍按全部题归一。
            x = torch.stack(acc.vectors)
            channel = x.square().sum(0)
            total = channel.sum()
            summed = x.sum(0)
            result[f"m_{name}_p_global"] = float(
                summed.square().sum() / ((acc.count + acc.zero_count) * total)
            )
            if name == "last":
                top = channel.topk(min(10, len(channel))).values.sum()
                result["m_last_top10_channel_energy_share"] = float(top / total)
            if text is not None and (other := getattr(text, name)).count:
                result[f"m_{name}_cos_vs_text"] = _cos(summed, torch.stack(other.vectors).sum(0))
        if text is not None:
            baseline = text._avg("m_energy")
            if baseline:
                result["m_energy_ratio_vs_text"] = result["m_energy"] / baseline
            result["delta_energy_diff_vs_text"] = result["delta_energy"] - text._avg("delta_energy")
        return result


class VectorAccumulator:
    """单个设置、条件与题群的统计。每个向量空间由层号和名称标识。"""

    def __init__(self, phase_kind=None, phase_period=None):
        self.phase_kind, self.phase_period = phase_kind, phase_period
        self.questions = 0
        self.moments = defaultdict(dict)
        self.slots = {}
        self.mlp = defaultdict(_MLP)
        self.h_norm = defaultdict(dict)

    def check_phase(self, kind, period):
        if (kind, period) != (self.phase_kind, self.phase_period):
            raise ValueError("phase_kind and phase_period must match within each condition")

    def update_h_norm(self, index, region, norms):
        if not len(norms):
            return
        regions = self.h_norm[index]
        total = norms.double().sum()
        if region not in regions:
            regions[region] = [total, len(norms)]
        else:
            regions[region][0].add_(total)
            regions[region][1] += len(norms)

    def update(self, index, name, region, x, phases=None):
        # 输入以 token 为首维，K/V 仅在调用 _KeyEnergy 时转成头优先。
        key = index, name
        regions = self.moments[key]
        if not regions and self.phase_period is not None:
            self.slots[key] = _Slots(self.phase_period, x.shape[1:], x.device)
        if region not in regions:
            regions[region] = (L0HiddenAccumulator(x.size(-1), x.device)
                               if x.ndim == 2 else _KeyEnergy())
        x = x.double()
        regions[region].update(x if x.ndim == 2 else x.transpose(0, 1))
        if region == DI and phases is not None:
            self.slots[key].update(x, phases)

    def state_dict(self):
        return {
            "phase_kind": self.phase_kind, "phase_period": self.phase_period,
            "questions": self.questions,
            "moments": {
                key: {name: acc.state_dict() for name, acc in regions.items()}
                for key, regions in self.moments.items()
            },
            "slots": {key: slot.state_dict() for key, slot in self.slots.items()},
            "mlp": {i: acc.state_dict() for i, acc in self.mlp.items()},
            "h_norm": {
                i: {name: [total.cpu(), count] for name, (total, count) in regions.items()}
                for i, regions in self.h_norm.items()
            },
        }

    def merge_state_(self, state):
        if not self.questions and self.phase_period is None:
            self.phase_kind, self.phase_period = state["phase_kind"], state["phase_period"]
        self.check_phase(state["phase_kind"], state["phase_period"])
        self.questions += state["questions"]
        for key, regions in state["moments"].items():
            dest = self.moments[key]
            for name, data in regions.items():
                if name not in dest:
                    dest[name] = (L0HiddenAccumulator(len(data["sum"]), "cpu")
                                  if key[1] in ("raw", "normed") else _KeyEnergy())
                dest[name].merge_state_(data)
        for key, data in state["slots"].items():
            if key not in self.slots:
                self.slots[key] = _Slots(self.phase_period, data["sum"].shape[1:], "cpu")
            self.slots[key].merge_state_(data)
        for i, data in state["mlp"].items():
            self.mlp[i].merge_state_(data)
        for i, regions in state["h_norm"].items():
            dest = self.h_norm[i]
            for name, (total, count) in regions.items():
                if name not in dest:
                    dest[name] = [total.double().clone(), count]
                else:
                    dest[name][0].add_(total.to(dest[name][0]))
                    dest[name][1] += count

    def summary(self, text_reference=None, device=None):
        def spaces(index, names):
            result = {}
            for name in names:
                key = index, name
                regions = self.moments[key]
                refs = text_reference.moments[key] if text_reference is not None else {}
                heads = len(next(iter(regions.values())).sum) if name in ("k", "v") else None
                result[name] = {
                    region: _region_summary(regions.get(region), _mean(refs.get(region)),
                                            heads, region == DI, device)
                    for region in REGIONS
                }
                result[f"{name}_slots"] = (
                    self.slots[key].summary(self.phase_kind, regions.get(DI), _mean(refs.get(DI)),
                                            result[name][DI], device)
                    if key in self.slots else None
                )
            return result

        return {
            "questions": self.questions,
            "l0_hidden": spaces(0, ("raw", "normed")),
            "layers": [
                {
                    "layer": i, **spaces(i, ("k", "v")),
                    "h_norm": {
                        region: (
                            float(entry[0] / entry[1])
                            if (entry := self.h_norm[i].get(region)) is not None and entry[1] > 0
                            else None
                        )
                        for region in REGIONS
                    },
                    "ques_mlp": mlp.summary(text_reference.mlp[i] if text_reference else None),
                }
                for i, mlp in sorted(self.mlp.items())
            ],
        }


def _prefix_chunks(ids, phase_by_pos, period, chunk_size, device):
    if (period is None) != (phase_by_pos is None):
        raise ValueError("phase_period and phase indices must be supplied together")
    if period is not None:
        if len(phase_by_pos) != len(ids) or period < 1:
            raise ValueError("invalid phase_period or prefix length for phase indices")
        phases = phase_by_pos[ids == REGIONS.index(DI)]
        if ((phases < 0) | (phases >= period)).any():
            raise ValueError("distractor phase indices must be in [0, phase_period)")
    chunks = {}
    for start in range(0, len(ids), chunk_size):
        sl = slice(start, start + chunk_size)
        parts = []
        for label, name in enumerate(PREFIX_REGIONS):
            pos = torch.where(ids[sl] == label)[0]
            if len(pos):
                phases = (phase_by_pos[sl][pos].to(device)
                          if name == DI and period is not None else None)
                parts.append((name, pos.to(device), phases))
        chunks[start] = sl, parts
    return chunks


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def analyze_single_step(decoder, prefix, suffix, regions, accumulator, chunk_size=8192,
                        phase_by_pos=None, paired_full=None):
    """只预填一次。full 的实际写入只保留到同题 text 前向完成。"""
    lm = _lm(decoder)
    if lm.config.model_type not in {"mistral", "qwen3"} or lm.training:
        raise ValueError("expected a Mistral or Qwen3 decoder in evaluation mode")
    if not len(prefix) or not len(suffix) or chunk_size < 1:
        raise ValueError("expected a nonempty prefix and suffix and a positive chunk size")
    layers = lm.model.layers
    offset, device = len(prefix), prefix.device
    ids = _region_map(regions, offset, len(suffix))
    chunks = _prefix_chunks(ids[:offset], phase_by_pos, accumulator.phase_period, chunk_size, device)
    parts = None

    def before_chunk(start, end):
        nonlocal parts
        _, parts = chunks[start]

    def capture(index):
        def accumulate(_module, args, kwargs):
            hidden = (args[0] if args else kwargs["hidden_states"])[0]
            if index == 0:
                normed = layers[0].input_layernorm(hidden)
                for name, pos, phases in parts:
                    accumulator.update(0, "raw", name, hidden.index_select(0, pos), phases)
                    accumulator.update(0, "normed", name, normed.index_select(0, pos), phases)
            norms = hidden.double().norm(dim=-1)
            for name, pos, _ in parts:
                accumulator.update_h_norm(index, name, norms.index_select(0, pos))
        return accumulate

    handles = []
    try:
        for i, layer in enumerate(layers):
            handles.append(layer.register_forward_pre_hook(capture(i), with_kwargs=True))
        cache = prefill(lm, prefix, chunk_size, before_chunk)
    finally:
        for handle in handles:
            handle.remove()

    positions = torch.arange(len(ids), device=device)
    rotary_query = lm.model.rotary_emb(suffix, positions[None, offset:])
    cos, sin = lm.model.rotary_emb(prefix, positions[None, :offset])
    hidden = suffix
    writes = []
    for i, (layer, (keys, values)) in enumerate(zip(layers, cache, strict=True)):
        # 逆旋转与 exp7p 的缓存还原保持同一精度，随后以 FP64 累加。
        for sl, parts in chunks.values():
            k = keys[0, :, sl].float()
            pre = k * cos[:, sl].float() - rotate_half(k) * sin[:, sl].float()
            for name, pos, phases in parts:
                accumulator.update(i, "k", name, pre.index_select(1, pos).transpose(0, 1), phases)
                v = values[0, :, sl].index_select(1, pos)
                accumulator.update(i, "v", name, v.transpose(0, 1), phases)
            del k, pre, v

        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        accumulator.update_h_norm(i, "question_suffix", hidden.double().norm(dim=-1))
        if i == 0:
            accumulator.update(0, "raw", "question_suffix", hidden)
            accumulator.update(0, "normed", "question_suffix", x)
        shape = (len(x), -1, attn.head_dim)
        q, k, v = attn.q_proj(x).view(shape), attn.k_proj(x).view(shape), attn.v_proj(x).view(shape)
        if lm.config.model_type == "qwen3":
            q, k = attn.q_norm(q), attn.k_norm(k)
        accumulator.update(i, "k", "question_suffix", k)
        accumulator.update(i, "v", "question_suffix", v)
        q, k = apply_rotary_pos_emb(q[None], k[None], *rotary_query, unsqueeze_dim=2)
        window = getattr(attn, "sliding_window", lm.config.sliding_window)
        mid, hidden = _advance(
            layer, hidden, q[0].transpose(0, 1), keys[0], values[0], k[0].transpose(0, 1),
            v.transpose(0, 1), positions, window, chunk_size,
        )
        m = accumulator.mlp[i].update(mid, hidden)
        if paired_full is None:
            writes.append(m)
        else:
            full, full_writes = paired_full
            full.mlp[i].pair(full_writes[i], m)
    accumulator.questions += 1
    return writes


def _collect_target(backend, history, prompt, texts, order, core, cohort, groups, job):
    decoder = backend.decoder
    embed = decoder.get_input_embeddings()
    history = replace(history, slots=history.slots.to(embed.weight))
    prefix, suffix, regions = backend.prepare(history, prompt, 0)
    spans = assign_disjoint_session_spans(history, order, core, regions)
    kind, period, phases = distractor_phase_indices(history, spans, regions)
    full = groups["full"].setdefault(cohort, VectorAccumulator(kind, period))
    full.check_phase(kind, period)
    with backend.read_mode():
        writes = analyze_single_step(
            decoder, prefix, suffix, regions, full, job["chunk_size"], phase_by_pos=phases,
        )
    if "text" in groups:
        text = groups["text"].setdefault(cohort, VectorAccumulator())
        control = prepare_session_aligned_text_control(
            history, texts, order, core, backend.tokenizer, backend.special_ids,
            embed, prefix[:regions["sink_or_system"][0][1]], suffix, spans,
            vocab_size=backend.vocab_size if job["method"] == "lclm" else None,
        )
        with backend.read_mode():
            analyze_single_step(
                decoder, *control, text, job["chunk_size"], paired_full=(full, writes),
            )


def _scan_shard(job, question_ids, started):
    questions = {qid: job["questions"][qid] for qid in question_ids}
    assemble = _session_assembler(job["benchmark_data"], questions, job["source"])
    backend = load_backend(
        job["method"], job["model_path"], job["checkpoint_path"], job["lclm_mode"], job["enc_window"],
    )
    targets = job["targets"]
    results = [{variant: {} for variant in job["variants"]} for _ in targets]
    device = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    for n, qid in enumerate(question_ids, 1):
        item, order = assemble(qid, "all")
        texts = {
            idx: format_history(replace(item, sessions=(session,)))
            for idx, session in zip(order, item.sessions, strict=True)
        }
        core = set(questions[qid]["core"])
        active = job["active_by_qid"][qid]
        ratios = [targets[i]["ratio"] for i in active]
        if len(active) > 1:
            histories = backend.encode_ratios(texts, order, core, ratios)
        else:
            histories = [backend.encode(texts, order, core, {}, ratios[0])]
        prompt = format_question(item)
        for i, history in zip(active, histories, strict=True):
            _collect_target(backend, history, prompt, texts, order, core, job["cohorts"][qid],
                            results[i], job)
        del histories, history
        print(f"[GPU {device} | {n}/{len(question_ids)}] {qid} | {len(active)} 个目标 | "
              f"{perf_counter() - started:.1f}s", flush=True)
    return backend_info(backend), results


def _summarize(groups, source, device):
    """先合并原始矩，再按同题群的 text 计算 full 的对照量。"""
    merged = {}
    for variant, cohorts in groups.items():
        total = VectorAccumulator()
        # 各分片最先遇到的题群可能不同，固定跨题向量的拼接次序。
        merged[variant] = {"all": total}
        for cohort in ("answerable", "guard"):
            if cohort in cohorts:
                total.merge_state_(cohorts[cohort].state_dict())
                merged[variant][cohort] = cohorts[cohort]
    return {
        f"{source}_dall_{variant}": {
            cohort: acc.summary(
                merged["text"][cohort] if variant == "full" and "text" in merged else None,
                device=device,
            )
            for cohort, acc in cohorts.items()
        }
        for variant, cohorts in merged.items()
    }


def _prepare_job(args):
    targets, paths = [], []
    cohorts, active_by_qid = {}, {}
    for i, run_dir in enumerate(args.run_dir):
        plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
        if len(args.run_dir) > 1 and plan["method"] != "sdcc":
            raise ValueError(f"{run_dir}: multiple --run-dir targets require method=sdcc")
        settings = _settings(plan, args)
        settings["variants"] = diagnostic_variants(plan, "all")
        if i == 0:
            job = settings
        elif job != settings:
            different = [key for key in settings if settings[key] != job[key]]
            hint = ""
            if "checkpoint" in different:
                hint = "; checkpoint names must match even with a --checkpoint path override"
            elif "model_path" in different or "checkpoint_path" in different:
                hint = "; use --model-path / --checkpoint to override the paths"
            raise ValueError(f"{run_dir}: SDCC targets differ in {', '.join(different)}{hint}")

        ids = plan["question_ids"]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"{run_dir}: expected nonempty, unique question_ids")
        for qid in ids:
            cohort = plan.get("cohorts", {}).get(qid)
            if cohort not in ("answerable", "guard"):
                raise ValueError(f"{run_dir}: missing or invalid cohort for question {qid}")
            if cohorts.setdefault(qid, cohort) != cohort:
                raise ValueError(f"{run_dir}: conflicting cohort for question {qid}")
        selected = ids[:args.max_questions]
        for qid in selected:
            active_by_qid.setdefault(qid, []).append(i)
        targets.append({
            "compression": plan["compression"], "ratio": plan.get("ratio"), "question_ids": selected,
        })
        paths.append(
            args.output_root / plan["benchmark"] / plan["method"] / plan["checkpoint"]
            / f"{plan['compression']}_{plan['source']}" / "vector_decomp.json"
        )

    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("duplicate output path for --run-dir targets")
    if not args.overwrite:
        for path in paths:
            if path.exists():
                raise FileExistsError(f"{path} already exists, use --overwrite to replace it")
    questions = json.loads(Path(job["alignment"]).read_text(encoding="utf-8"))["questions"]
    job.update(
        targets=targets, active_by_qid=active_by_qid,
        questions={qid: questions[qid] for qid in active_by_qid},
        cohorts={qid: cohorts[qid] for qid in active_by_qid},
    )
    return job, paths


def _write_json(path, data):
    payload = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    path.write_text(payload + "\n", encoding="utf-8")


def _run_parallel(directory, job, all_qids, devices):
    with ExitStack() as stack:
        directory.mkdir()
        stack.callback(shutil.rmtree, directory)
        shards = shard_questions(all_qids, len(devices))
        _write_json(directory / "job.json", {**job, "shards": shards})
        workers = []
        try:
            for rank, device in enumerate(devices):
                command = [
                    sys.executable, "-u", "-m", f"{__package__}.collect_vector_decomp",
                    "--worker-dir", str(directory), "--worker-rank", str(rank),
                ]
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": device}
                workers.append(stack.enter_context(subprocess.Popen(command, env=env)))
            _wait_workers(workers)
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()

        # 逐目标归并，避免多组 SDCC 的全量 Gram 同时驻留。
        partials = [
            torch.load(directory / f"partial_{rank}.pt", map_location="cpu",
                       weights_only=True, mmap=True)
            for rank in range(len(shards))
        ]
        for i in range(len(job["targets"])):
            groups = {variant: {} for variant in job["variants"]}
            for partial in partials:
                for variant, cohorts in partial["targets"][i].items():
                    for cohort, state in cohorts.items():
                        groups[variant].setdefault(cohort, VectorAccumulator()).merge_state_(state)
            yield partials[0]["backend"], groups


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def run(args):
    started = perf_counter()
    if args.worker_dir is not None:
        job = json.loads((args.worker_dir / "job.json").read_text(encoding="utf-8"))
        rank = args.worker_rank
        info, results = _scan_shard(job, job["shards"][rank], started)
        path = args.worker_dir / f"partial_{rank}.pt"
        save_state(path, {
            "backend": info,
            "targets": [
                {variant: {cohort: acc.state_dict() for cohort, acc in cohorts.items()}
                 for variant, cohorts in groups.items()}
                for groups in results
            ],
        })
        return path

    job, paths = _prepare_job(args)
    all_qids = list(job["active_by_qid"])
    summary = f"{len(paths)} 个目标 | {len(all_qids)} 题"
    outputs = "\n".join(f"  {path}" for path in paths)
    print(f"向量分解开始 | {summary} | 输出\n{outputs}", flush=True)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    devices = resolve_devices()[:min(2, len(all_qids))]
    if len(devices) > 1:
        results = _run_parallel(paths[0].parent / ".shards", job, all_qids, devices)
    else:
        info, targets = _scan_shard(job, all_qids, started)
        results = ((info, groups) for groups in targets)
    device = "cuda:0" if devices and torch.cuda.is_available() else "cpu"
    for path, target, (info, groups) in zip(paths, job["targets"], results, strict=True):
        _write_json(path, {
            "benchmark": job["benchmark"], "method": job["method"],
            "checkpoint": job["checkpoint"], "source": job["source"], **target,
            "cohorts": {qid: job["cohorts"][qid] for qid in target["question_ids"]},
            "chunk_size": job["chunk_size"], **info, "autocast": False,
            "conditions": _summarize(groups, job["source"], device),
        })
    print(f"完成 | {summary} | {perf_counter() - started:.1f}s | 输出\n{outputs}", flush=True)
    return paths[0] if len(paths) == 1 else paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, action="extend", nargs="+",
                        help="包含 plan.json 的 exp7p 或 exp7 设置目录，多个 SDCC 设置可共用编码")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_VECTOR_DECOMP_ROOT)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--benchmark-data", type=Path)
    parser.add_argument("--alignment", type=Path)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--max-questions", type=int, help="每个设置只采集计划中的前 N 题")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--worker-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (args.worker_dir is None) != (args.worker_rank is None):
        parser.error("--worker-dir and --worker-rank must be provided together")
    if args.worker_dir is None:
        if not args.run_dir:
            parser.error("--run-dir is required")
        if args.max_questions is not None and args.max_questions < 1:
            parser.error("--max-questions must be positive")
        for run_dir in args.run_dir:
            if not (run_dir / "plan.json").is_file():
                parser.error(f"--run-dir must contain plan.json: {run_dir}")
    return run(args)


if __name__ == "__main__":
    main()
