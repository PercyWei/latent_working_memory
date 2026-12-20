"""一次分块预填与问题前向，采集入口隐态、全层 K/V 几何和问题区写入。"""

from collections import defaultdict
import math

import torch
import torch.nn.functional as F
from torch.func import functional_call
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, rotate_half

from .. import REGIONS
from ..exp3_soft_token_geometry.probe import mean_cosine
from ..exp7_unified_xray_probe.probe import distractor_phase_indices as distractor_phase_indices
from ..probe import _lm, _region_map, prefill


PREFIX_REGIONS = REGIONS[:-1]
DI = "distractor_soft"


class OOSAccumulator:
    """一折内排除跨折共享会话后的 L0 干扰区 RoPE 前 K。"""

    def __init__(self):
        self.k_sum = None
        self.count = 0

    def update(self, keys):
        if keys.size(1):
            total = keys.sum(dim=1, dtype=torch.float64)
            self.k_sum = self.k_sum + total if self.count else total
            self.count += keys.size(1)

    def state_dict(self):
        return {"k_sum": self.k_sum.cpu() if self.count else None, "count": self.count}

    def merge_state_(self, state):
        if state["count"]:
            if self.count:
                self.k_sum.add_(state["k_sum"].to(self.k_sum))
            else:
                self.k_sum = state["k_sum"].clone()
            self.count += state["count"]

    def mean(self) -> torch.Tensor | None:
        return self.k_sum / self.count if self.count else None


@torch.inference_mode()
def backfill_oos(decoder, record, l0_q_last, mu_k, chunk_size=8192):
    """只用对侧折的 L0 均值 K，在原题可见干扰位置上回填逐头 LSE。"""
    if l0_q_last is None or mu_k is None:
        record["l0_di_head_lse_bias_only"] = None
        return
    lm = _lm(decoder)
    attn = lm.model.layers[0].self_attn
    window = attn.sliding_window if hasattr(attn, "sliding_window") else lm.config.sliding_window
    regions = record["regions"]
    end = regions["question_suffix"][-1][1]
    left = 0 if window is None else end - window
    visible = torch.cat([torch.arange(max(a, left), b, device=lm.device)
                         for a, b in regions[DI] if b > left])

    # 每组查询共用一个 KV 头。先将 μ 和 rotate_half(μ) 乘到查询上，避免按位置展开 K。
    mu = mu_k.to(lm.device, torch.float32)[:, None]
    heads, dim = l0_q_last.shape
    q = l0_q_last.to(lm.device, torch.float32).reshape(len(mu), -1, dim) * attn.scaling
    coeff = torch.cat((q * mu, q * rotate_half(mu)), dim=-1).view(heads, 2 * dim)
    lse = coeff.new_full((heads,), -math.inf, dtype=torch.float64)
    for block in visible.split(chunk_size):
        cos, sin = lm.model.rotary_emb(mu, block[None])
        scores = coeff @ torch.cat((cos[0], sin[0]), dim=-1).T
        lse = torch.logaddexp(lse, scores.double().logsumexp(-1))
    record["l0_di_head_lse_bias_only"] = lse.cpu().tolist()


def _valid_mean(values):
    valid = [v for v in values if v is not None]
    return sum(valid) / len(valid) if valid else None


def _cos(a, b):
    a, b = a.flatten(), b.to(a).flatten()
    denom = a.norm() * b.norm()
    return float((a.dot(b) / denom).clamp(-1, 1)) if denom else None


def _r_perp(cos, mean_energy, centered, total):
    if cos is None or centered <= total * 1e-12:
        return None
    return math.sqrt(mean_energy * (1 - cos * cos) / centered)


def _mean(acc):
    return acc.sum / acc.count if acc is not None and acc.count else None


def _erank(eigenvalues, scale):
    """按未中心化能量剔除退化谱，对有效头取平均。隐态视为单头。"""
    eig = eigenvalues.clamp_min(0).reshape(-1, eigenvalues.size(-1))
    totals = eig.sum(-1)
    valid = totals > scale.to(eig).reshape(-1) * 1e-12
    if not valid.any():
        return None
    probs = eig[valid] / totals[valid, None]
    return float((-torch.special.xlogy(probs, probs).sum(-1)).exp().mean())


def _cov_erank(cov, scale, device):
    cov = 0.5 * (cov + cov.mT)
    return _erank(torch.linalg.eigvalsh(cov.to(device)), scale)


def _empty_hidden(vocab):
    row = dict.fromkeys((
        "mean_norm", "total_energy", "mean_energy", "centered_energy", "p_global",
        "erank_centered", "mean_cos_vs_text", "r_perp",
    ))
    row["tokens"] = 0
    if vocab is not None:
        row.update(norm_ratio_vs_vocab=None, subspace_cos_vs_vocab=None)
    return row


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

    def _covariance(self, mean, device):
        cov = (self.gram / self.count).addr(mean, mean, alpha=-1)
        return (0.5 * (cov + cov.mT)).to(device)

    def centered_basis(self, device=None):
        mean = self.sum / max(1, self.count)
        if self.count < 2:
            return mean, None
        cov = self._covariance(mean, device)
        if float(cov.trace()) <= float(self.gram.trace() / self.count) * 1e-12:
            return mean, None
        _, basis = torch.linalg.eigh(cov)
        return mean, basis[:, -min(16, len(mean)):].to(self.gram.device, copy=True)

    def summary(self, ref=None, vocab=None, device=None):
        row = _empty_hidden(vocab)
        if not self.count:
            return row
        mean = self.sum / self.count
        norm = float(self.sum_norm / self.count)
        scale = self.gram.trace() / self.count
        total, energy = float(scale), float(mean.square().sum())
        centered = max(0.0, total - energy)
        row.update(
            tokens=self.count, mean_norm=norm, total_energy=total, mean_energy=energy,
            centered_energy=centered, p_global=min(energy, total) / total if total > 0 else None,
        )
        if ref is not None:
            cos = _cos(mean, ref)
            row.update(mean_cos_vs_text=cos, r_perp=_r_perp(cos, energy, centered, total))
        if vocab is not None:
            _, vocab_basis, vocab_norm = vocab
            row["norm_ratio_vs_vocab"] = norm / vocab_norm if vocab_norm else None
        if self.count >= 2:
            cov = self._covariance(mean, device)
            if vocab is None:
                eig = torch.linalg.eigvalsh(cov)
            else:
                eig, basis = torch.linalg.eigh(cov)
            rank = row["erank_centered"] = _erank(eig, scale)
            if vocab is not None and rank is not None and vocab_basis is not None:
                basis = basis[:, -min(16, len(mean)):]
                singular = torch.linalg.svdvals(basis.T @ vocab_basis.to(basis)).clamp(0, 1)
                row["subspace_cos_vs_vocab"] = float(singular.mean())
        return row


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
        scale = self.gram.diagonal(dim1=-2, dim2=-1).sum(-1) / self.count
        return _cov_erank(cov, scale, device)


def _kv_region_summary(acc, ref, device):
    """能量跨头求和，余弦和正交分量比同时保留逐头平均与跨头拼接结果。"""
    row = dict.fromkeys((
        "total_energy", "mean_energy", "centered_energy", "p_global", "erank_centered",
        "mean_cos_vs_text", "mean_cos_vs_text_concat", "r_perp_head_mean", "r_perp_concat",
    ))
    row["tokens"] = acc.count if acc is not None else 0
    if not row["tokens"]:
        return row
    mu = acc.mean()
    scale = acc.gram.diagonal(dim1=-2, dim2=-1).sum(-1) / acc.count
    total, energy = float(scale.sum()), float(mu.square().sum())
    centered = max(0.0, total - energy)
    row.update(total_energy=total, mean_energy=energy, centered_energy=centered,
               p_global=acc.p_global(), erank_centered=acc.erank_centered(device))
    if ref is not None:
        cos = _cos(mu, ref)
        cosines = [_cos(a, b) for a, b in zip(mu.cpu(), ref.cpu(), strict=True)]
        energies = mu.square().sum(-1).tolist()
        row.update(
            mean_cos_vs_text=mean_cosine(mu, ref), mean_cos_vs_text_concat=cos,
            r_perp_concat=_r_perp(cos, energy, centered, total),
            r_perp_head_mean=_valid_mean(
                _r_perp(c, e, t - e, t)
                for c, e, t in zip(cosines, energies, scale.tolist(), strict=True)
            ),
        )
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
        self.counts.add_(state["counts"].to(self.counts))
        self.sum.add_(state["sum"].to(self.sum))
        self.sum_sq.add_(state["sum_sq"].to(self.sum_sq))

    def summary(self, kind, acc, ref, row, device):
        counts = self.counts.tolist()
        n = row["tokens"]
        exposure = self.counts.double() / max(1, n)
        result = {
            "phase_kind": kind, "phase_period": len(counts), "tokens": n,
            "exposure": exposure.tolist(), "between_share": None,
            "erank_centered": row["erank_centered"], "erank_within_slot": None,
            "per_slot_variance_share": [None] * len(counts),
            "per_slot_shift_energy": [None] * len(counts),
            "per_slot_mean_norm": [None] * len(counts),
            "per_slot_rms_norm": [None] * len(counts),
            "per_slot_cos_vs_mean": [None] * len(counts),
            "per_slot_cos_vs_text_mean": None,
        }
        if not n:
            return result

        def exposed(values):
            return [v if c else None for c, v in zip(counts, values, strict=True)]

        mu = _mean(acc)
        divisor = self.counts.clamp_min(1).double()
        means = self.sum / divisor.view(-1, *([1] * mu.ndim))
        shifts = (means - mu).flatten(1).square().sum(1)
        centered = row["centered_energy"]
        if centered > row["total_energy"] * 1e-12:
            contrib = exposure * shifts
            result["between_share"] = float(contrib.sum()) / centered
            result["per_slot_variance_share"] = exposed((contrib / centered).tolist())
        result["per_slot_shift_energy"] = exposed(shifts.tolist())
        result["per_slot_mean_norm"] = exposed(means.flatten(1).norm(dim=1).tolist())
        result["per_slot_rms_norm"] = exposed((self.sum_sq / divisor).clamp_min(0).sqrt().tolist())

        if n >= 2:
            # 从整个干扰区的 Gram 扣除各槽位均值项，复用逐头协方差的谱秩口径。
            correction = torch.einsum("s...i,s...j->...ij", self.sum, means)
            scale = acc.gram.diagonal(dim1=-2, dim2=-1).sum(-1) / n
            result["erank_within_slot"] = _cov_erank((acc.gram - correction) / n, scale, device)

        means, mu = means.cpu(), mu.cpu()
        cosine = mean_cosine if mu.ndim == 2 else _cos
        result["per_slot_cos_vs_mean"] = exposed([cosine(x, mu) for x in means])
        if ref is not None:
            ref = ref.cpu()
            result["per_slot_cos_vs_text_mean"] = exposed([cosine(x, ref) for x in means])
        return result


class _ChannelMoments:
    """逐通道累计题间一阶矩和平方和，零向量也计入题数。"""

    def __init__(self):
        self.count = self.zero_count = 0
        self.sum = self.sq_sum = None

    def update(self, vec):
        vec = vec.detach().to("cpu", torch.float64)
        if self.sum is None:
            self.sum = torch.zeros_like(vec)
            self.sq_sum = torch.zeros_like(vec)
        if vec.any():
            self.count += 1
            self.sum.add_(vec)
            self.sq_sum.addcmul_(vec, vec)
        else:
            self.zero_count += 1

    def state_dict(self):
        return {
            "count": self.count, "zero_count": self.zero_count,
            "sum": self.sum, "sq_sum": self.sq_sum,
        }

    def merge_state_(self, state):
        if state["sum"] is None:
            return
        if self.sum is None:
            self.sum = state["sum"].clone()
            self.sq_sum = state["sq_sum"].clone()
        else:
            self.sum.add_(state["sum"])
            self.sq_sum.add_(state["sq_sum"])
        self.count += state["count"]
        self.zero_count += state["zero_count"]

    def p_global(self):
        if not self.count:
            return None
        total = self.sq_sum.sum()
        if not total:
            return None
        return float(self.sum.square().sum() / ((self.count + self.zero_count) * total))

    def top10_channel_energy_share(self):
        if not self.count:
            return None
        total = self.sq_sum.sum()
        if not total:
            return None
        return float(self.sq_sum.topk(min(10, len(self.sq_sum))).values.sum() / total)


class _MLP:
    """标量先在题内归约，题间等权。两个比值各自跳过零分母的题。"""

    def __init__(self):
        self.sums = defaultdict(float)
        self.counts = defaultdict(int)
        self.qmean = _ChannelMoments()
        self.last = _ChannelMoments()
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
        m_sq = m.square().sum(-1)
        norms = m_sq.sqrt()
        energy, cross, delta, norm_mean = torch.stack((
            m_sq.mean(), (2 * (x * m).sum(-1)).mean(),
            (y.square().sum(-1) - x.square().sum(-1)).mean(), norms.mean(),
        )).tolist()
        self._add("m_energy", energy)
        self._add("cross_term", cross)
        self._add("delta_energy", delta)
        self.question_energies.append(energy)
        ranked_norms = torch.sort(norms, descending=True).values.tolist()
        self._extend_ranks(len(ranked_norms))
        for rank, norm in enumerate(ranked_norms):
            self.rank_norm_sums[rank] += norm
            self.rank_norm_counts[rank] += 1
        avg, last = torch.stack((m.mean(0), m[-1])).cpu()
        if energy > 0:
            self._add("m_within_q_p_global", float(avg.square().sum()) / energy)
            self._add("m_norm_max_to_mean", ranked_norms[0] / norm_mean)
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
        result = {key: self._avg(key) for key in (
            "m_energy", "cross_term", "delta_energy", "m_within_q_p_global",
            "m_norm_max_to_mean", "m_all_pos_cos_vs_text_mean", "m_last_pos_cos_vs_text_mean",
        )}
        result["m_question_energies_sorted"] = sorted(self.question_energies, reverse=True)
        result["m_within_q_ranked_norm_mean"] = [
            total / count
            for total, count in zip(self.rank_norm_sums, self.rank_norm_counts, strict=True)
        ]
        result["m_within_q_ranked_norm_counts"] = list(self.rank_norm_counts)
        result["m_qmean_p_global"] = self.qmean.p_global()
        result["m_last_p_global"] = self.last.p_global()
        result["m_last_top10_channel_energy_share"] = self.last.top10_channel_energy_share()
        baseline = text._avg("m_energy") if text is not None else None
        result["m_energy_ratio_vs_text"] = (
            result["m_energy"] / baseline if baseline is not None and baseline > 0 else None
        )
        return result


class GeometryAccumulator:
    """单个条件和题群的可归并统计。槽位几何按位置累计，注意力按有效题等权。"""

    def __init__(self, phase_kind=None, phase_period=None):
        self.phase_kind, self.phase_period = phase_kind, phase_period
        self.questions = 0
        self.l0_raw = {}
        self.l0_normed = {}
        self.l0_slots = {}
        self.k = defaultdict(lambda: defaultdict(_KeyEnergy))
        self.v = defaultdict(lambda: defaultdict(_KeyEnergy))
        self.kv_slots = {}
        self.h_norm = defaultdict(dict)
        self.phase = {}
        self.mlp = defaultdict(_MLP)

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

    def update_l0(self, region, raw, normed, phases=None):
        for name, regions, x in (("raw", self.l0_raw, raw), ("normed", self.l0_normed, normed)):
            if region not in regions:
                regions[region] = L0HiddenAccumulator(x.size(-1), x.device)
            x = x.double()
            regions[region].update(x)
            if self.phase_period is not None:
                if name not in self.l0_slots:
                    self.l0_slots[name] = _Slots(self.phase_period, x.shape[1:], x.device)
                if phases is not None:
                    self.l0_slots[name].update(x, phases)

    def update_kv(self, index, region, keys, values, phases=None):
        for name, regions, x in (("k", self.k[index], keys), ("v", self.v[index], values)):
            x = x.double()
            regions[region].update(x)
            if self.phase_period is not None:
                key = index, name
                if key not in self.kv_slots:
                    self.kv_slots[key] = _Slots(self.phase_period, (x.size(0), x.size(2)), x.device)
                if phases is not None:
                    self.kv_slots[key].update(x.transpose(0, 1), phases)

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

    def state_dict(self):
        return {
            "phase_kind": self.phase_kind, "phase_period": self.phase_period,
            "questions": self.questions,
            **{
                name: {key: acc.state_dict() for key, acc in getattr(self, name).items()}
                for name in ("l0_raw", "l0_normed", "l0_slots", "kv_slots", "mlp")
            },
            **{
                name: {
                    i: {r: acc.state_dict() for r, acc in regions.items()}
                    for i, regions in getattr(self, name).items()
                }
                for name in ("k", "v")
            },
            "phase": {i: data.cpu() for i, data in self.phase.items()},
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
        for name in ("l0_raw", "l0_normed"):
            dest = getattr(self, name)
            for region, data in state[name].items():
                if region in dest:
                    dest[region].merge_state_(data)
                else:
                    dest[region] = L0HiddenAccumulator.from_state_dict(data)
        for name in ("k", "v"):
            dest = getattr(self, name)
            for i, regions in state[name].items():
                for region, data in regions.items():
                    dest[i][region].merge_state_(data)
        for name in ("l0_slots", "kv_slots"):
            dest = getattr(self, name)
            for key, data in state[name].items():
                if key not in dest:
                    dest[key] = _Slots(self.phase_period, data["sum"].shape[1:], "cpu")
                dest[key].merge_state_(data)
        for i, data in state["phase"].items():
            if i in self.phase:
                self.phase[i].add_(data.to(self.phase[i]))
            else:
                self.phase[i] = data.clone()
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

    def summary(self, vocab, text_reference=None, device=None):
        def spaces(index):
            result = {}
            if index is None:
                pairs = (("raw", self.l0_raw), ("normed", self.l0_normed))
            else:
                pairs = (("k", self.k[index]), ("v", self.v[index]))
            for name, regions in pairs:
                refs = {}
                if index is None:
                    slots = self.l0_slots.get(name)
                    if text_reference is not None:
                        refs = getattr(text_reference, f"l0_{name}")
                    baseline = vocab if name == "raw" else None
                    rows = {
                        r: (regions[r].summary(_mean(refs.get(r)), baseline, device)
                            if r in regions else _empty_hidden(baseline))
                        for r in REGIONS
                    }
                else:
                    slots = self.kv_slots.get((index, name))
                    if text_reference is not None:
                        refs = getattr(text_reference, name)[index]
                    rows = {
                        r: _kv_region_summary(regions.get(r), _mean(refs.get(r)), device)
                        for r in REGIONS
                    }
                result[name] = rows
                result[f"{name}_slots"] = (
                    slots.summary(self.phase_kind, regions.get(DI), _mean(refs.get(DI)),
                                  rows[DI], device)
                    if slots is not None else None
                )
            return result

        shares = {}
        for i, data in self.phase.items():
            mass, exposure = data.tolist()
            total = sum(mass)
            if total > 0 and any(exposure):
                shares[str(i)] = [m / total if e else None
                                  for m, e in zip(mass, exposure, strict=True)]
        l0 = spaces(None)
        return {
            "questions": self.questions,
            "phase_kind": self.phase_kind, "phase_period": self.phase_period,
            "slot_exposure": l0["raw_slots"]["exposure"] if l0["raw_slots"] else None,
            "l0_hidden": l0, "phase_attn_share": shares,
            "layers": [
                {
                    "layer": i, **spaces(i),
                    "h_norm": {
                        r: float(entry[0] / entry[1]) if (entry := self.h_norm[i].get(r)) else None
                        for r in REGIONS
                    },
                    "ques_mlp": mlp.summary(text_reference.mlp[i] if text_reference else None),
                }
                for i, mlp in sorted(self.mlp.items())
            ],
        }


def _prefix_chunks(ids, session_spans, excluded_sessions, phase_by_pos, period, chunk_size, device):
    """预填和逐层 K/V 共用块内坐标，跨折会话仅从 L0 拟合位置中排除。"""
    if (period is None) != (phase_by_pos is None):
        raise ValueError("phase_period and phase indices must be supplied together")
    if period is not None:
        if len(phase_by_pos) != len(ids) or period < 1:
            raise ValueError("invalid phase_period or prefix length for phase indices")
        phases = phase_by_pos[ids == REGIONS.index(DI)]
        if ((phases < 0) | (phases >= period)).any():
            raise ValueError("distractor phase indices must be in [0, phase_period)")
    if excluded_sessions:
        fit_mask = ids == REGIONS.index(DI)
        for session in excluded_sessions:
            fit_mask[session_spans[session].positions] = False
    chunks = {}
    for start in range(0, len(ids), chunk_size):
        sl = slice(start, start + chunk_size)
        parts = []
        fit = None
        for label, name in enumerate(PREFIX_REGIONS):
            pos = torch.where(ids[sl] == label)[0].to(device)
            if not len(pos):
                continue
            phases = None
            if name == DI:
                fit = torch.where(fit_mask[sl])[0].to(device) if excluded_sessions else pos
                if phase_by_pos is not None:
                    phases = phase_by_pos[sl][pos]
            parts.append((name, pos, phases))
        chunks[start] = sl, parts, fit
    return chunks


def _prefill(lm, prefix, chunks, indices, accumulator, chunk_size):
    """按块累计逐位置余弦，最后按各区域的完整长度求均值。"""
    depth = len(lm.model.layers)
    sums = {name: prefix.new_zeros(depth, dtype=torch.float64) for name in PREFIX_REGIONS}
    parts = h0 = None

    def before_chunk(start, end):
        nonlocal parts, h0
        _, parts, _ = chunks[start]
        h0 = prefix[start:end].float()

    def capture(index):
        def accumulate(module, args, kwargs):
            hidden = (args[0] if args else kwargs["hidden_states"])[0]
            if index == 0:
                normed = module.input_layernorm(hidden)
                for name, pos, phases in parts:
                    accumulator.update_l0(name, hidden.index_select(0, pos),
                                          normed.index_select(0, pos), phases)
            cosine = F.cosine_similarity(hidden.float(), h0, dim=-1)
            norms = hidden.double().norm(dim=-1)
            for name, pos, _ in parts:
                sums[name][index].add_(cosine.index_select(0, pos).sum(dtype=torch.float64))
                accumulator.update_h_norm(index, name, norms.index_select(0, pos))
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


def _accumulate_kv(index, keys, values, rotary, chunks, accumulator, oos_accumulator):
    """逐块逆旋转一次 K，同一份结果用于几何和样本外拟合。"""
    for sl, parts, fit in chunks.values():
        cos, sin = (angle[:, sl] for angle in rotary)
        k = keys[:, :, sl].float()
        pre = k * cos[:, None].float() - rotate_half(k) * sin[:, None].float()
        for name, pos, phases in parts:
            accumulator.update_kv(index, name, pre[0].index_select(1, pos),
                                  values[0, :, sl].index_select(1, pos), phases)
        if index == 0 and oos_accumulator is not None and fit is not None and len(fit):
            oos_accumulator.update(pre[0].index_select(1, fit))
        del k, pre


def _post_o_norm(projection, pre):
    """仅投影干扰区向量，保留当前 adapter，按 FP32 计算并扣除偏置。"""
    params = {
        name: torch.zeros_like(p, dtype=torch.float32) if name.endswith("bias") else p.float()
        for name, p in projection.named_parameters()
    }
    return functional_call(projection, params, (pre.reshape(1, -1),)).norm()


def _score_regions(index, attn, q_last, prefix_k, prefix_v, suffix_k, regions, indices,
                   left, accumulator, phase_by_pos, chunk_size):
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
    l0_tokens = l0_lse = l0_di_c10 = None
    if index == 0:
        l0_tokens = {name: len(pos) for name, pos in indices.items()}
        l0_lse = dict.fromkeys(REGIONS)
        scored = REGIONS
    else:
        scored = (DI,) if phase_by_pos is not None else ()

    # 位置按升序排列。根据区间计算滑窗遮蔽数，避免逐层在 GPU 上做布尔筛选。
    for name in scored:
        masked = sum(max(0, min(b, left) - a) for a, b in regions[name]) if left else 0
        visible = indices[name][masked:]
        if not len(visible):
            continue
        logits = scores.index_select(1, visible)
        lse = logits.logsumexp(-1)
        if index == 0:
            l0_lse[name] = lse
        if name == DI and (index == 0 or phase_by_pos is not None):
            probs = logits.softmax(dim=-1, dtype=torch.float64)
            if index == 0:
                if len(visible) <= 10:
                    l0_di_c10 = probs.new_ones(heads)
                else:
                    _, ranks = logits.topk(10, sorted=False)
                    l0_di_c10 = probs.gather(1, ranks).sum(dim=-1).clamp_max(1)
            if phase_by_pos is not None:
                accumulator.update_phase(index, phase_by_pos[visible], probs, (lse - lse_all).exp())
            del probs
        del logits

    n = len(indices[DI])
    if not n:
        return None, 0.0, l0_tokens, l0_lse, l0_di_c10
    v_sum = scores.new_zeros(kv_heads, dim)
    v_norm_sum = scores.new_zeros(kv_heads)
    pre = None
    for a, b in regions[DI]:
        for s in range(a, b, chunk_size):
            e = min(s + chunk_size, b)
            raw = prefix_v[:, s:e].float()
            v_sum.add_(raw.sum(dim=1))
            v_norm_sum.add_(raw.norm(dim=-1).sum(dim=1))
            if e > left:
                if pre is None:
                    pre = torch.zeros_like(query)
                start = max(s, left)
                weights = (scores[:, start:e] - lse_all[:, None]).exp_()
                pre.baddbmm_(weights.view(kv_heads, -1, e - start), raw[:, start - s:])
    bias = (v_sum / n).norm(dim=-1) / (v_norm_sum / n).clamp_min(torch.finfo(v_sum.dtype).tiny)
    post_o = _post_o_norm(attn.o_proj, pre) if pre is not None else 0.0
    return bias.mean(), post_o, l0_tokens, l0_lse, l0_di_c10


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


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def analyze_single_step(decoder, prefix, suffix, regions, session_spans, baseline_in=None,
                        baseline_mid=None, accumulator=None, oos_accumulator=None,
                        excluded_sessions=(), chunk_size=8192, phase_by_pos=None,
                        capture_mlp_writes=False, paired_full=None):
    """D=0 仅缓存问题区基准。诊断时复用同一次预填和问题前向，按层采集。"""
    lm = _lm(decoder)
    if lm.config.model_type not in {"mistral", "qwen3"} or lm.training:
        raise ValueError("probe requires a Mistral or Qwen3 decoder in evaluation mode")
    if not len(prefix) or not len(suffix) or chunk_size < 1:
        raise ValueError("prefix, suffix and chunk size must be nonempty")
    layers = lm.model.layers
    offset, device = len(prefix), prefix.device
    positions = torch.arange(offset + len(suffix), device=device)
    baseline = baseline_in is None and accumulator is None
    if baseline:
        inputs, mids = [suffix.float()], []
        cache = prefill(lm, prefix, chunk_size)
    else:
        if (accumulator is None or baseline_in is None or baseline_mid is None
                or baseline_in.shape != (len(layers) + 1, *suffix.shape)
                or baseline_mid.shape != (len(layers), *suffix.shape)):
            raise ValueError("diagnostics require an accumulator and matching D=0 baseline shapes")
        ref_attn = baseline_mid - baseline_in[:-1]
        ref_mlp = baseline_in[1:] - baseline_mid
        attn_norms = ref_attn.norm(dim=-1).mean(dim=-1).tolist()
        mlp_norms = ref_mlp.norm(dim=-1).mean(dim=-1).tolist()
        ref_attn, ref_mlp = ref_attn.to(device), ref_mlp.to(device)

        ids = _region_map(regions, offset, len(suffix))
        indices = {name: torch.where(ids == i)[0].to(device) for i, name in enumerate(REGIONS)}
        if phase_by_pos is not None:
            phase_by_pos = phase_by_pos.to(device)
        chunks = _prefix_chunks(ids[:offset], session_spans, excluded_sessions, phase_by_pos,
                                accumulator.phase_period, chunk_size, device)
        cache, cosines = _prefill(lm, prefix, chunks, indices, accumulator, chunk_size)
        rotary_prefix = lm.model.rotary_emb(prefix, positions[None, :offset])
        suffix_h0 = suffix.float()
        rows, mlp_writes = [], []
        l0_q_last = None

    rotary_query = lm.model.rotary_emb(suffix, positions[None, offset:])
    hidden = suffix
    for index, (layer, (prefix_keys, prefix_values)) in enumerate(zip(layers, cache, strict=True)):
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        shape = (len(x), -1, attn.head_dim)
        q, k = attn.q_proj(x).view(shape), attn.k_proj(x).view(shape)
        if lm.config.model_type == "qwen3":
            q, k = attn.q_norm(q), attn.k_norm(k)
        suffix_v = attn.v_proj(x).view(shape).transpose(0, 1)
        if not baseline:
            _accumulate_kv(index, prefix_keys, prefix_values, rotary_prefix, chunks,
                           accumulator, oos_accumulator)
            accumulator.update_h_norm(index, "question_suffix", hidden.double().norm(dim=-1))
            if index == 0:
                accumulator.update_l0("question_suffix", hidden, x)
            accumulator.update_kv(index, "question_suffix", k.transpose(0, 1), suffix_v)
        q, k = apply_rotary_pos_emb(q[None], k[None], *rotary_query, unsqueeze_dim=2)
        prefix_k, prefix_v = prefix_keys[0], prefix_values[0]
        suffix_k = k[0].transpose(0, 1)
        window = (attn.sliding_window if hasattr(attn, "sliding_window")
                  else lm.config.sliding_window)
        if not baseline:
            left = max(0, len(positions) - window) if window is not None else 0
            bias, post_o, tokens, lse, di_c10 = _score_regions(
                index, attn, q[0, -1], prefix_k, prefix_v, suffix_k, regions, indices, left,
                accumulator, phase_by_pos, chunk_size,
            )
            if index == 0:
                l0_tokens, l0_lse, l0_di_c10 = tokens, lse, di_c10
                if oos_accumulator is not None and l0_lse[DI] is not None:
                    l0_q_last = q[0, -1].to("cpu", torch.bfloat16, copy=True)
            h_in = hidden.float()

        h_mid, hidden = _advance(
            layer, hidden, q[0].transpose(0, 1), prefix_k, prefix_v, suffix_k, suffix_v,
            positions, window, chunk_size,
        )
        h_mid_f, h_out_f = h_mid.float(), hidden.float()
        if baseline:
            inputs.append(h_out_f)
            mids.append(h_mid_f)
            continue

        row = {
            "layer": index,
            "sys_h_cos_vs_l0": cosines["sink_or_system"][index],
            "ev_h_cos_vs_l0": cosines["evidence_soft"][index],
            "di_h_cos_vs_l0": cosines[DI][index],
            "ques_h_cos_vs_l0": F.cosine_similarity(h_in, suffix_h0, dim=-1).mean(),
            "di_v_r_bias_raw": bias, "di_post_o_norm": post_o,
        }
        for name, delta, ref, norm in (
            ("attn", h_mid_f - h_in, ref_attn[index], attn_norms[index]),
            ("mlp", h_out_f - h_mid_f, ref_mlp[index], mlp_norms[index]),
        ):
            row[f"ques_h_{name}_delta_cos_vs_d0"] = F.cosine_similarity(
                delta, ref, dim=-1,
            ).clamp(-1, 1).mean()
            row[f"ques_h_{name}_delta_norm_ratio_vs_d0"] = (
                delta.norm(dim=-1).mean() / norm if norm else None
            )
        rows.append(row)
        m = accumulator.mlp[index].update(h_mid_f, h_out_f)
        if paired_full is not None:
            paired_full[0].mlp[index].pair(paired_full[1][index], m)
        if capture_mlp_writes:
            mlp_writes.append(m)

    if baseline:
        return {"baseline_in": torch.stack(inputs).cpu(), "baseline_mid": torch.stack(mids).cpu()}

    accumulator.questions += 1
    # 将整题逐层标量集中传回 CPU，保留缺失区的 None。
    entries = [(row, k) for row in rows for k, v in row.items() if isinstance(v, torch.Tensor)]
    scalars = torch.stack([row[k] for row, k in entries]).tolist()
    for (row, k), value in zip(entries, scalars, strict=True):
        row[k] = value
    return {
        "layers": rows, "l0_region_tokens": l0_tokens,
        "l0_head_lse": {r: v.tolist() if v is not None else None for r, v in l0_lse.items()},
        "l0_di_head_c10": l0_di_c10.tolist() if l0_di_c10 is not None else None,
        "l0_di_head_lse_bias_only": None, "l0_q_last": l0_q_last,
        "mlp_writes": mlp_writes if capture_mlp_writes else None,
    }
