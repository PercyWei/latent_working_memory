"""软上下文的流式几何统计与读端注意力打分分解。"""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from .. import REGIONS
from ..probe import _lm, _region_map
from ..soft_inputs import assemble_input


SPACES = ("hidden", "normed", "k_pre_rope", "v")
SOFT_REGIONS = ("evidence_soft", "distractor_soft")
LAGS = (1, 4, 16)
DEBIAS = ("debias_mean", "debias_top4")
SCORE_VARIANTS = ("raw", "bias_only", *DEBIAS)


def choose_gram_device(device, gram_device, needed_bytes):
    device = torch.device(device)
    if gram_device == "cuda":
        if device.type != "cuda":
            raise ValueError("--gram-device cuda requires a CUDA decoder")
        return device
    if device.type == "cuda" and gram_device == "auto":
        free, _ = torch.cuda.mem_get_info(device)
        if free > needed_bytes + 12 * (1 << 30):
            return device
    return torch.device("cpu")


def mean_cosine(a, b):
    if a is None or b is None:
        return None
    b = b.to(a)
    valid = (a.norm(dim=-1) > 0) & (b.norm(dim=-1) > 0)
    if not valid.any():
        return None
    similarity = (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(dim=-1)
    return float(similarity[valid].mean().clamp(-1, 1))


def _ratio(a, b):
    return a / b if b > 0 else None


def _spectrum(eigenvalues, top, suffix):
    positive = eigenvalues.clamp_min(0)
    total = positive.sum(dim=-1, keepdim=True)
    valid = (total > 0).squeeze(-1)
    if not valid.any():
        return {f"{metric}_{suffix}": None for metric in
                ("effective_rank", *(f"top{k}_var" for k in top))}
    probabilities = positive[valid] / total[valid]
    entropy = -torch.special.xlogy(probabilities, probabilities).sum(dim=-1)
    return {
        f"effective_rank_{suffix}": float(entropy.exp().mean()),
        **{f"top{k}_var_{suffix}": float(probabilities[..., -k:].sum(dim=-1).mean())
           for k in top},
    }


def _compare_basis(mean, basis, reference, label):
    metrics = ("mean_cosine", "mean_norm_ratio", "subspace_cos_mean", "subspace_cos_top1",
               "subspace_angle_mean")
    result = dict.fromkeys(f"{metric}_vs_{label}" for metric in metrics)
    if reference is None:
        return result
    other_mean, other_basis = reference
    result[f"mean_cosine_vs_{label}"] = mean_cosine(mean, other_mean)
    result[f"mean_norm_ratio_vs_{label}"] = _ratio(float(mean.norm(dim=-1).mean()),
                                                 float(other_mean.norm(dim=-1).mean()))
    if basis.shape[-1] and other_basis.shape[-1]:
        singular = torch.linalg.svdvals(basis.mT @ other_basis.to(basis)).clamp(0, 1)
        result.update({
            f"subspace_cos_mean_vs_{label}": float(singular.mean()),
            f"subspace_cos_top1_vs_{label}": float(singular[..., 0].mean()),
            f"subspace_angle_mean_vs_{label}": float(singular.acos().mean() * (180 / math.pi)),
        })
    return result


class SpaceAccumulator:
    """单个区域和空间的逐层 FP64 累计量。每层可跨多个 chunk 接收同一会话。"""

    def __init__(self, layers, shape, device="cpu", positions=False, gram=True, gram_device=None):
        self.device = torch.device(device)
        self.gram_device = self.device if gram_device is None else torch.device(gram_device)
        self.shape = tuple(shape)
        self.positions = positions

        def zeros(*dims, target=self.device):
            return torch.zeros(dims, device=target, dtype=torch.float64)

        self.gram = zeros(layers, *shape, shape[-1], target=self.gram_device) if gram else None
        self.sum = zeros(layers, *shape)
        self.sum_sq = zeros(layers, *shape[:-1])
        self.sum_norm = zeros(layers, *shape[:-1])
        self.residual_sums = zeros(layers, 3)
        self.count = [0] * layers
        self.session_count = [0] * layers
        self.session_within = zeros(layers, *shape[:-1])
        self.session_directions = zeros(layers, *shape)
        self.session_direction_sq = zeros(layers, *shape[:-1])
        self.smooth_sum = zeros(layers, len(LAGS) + 1)
        self.smooth_count = zeros(layers, len(LAGS) + 1)
        self.pos_sum = zeros(layers, 128, *shape) if positions else None
        # 消除会话均值后的位置设计矩阵 Gram，兼容每场各位置计数不等的样本。
        self.pos_design = zeros(layers, 128, 128) if positions else None
        self._sessions = {}

    def update(self, layer, x, gram=True):
        """接收 [T, D] 或 [T, H_kv, d_h]。"""
        if not len(x):
            return
        x = x.double()
        self.count[layer] += len(x)
        self.sum[layer].add_(x.sum(dim=0).to(self.device))
        self.sum_sq[layer].add_(x.square().sum(dim=(0, -1)).to(self.device))
        self.sum_norm[layer].add_(x.norm(dim=-1).sum(dim=0).to(self.device))
        if gram and self.gram is not None:
            if x.device != self.gram_device and (x.device.type == "cuda" or len(x) > self.shape[-1]):
                batch = x.transpose(0, 1)
                delta = batch @ x if x.ndim == 2 else batch.mT @ batch
                self.gram[layer].add_(delta.to(self.gram_device))
            else:
                x = x.to(self.gram_device)
                batch = x.transpose(0, 1)
                if x.ndim == 2:
                    self.gram[layer].addmm_(batch, x)
                else:
                    self.gram[layer].baddbmm_(batch.mT, batch)

    def update_session(self, layer, x, pos_idx=None, finish=True):
        """累计一个完整会话，或在最后一个 chunk 用 finish=True 关闭它。"""
        if not len(x):
            return
        x = x.double()
        unit = F.normalize(x, dim=-1)
        pending = self._sessions.get(layer)
        n = 0 if pending is None else pending["n"]
        vector = x.sum(dim=0)
        square = x.square().sum(dim=(0, -1))
        direction = unit.sum(dim=0)
        diagonal = unit.square().sum(dim=(0, -1))
        if pending is not None:
            vector += pending["sum"].to(x.device)
            square += pending["sum_sq"].to(x.device)
            direction += pending["direction"].to(x.device)
            diagonal += pending["diagonal"].to(x.device)
            tail = torch.cat((pending["tail"].to(x.device), unit))
            smooth_sum = pending["smooth_sum"].to(x.device)
        else:
            tail = unit
            smooth_sum = x.new_zeros(len(LAGS) + 1)
        old = len(tail) - len(unit)
        for i, lag in enumerate(LAGS, 1):
            start = max(old, lag)
            if start < len(tail):
                pairs = (tail[start:] * tail[start - lag:len(tail) - lag]).sum(dim=-1)
                smooth_sum[i].add_(pairs.sum())
        n += len(x)
        position_sum = position_count = None
        if self.positions:
            pos_idx = torch.as_tensor(pos_idx, dtype=torch.long, device=x.device)
            position_count = torch.bincount(pos_idx, minlength=128).to(x.dtype)
            position_sum = x.new_zeros(128, *self.shape).index_add_(0, pos_idx, x)
            if pending is not None:
                position_sum += pending["pos_sum"].to(x.device)
                position_count += pending["pos_count"].to(x.device)
        if not finish:
            self._sessions[layer] = {
                "n": n, "sum": vector, "sum_sq": square,
                "direction": direction, "diagonal": diagonal,
                "tail": tail[-max(LAGS):].clone(),
                "pos_sum": position_sum, "pos_count": position_count, "smooth_sum": smooth_sum,
            }
            return

        self._sessions.pop(layer, None)
        self.session_count[layer] += 1
        within = (square - vector.square().sum(dim=-1) / n).clamp_min(0)
        self.session_within[layer].add_(within.to(self.device))
        session_direction = F.normalize(vector, dim=-1)
        self.session_directions[layer].add_(session_direction.to(self.device))
        self.session_direction_sq[layer].add_(session_direction.square().sum(dim=-1).to(self.device))
        smooth_sum[0] = (direction.square().sum(dim=-1) - diagonal).sum()
        self.smooth_sum[layer].add_(smooth_sum.to(self.device))
        pairs = self.smooth_count.new_tensor((n * (n - 1), *(max(0, n - lag) for lag in LAGS)))
        self.smooth_count[layer].add_(pairs, alpha=self.sum_sq[layer].numel())
        if self.positions:
            counts = position_count.view(128, *([1] * len(self.shape)))
            self.pos_sum[layer].add_((position_sum - counts * (vector / n)).to(self.device))
            position_count = position_count.to(self.device)
            design = self.pos_design[layer]
            design.diagonal().add_(position_count)
            design.addr_(position_count, position_count, alpha=-1 / n)

    def mean(self, layer):
        n = self.count[layer]
        return self.sum[layer] / n if n else None

    def covariance(self, layer):
        mean = self.mean(layer).to(self.gram_device)
        return self.gram[layer] / self.count[layer] - mean.unsqueeze(-1) * mean.unsqueeze(-2)

    def centered_spectrum(self, layer, rank, eigen_device=None):
        cov = self.covariance(layer)
        if eigen_device is not None:
            cov = cov.to(eigen_device)
        values, basis = torch.linalg.eigh(cov)
        return values.to(self.device), basis[..., -rank:].flip(-1).to(self.device)

    def centered_basis(self, layer, rank, eigen_device=None):
        mean = self.mean(layer)
        if mean is None:
            return None
        _, basis = self.centered_spectrum(layer, rank, eigen_device=eigen_device)
        return mean, basis

    def region_metrics(self, layer):
        mean = self.mean(layer)
        n, sessions = self.count[layer], self.session_count[layer]
        row = {
            "tokens": n, "sessions": sessions, "mean_norm": None, "mean_vector_norm": None,
            "p_global": None, "p_between": None, "p_within": None, "p_pos": None,
            "p_residual": None, "snr": None, "cross_session_mean_cosine": None,
        }
        row.update({
            key: _ratio(float(value), float(count))
            for key, value, count in zip(
                ("within_session_pairwise_cosine", *(f"adj_cosine_lag{lag}" for lag in LAGS)),
                self.smooth_sum[layer].tolist(), self.smooth_count[layer].tolist(), strict=True,
            )
        })
        if mean is None:
            return row
        total = float(self.sum_sq[layer].sum())
        global_energy = min(total, float(mean.square().sum()) * n)
        row.update(mean_norm=float(self.sum_norm[layer].mean()) / n,
                   mean_vector_norm=float(mean.norm(dim=-1).mean()),
                   p_global=_ratio(global_energy, total))
        if not sessions:
            return row
        centered = total - global_energy
        within = min(centered, float(self.session_within[layer].sum()))
        between = centered - within
        row.update(p_between=_ratio(between, total), p_within=_ratio(within, total),
                   snr=_ratio(between, global_energy))
        if sessions > 1:
            cross = self.session_directions[layer].square().sum(dim=-1)
            row["cross_session_mean_cosine"] = float(
                ((cross - self.session_direction_sq[layer]) / (sessions * (sessions - 1)))
                .mean().clamp(-1, 1)
            )
        if self.positions:
            sums = self.pos_sum[layer].flatten(1)
            coefficients = torch.linalg.pinv(self.pos_design[layer], hermitian=True) @ sums
            position_energy = min(within, max(0, float((sums * coefficients).sum())))
            row.update(p_pos=_ratio(position_energy, total),
                       p_residual=_ratio(within - position_energy, total))
        return row

    def summary(self, layer, top=None, reference=None, vocab=None, centered=None, eigen_device=None):
        row = self.region_metrics(layer)
        if not row["tokens"]:
            return None
        if top is None:
            top = (1, 4, 16 if len(self.shape) == 1 else 8)
        raw_gram = self.gram[layer] / self.count[layer]
        if eigen_device is not None:
            raw_gram = raw_gram.to(eigen_device)
        raw = torch.linalg.eigvalsh(raw_gram).to(self.device)
        if centered is None:
            centered = self.centered_spectrum(layer, 16, eigen_device=eigen_device)
        eigenvalues, basis = centered
        row.update(_spectrum(raw, top, "raw"))
        row.update(_spectrum(eigenvalues, top, "centered"))
        mean = self.mean(layer)
        row.update(_compare_basis(mean, basis, reference, "text"))
        row.update(_compare_basis(mean, basis, vocab, "vocab"))
        return row

    def merge_(self, other):
        if self._sessions or other._sessions:
            raise ValueError("all sessions must be finalized before merging")
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                value.add_(getattr(other, name).to(value))
        for counts, source in ((self.count, other.count), (self.session_count, other.session_count)):
            for i, n in enumerate(source):
                counts[i] += n
        return self

    def to_cpu(self):
        if self._sessions:
            raise ValueError("all sessions must be finalized before moving accumulators")
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                setattr(self, name, value.cpu())
        self.device = torch.device("cpu")
        self.gram_device = torch.device("cpu")
        return self


def vocab_baseline(weight, vocab_size=None):
    embeddings = weight[:vocab_size]
    stats = SpaceAccumulator(1, (weight.shape[-1],))
    for block in embeddings.detach().split(4096):
        stats.update(0, block)
    centered = stats.centered_spectrum(0, 16, eigen_device=weight.device)
    mean, basis = stats.mean(0), centered[1]
    result = stats.summary(0, centered=centered, eigen_device=weight.device)
    result.update(mean_vector=mean.tolist(), top16_basis=basis.tolist())
    return result, (mean, basis)


def extract_oos_basis(acc):
    return {
        region: {
            name: [
                space.centered_basis(layer, 8)
                if name in ("k_pre_rope", "v") and space.gram is not None
                else ((mean, None) if (mean := space.mean(layer)) is not None else None)
                for layer in range(len(space.count))
            ]
            for name, space in spaces.items()
        }
        for region, spaces in acc.items()
    }


def rope_band_energy(mu):
    """rotate_half 中频率 i 对应 i 与 i + d_h/2，频带按频率连续划分。"""
    left, right = mu.double().chunk(2, dim=-1)
    energy = left.square() + right.square()
    bands = torch.stack([band.sum() for band in energy.tensor_split(4, dim=-1)])
    total = float(bands.sum())
    if not total:
        return None
    result = (bands / total).tolist()
    largest = max(range(4), key=result.__getitem__)
    result[largest] = 1 - math.fsum(value for i, value in enumerate(result) if i != largest)
    return result


def _logits(q, k):
    heads, length, dim = k.shape
    grouped = q.reshape(heads, -1, dim)
    return torch.bmm(grouped, k.mT).reshape(len(q), length)


def rope_score_components(q_last, keys, k_pre, cos, sin, scaling, mu, basis):
    """以缓存 K 的 raw 打分为锚，在线性 RoPE 空间中扣除 OOS 分量。"""
    q = q_last.double() * scaling
    keys, k_pre, mu, basis = (x.double() for x in (keys, k_pre, mu, basis))
    cos, sin = cos.double(), sin.double()

    def rotate(x):
        return apply_rotary_pos_emb(x[None], x[None], cos, sin)[0][0]

    raw = _logits(q, keys)
    bias_post = rotate(mu[:, None])
    bias = _logits(q, bias_post)
    centered = k_pre - mu[:, None]
    subspace = basis[..., :4]
    sub4_post = rotate(mu[:, None] + (centered @ subspace) @ subspace.mT)
    content, content4 = raw - bias, raw - _logits(q, sub4_post)

    half = keys.shape[-1] // 2
    width, extra = divmod(half, 4)
    split = 2 * width + min(extra, 2)
    q_left, q_right = q.chunk(2, dim=-1)
    k_left, k_right = bias_post.chunk(2, dim=-1)
    high = (_logits(q_left[..., :split], k_left[..., :split])
            + _logits(q_right[..., :split], k_right[..., :split]))
    low = (_logits(q_left[..., split:], k_left[..., split:])
           + _logits(q_right[..., split:], k_right[..., split:])) if split < half else torch.zeros_like(high)
    error = max(float((raw - (bias + content)).abs().max()),
                float((bias - high - low).abs().max()),
                float((content - _logits(q, keys - bias_post)).abs().max()),
                float((content4 - _logits(q, keys - sub4_post)).abs().max()))
    return {
        "raw": raw, "bias_only": bias, "debias_mean": content, "debias_top4": content4,
        "bias_high_freq": high, "bias_low_freq": low,
        "identity_max_abs_error": error, "mu_k_rope_band_energy": rope_band_energy(mu),
    }


def _bias_metrics(row, name, variant, x, raw_norm):
    bias = x.mean(dim=1).norm(dim=-1)
    bias = torch.where(raw_norm > 0, bias / raw_norm, 0)
    key = f"{name}_r_bias_{variant}"
    row[key] = float(bias.mean())
    row[f"kv_head_{key}"] = bias.tolist()
    if name == "v" and variant != "debias_top8":
        norm = x.norm(dim=-1).mean(dim=-1)
        row[f"v_norm_{variant}"] = float(norm.mean())
        row[f"kv_head_v_norm_{variant}"] = norm.tolist()


def _value_debias(x, mu, basis):
    # 对均值方向及其与主成分张成的嵌套正交子空间投影，共用 raw 模长作比分母。
    tolerance = torch.finfo(basis.dtype).eps * x.shape[-1]
    mu, basis = mu.to(x), basis.to(x)
    mean_axis = F.normalize(mu, dim=-1, eps=torch.finfo(x.dtype).tiny).unsqueeze(-1)
    yield "debias_mean", x - (x @ mean_axis) @ mean_axis.mT
    for rank in (4, 8):
        u = basis[..., :rank]
        axis = mean_axis - u @ (u.mT @ mean_axis)
        axis = axis - u @ (u.mT @ axis)
        norm = axis.norm(dim=-2, keepdim=True)
        axis = torch.where(norm > tolerance, axis / norm.clamp_min(tolerance), 0)
        target = x if rank == 4 else x.mean(dim=1, keepdim=True)
        residual = target - (target @ u) @ u.mT
        yield f"debias_top{rank}", residual - (residual @ axis) @ axis.mT


def _logit_metrics(row, scores, valid, variant):
    eligible = scores[:, valid]
    row[f"lse_{variant}"] = float(eligible.logsumexp(dim=-1).mean()) if eligible.numel() else None
    row[f"mean_logit_{variant}"] = float(eligible.mean()) if eligible.numel() else None
    lse = row[f"lse_{variant}"]
    row[f"eff_per_token_logit_{variant}"] = lse - math.log(scores.shape[-1]) if lse is not None else None


def score_layer(index, q_last, keys, values, k_pre, rotary_prefix, valid, indices, scaling, oos_basis):
    """诊断末位 T。只替换证据区与干扰区，原因果和窗口掩码保持一致。"""
    raw = _logits(q_last.double() * scaling, keys.double())
    global_scores = {variant: raw if variant == "raw" else raw.clone() for variant in SCORE_VARIANTS}
    rows = dict.fromkeys(REGIONS)
    means = {}
    fitted = set()
    for region in REGIONS:
        positions = indices[region]
        if not positions.numel():
            continue
        visible = valid[positions]
        row = {"tokens": len(positions), "eligible_tokens": int(visible.sum())}
        local_raw = raw[:, positions]
        _logit_metrics(row, local_raw, visible, "raw")
        if region in SOFT_REGIONS:
            k, v = k_pre[:, positions].double(), values[:, positions].double()
            means[region] = {"k_pre_rope": k.mean(dim=1), "v": v.mean(dim=1)}
            for variant in ("bias_only", *DEBIAS):
                for metric in ("lse", "mean_logit", "eff_per_token_logit"):
                    row[f"{metric}_{variant}"] = None
            for variant in (*DEBIAS, "debias_top8"):
                row[f"v_r_bias_{variant}"] = row[f"kv_head_v_r_bias_{variant}"] = None
                if variant != "debias_top8":
                    row[f"k_r_bias_{variant}"] = row[f"kv_head_k_r_bias_{variant}"] = None
                    row[f"v_norm_{variant}"] = row[f"kv_head_v_norm_{variant}"] = None
            row.update(dict.fromkeys((
                "mu_k_rope_band_energy", "identity_max_abs_error", "bias_lse_high_freq",
                "bias_lse_low_freq", "bias_mean_logit_high_freq", "bias_mean_logit_low_freq",
            )))
            k_norm, v_norm = k.norm(dim=-1).mean(dim=-1), v.norm(dim=-1).mean(dim=-1)
            _bias_metrics(row, "k", "raw", k, k_norm)
            _bias_metrics(row, "v", "raw", v, v_norm)
            basis = (oos_basis or {}).get(region)
            if basis is not None:
                v_basis, k_basis = basis["v"][index], basis["k_pre_rope"][index]
                if v_basis is not None:
                    for variant, v_residual in _value_debias(v, *v_basis):
                        _bias_metrics(row, "v", variant, v_residual, v_norm)
                if k_basis is not None:
                    mu, u = (item.to(k) for item in k_basis)
                    cos, sin = (tensor[:, positions] for tensor in rotary_prefix)
                    result = rope_score_components(q_last, keys[:, positions], k, cos, sin, scaling, mu, u)
                    centered = k - mu[:, None]
                    top4 = u[..., :4]
                    _bias_metrics(row, "k", "debias_mean", centered, k_norm)
                    _bias_metrics(row, "k", "debias_top4", centered - (centered @ top4) @ top4.mT, k_norm)
                    for variant in ("bias_only", *DEBIAS):
                        _logit_metrics(row, result[variant], visible, variant)
                        global_scores[variant][:, positions] = result[variant]
                    for band in ("high_freq", "low_freq"):
                        band_row = {}
                        _logit_metrics(band_row, result[f"bias_{band}"], visible, band)
                        row[f"bias_lse_{band}"] = band_row[f"lse_{band}"]
                        row[f"bias_mean_logit_{band}"] = band_row[f"mean_logit_{band}"]
                    row["mu_k_rope_band_energy"] = result["mu_k_rope_band_energy"]
                    row["identity_max_abs_error"] = result["identity_max_abs_error"]
                    fitted.add(region)
        rows[region] = row

    missing = {region for region in SOFT_REGIONS
               if rows[region] is not None and rows[region]["eligible_tokens"] and region not in fitted}
    for variant, logits in global_scores.items():
        probabilities = (logits.masked_fill(~valid, -math.inf).softmax(dim=-1)
                         if variant == "raw" or (fitted and not missing) else None)
        for region, row in rows.items():
            if row is not None:
                row[f"mass_{variant}"] = (
                    float(probabilities[:, indices[region]].sum(dim=-1).mean())
                    if probabilities is not None else None
                )

    evidence, distractor = (rows[region] for region in SOFT_REGIONS)
    result = {
        "layer": index, "regions": rows,
        "ev_di_mean_cosine": {
            space: mean_cosine(means.get("evidence_soft", {}).get(space),
                               means.get("distractor_soft", {}).get(space))
            for space in ("k_pre_rope", "v")
        },
    }
    for variant in ("raw", *DEBIAS):
        key = f"eff_per_token_logit_{variant}"
        a, b = ((row or {}).get(key) for row in (evidence, distractor))
        result[f"ev_minus_di_eff_{variant}"] = a - b if a is not None and b is not None else None
        result[f"ev_mass_{variant}"] = (evidence or {}).get(f"mass_{variant}")
    return result


@dataclass(frozen=True)
class SessionSpan:
    region: str
    positions: torch.Tensor
    pos_idx: torch.Tensor | None


def assign_disjoint_session_spans(history, order, core, regions):
    """先按物理区域裁剪，再将共用边界按该区域内的会话顺序归属。"""
    offset = regions["sink_or_system"][0][1]
    labels = torch.full((len(history.slots),), -1, dtype=torch.int8)
    for label, region in enumerate(SOFT_REGIONS):
        for start, end in regions[region]:
            assert offset <= start < end <= offset + len(labels), "invalid soft region interval"
            assert (labels[start - offset:end - offset] == -1).all(), "overlapping soft regions"
            labels[start - offset:end - offset] = label
    assert (labels >= 0).all(), "soft regions must cover the history"

    source_spans = history.session_position_spans()
    segmented = "session_encoder_tokens" in history.metadata
    assigned = torch.zeros_like(labels, dtype=torch.bool)
    sessions = {}
    for session in order:
        region = "evidence_soft" if session in core else "distractor_soft"
        start, end = source_spans[session]
        assert 0 <= start <= end <= len(labels), "invalid session span"
        keep = (labels[start:end] == SOFT_REGIONS.index(region)) & ~assigned[start:end]
        positions = torch.where(keep)[0]
        assigned[start:end] |= keep
        sessions[session] = SessionSpan(
            region, positions + start + offset, positions % 128 if segmented else None,
        )
    assert assigned.all(), "soft regions must have exactly one session owner per position"
    return sessions


@torch.inference_mode()
def prepare_session_aligned_text_control(history, texts, order, core, tokenizer, special_ids,
                                         reader_embedding, sink, suffix, session_spans,
                                         vocab_size=None):
    prefix, suffix, regions = assemble_input(history, sink, suffix, reader_embedding)
    for session in order:
        span = session_spans[session]
        n = len(span.positions)
        if session in core or not n:
            continue
        source = tokenizer.encode(texts[session], add_special_tokens=False, truncation=False)
        tokens = [token for token in source if token not in special_ids
                  and (vocab_size is None or token < vocab_size)]
        if not tokens and vocab_size is None:
            tokens = source
        if not tokens:
            raise ValueError(f"no text tokens for distractor session {session}")
        ids = torch.tensor(
            (tokens * ((n + len(tokens) - 1) // len(tokens)))[:n],
            device=reader_embedding.weight.device,
        )
        prefix.index_copy_(0, span.positions.to(prefix.device), reader_embedding(ids).to(prefix))
    return prefix, suffix, regions


def _chunk_plan(session_spans, start, end, device):
    groups = {region: [] for region in SOFT_REGIONS}
    bounds = torch.tensor([start, end])
    for session, span in session_spans.items():
        a, b = torch.searchsorted(span.positions, bounds).tolist()
        if a < b:
            groups[span.region].append((
                session, (span.positions[a:b] - start).to(device),
                span.pos_idx[a:b] if span.pos_idx is not None else None,
                b == len(span.positions),
            ))
    return {
        region: (torch.cat([part[1] for part in parts]), parts)
        for region, parts in groups.items() if parts
    }


def _accumulate(space, layer, vectors, groups, accumulator, question, oos, excluded):
    for region, (positions, parts) in groups.items():
        total = accumulator[region][space] if accumulator is not None else None
        local = question[region][space] if question is not None else None
        if total is not None or local is not None:
            selected = vectors.index_select(0, positions)
            for target in (total, local):
                if target is not None:
                    target.update(layer, selected)
            cursor = 0
            for _, part, pos_idx, finish in parts:
                end = cursor + len(part)
                if total is not None:
                    total.update_session(layer, selected[cursor:end], pos_idx, finish)
                if local is not None:
                    local.update_session(layer, selected[cursor:end], finish=finish)
                cursor = end
        if oos is not None:
            allowed = [part for session, part, _, _ in parts if session not in excluded]
            if allowed:
                oos[region][space].update(layer, vectors.index_select(0, torch.cat(allowed)))


def _residual_sums(sums, layer, hidden, output, h0, groups):
    hidden, output, h0 = hidden.float(), output.float(), h0.float()
    norms = hidden.norm(dim=-1)
    stats = torch.stack((
        F.cosine_similarity(hidden, h0, dim=-1),
        (output - hidden).norm(dim=-1) / norms.clamp_min(torch.finfo(hidden.dtype).tiny),
        norms,
    ), dim=-1)
    for region, (positions, _) in groups.items():
        sums[region][layer].add_(stats.index_select(0, positions).sum(0, dtype=torch.float64)
                                .to(sums[region].device))


def _prefill_geometry(lm, prefix, session_spans, accumulator, question, oos, excluded, chunk_size):
    # 无长度裁剪的原生 cache 保留每层前缀，原生 attention 仍按模型窗口执行。
    cache = DynamicCache()
    residuals = {
        region: torch.zeros((len(lm.model.layers), 3), device=prefix.device, dtype=torch.float64)
        for region in SOFT_REGIONS
    } if question is not None or accumulator is not None else None
    handles = []

    def capture_norm(index):
        def capture(_module, _args, output):
            _accumulate("normed", index, output[0], groups, accumulator, question, oos, excluded)
        return capture

    def capture_hidden(index):
        def capture(_module, args, kwargs, output):
            hidden = (args[0] if args else kwargs["hidden_states"])[0]
            next_hidden = output[0] if isinstance(output, tuple) else output
            _accumulate("hidden", index, hidden, groups, accumulator, question, oos, excluded)
            if residuals is not None:
                _residual_sums(residuals, index, hidden, next_hidden[0], h0, groups)
        return capture

    try:
        for index, layer in enumerate(lm.model.layers):
            handles.append(layer.input_layernorm.register_forward_hook(capture_norm(index)))
            handles.append(layer.register_forward_hook(capture_hidden(index), with_kwargs=True))
        for start in range(0, len(prefix), chunk_size):
            end = min(start + chunk_size, len(prefix))
            groups = _chunk_plan(session_spans, start, end, prefix.device)
            h0 = prefix[start:end]
            cache = lm.model(inputs_embeds=h0[None], past_key_values=cache, use_cache=True,
                             return_dict=True).past_key_values
    finally:
        for handle in handles:
            handle.remove()
    if accumulator is not None:
        for region, spaces in accumulator.items():
            sums = spaces["hidden"].residual_sums
            sums.add_(residuals[region].to(sums))
    return cache, residuals


def inverse_prefix_rope(keys, rotary):
    cos, sin = rotary
    keys = keys.float()
    return apply_rotary_pos_emb(keys, keys, cos.float(), -sin.float())[0]


def _question_geometry(question, space, layer, residuals, count):
    rows = {}
    means = []
    for region in SOFT_REGIONS:
        acc = question[region][space]
        mean = acc.mean(layer)
        means.append(mean)
        row = acc.region_metrics(layer) if mean is not None else None
        if row is not None and space == "hidden":
            row.update(zip(
                ("cos_to_l0", "rel_layer_delta", "residual_norm"),
                (residuals[region][layer] / count[region]).tolist(), strict=True,
            ))
        rows[region] = row
    cosine = mean_cosine(*means) if all(mean is not None for mean in means) else None
    return rows, cosine


@torch.inference_mode()
def analyze_single_step(decoder, prefix, suffix, regions, session_spans, accumulator=None,
                        oos_accumulator=None, excluded_sessions=(), oos_basis=None,
                        chunk_size=8192, collect=True):
    """以一次原生分块 prefill 读取整段前缀，并在问题末位分解各层原始分数。"""
    lm = _lm(decoder)
    if lm.config.model_type not in {"mistral", "qwen3"} or lm.training:
        raise ValueError("probe requires a Mistral or Qwen3 decoder in evaluation mode")
    if not len(prefix) or not len(suffix) or chunk_size < 1:
        raise ValueError("prefix, suffix and chunk size must be nonempty")
    ids = _region_map(regions, len(prefix), len(suffix))
    config = lm.config
    head_dim = lm.model.layers[0].self_attn.head_dim
    shape = (config.num_key_value_heads, head_dim)
    if collect:
        question = {
            region: {
                space: SpaceAccumulator(len(lm.model.layers), dims, device=prefix.device, gram=False)
                for space, dims in zip(SPACES, ((prefix.size(-1),),) * 2 + (shape,) * 2, strict=True)
            }
            for region in SOFT_REGIONS
        }
    else:
        question = None
    cache, residuals = _prefill_geometry(
        lm, prefix, session_spans, accumulator, question, oos_accumulator,
        excluded_sessions, chunk_size,
    )

    offset, end = len(prefix), len(ids)
    key_positions = torch.arange(end, device=prefix.device)
    rotary_prefix = lm.model.rotary_emb(prefix, key_positions[None, :offset])
    groups_prefix = _chunk_plan(session_spans, 0, offset, prefix.device)
    hidden = suffix
    rotary_query = lm.model.rotary_emb(suffix, key_positions[None, offset:])
    indices = {name: torch.where(ids == label)[0].to(prefix.device)
               for label, name in enumerate(REGIONS)}
    count = {region: len(indices[region]) for region in SOFT_REGIONS}
    future = key_positions > key_positions[offset:, None]
    rows = []
    for index, (layer, (prefix_keys, prefix_values)) in enumerate(
        zip(lm.model.layers, cache, strict=True)
    ):
        k_pre = inverse_prefix_rope(prefix_keys, rotary_prefix)[0]
        _accumulate("k_pre_rope", index, k_pre.transpose(0, 1), groups_prefix,
                    accumulator, question, oos_accumulator, excluded_sessions)
        _accumulate("v", index, prefix_values[0].transpose(0, 1), groups_prefix,
                    accumulator, question, oos_accumulator, excluded_sessions)
        if not collect:
            continue

        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        projection_shape = (len(x), -1, head_dim)
        q, k = attn.q_proj(x).view(projection_shape), attn.k_proj(x).view(projection_shape)
        if config.model_type == "qwen3":
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = apply_rotary_pos_emb(q[None], k[None], *rotary_query, unsqueeze_dim=2)
        keys = torch.cat((prefix_keys[0], k[0].transpose(0, 1)), dim=1)
        v = attn.v_proj(x).view(projection_shape).transpose(0, 1)
        values = torch.cat((prefix_values[0], v), dim=1)
        heads = q.size(2)
        query = q[0].transpose(0, 1).reshape(keys.size(0), heads // keys.size(0), len(x), head_dim)
        window = getattr(attn, "sliding_window", config.sliding_window)
        mask = future if window is None else future | (key_positions <= key_positions[offset:, None] - window)

        row = score_layer(index, q[0, -1], keys, values, k_pre, rotary_prefix,
                          ~mask[-1], indices, attn.scaling, oos_basis)
        row["spaces"] = {}
        for space in SPACES:
            row["spaces"][space], cosine = _question_geometry(
                question, space, index, residuals, count,
            )
            row["ev_di_mean_cosine"][space] = cosine
        rows.append(row)
        if index + 1 == len(lm.model.layers):
            break
        scores = torch.bmm(query.flatten(1, 2), keys.transpose(1, 2)) * attn.scaling
        weights = scores.view(heads, len(x), end).float().masked_fill_(mask, -math.inf).softmax(-1)
        grouped = weights.to(values.dtype).view(values.size(0), -1, end)
        heads_out = torch.bmm(grouped, values).view(heads, len(x), head_dim)
        hidden = hidden + attn.o_proj(heads_out.transpose(0, 1).reshape(len(x), -1))
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return rows
