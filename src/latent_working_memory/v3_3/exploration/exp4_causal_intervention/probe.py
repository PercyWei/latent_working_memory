"""原生干预预填、同步遥测和贪心生成。"""

from contextlib import ExitStack
from dataclasses import dataclass
import math

import torch

from ..exp2_shallow_norm_decomp.probe import _q_metrics
from ..exp3_soft_token_geometry.probe import _residual_sums
from ..probe import (
    _greedy,
    _layer_records,
    _lm,
    _read,
    _region_map,
    _working_cache,
    eos_margin,
    prefill,
    value_bias_ratio,
)
from .interventions import OnlineKVIntervention, apply_l0_intervention


@dataclass
class InterventionProbeResult:
    token_ids: list[int]
    stop_reason: str
    delta_eos: float | None
    first_logits: torch.Tensor | None
    layers: list[dict]
    q_hidden_states: torch.Tensor | None
    l0_metadata: dict


def _soft_positions(ids, device):
    soft = torch.where((ids == 1) | (ids == 2))[0]
    if not len(soft):
        raise ValueError("expected at least one soft token")
    return soft.to(device)


@torch.inference_mode()
def prefill_with_intervention(decoder, prefix, regions, spec, fold_basis, *, chunk_size=8192):
    """返回干预后的原生 KV cache 与各层软前缀残差流统计。"""
    if not len(prefix) or chunk_size < 1:
        raise ValueError("prefix and chunk size must be nonempty")
    suffix_length = sum(end - start for start, end in regions.get("question_suffix", ()))
    ids = _region_map(regions, len(prefix), suffix_length)
    soft = _soft_positions(ids, prefix.device)
    lm = _lm(decoder)
    sums = {region: prefix.new_zeros((len(lm.model.layers), 3), dtype=torch.float64)
            for region in ("soft", "ev", "di")}
    groups, h0 = None, None

    def start_chunk(start, end):
        nonlocal groups, h0
        kv.set_chunk(start, end)
        labels = ids[start:end]
        labels = labels[labels > 0]
        groups = {
            "soft": (torch.arange(len(labels), device=prefix.device), None),
            "ev": (torch.where(labels == 1)[0].to(prefix.device), None),
            "di": (torch.where(labels == 2)[0].to(prefix.device), None),
        }
        h0 = prefix[start:end][kv.local_soft]

    def observe(index):
        def hook(_module, args, kwargs, output):
            local_soft = kv.local_soft
            if not len(local_soft):
                return
            hidden = args[0] if args else kwargs["hidden_states"]
            output = output[0] if isinstance(output, tuple) else output
            _residual_sums(sums, index, hidden[0, local_soft], output[0, local_soft], h0, groups)
        return hook

    with OnlineKVIntervention(lm, soft, spec, fold_basis) as kv, ExitStack() as handles:
        for index, layer in enumerate(lm.model.layers):
            handles.callback(layer.register_forward_hook(observe(index), with_kwargs=True).remove)
        cache = prefill(lm, prefix, chunk_size=chunk_size, before_chunk=start_chunk)

    counts = (len(soft), int((ids == 1).sum()), int((ids == 2).sum()))
    means = [(sums[region] / max(count, 1)).tolist()
             for region, count in zip(sums, counts, strict=True)]
    return cache, [
        {"soft_cos_to_l0": cosine, "soft_rel_layer_delta": delta, "soft_residual_norm": norm,
         "ev_cos_to_l0": ev[0] if counts[1] else None, "di_cos_to_l0": di[0] if counts[2] else None}
        for (cosine, delta, norm), ev, di in zip(*means, strict=True)
    ]


def _soft_region_metrics(scores, values, positions):
    if not len(positions):
        return None, None
    bias = value_bias_ratio(values.index_select(1, positions)).item()
    lse = scores.index_select(1, positions).logsumexp(dim=-1).mean().item()
    return bias, lse - math.log(len(positions)) if math.isfinite(lse) else None


def _read_first_step(lm, suffix, offset, cache, ids, soft, residuals, baseline_q_hidden,
                     capture_q_hidden):
    region_masks = (ids == torch.arange(4)[:, None]).to(suffix.device, torch.float32)
    evidence, distractor = (torch.where(ids == label)[0].to(suffix.device) for label in (1, 2))
    diagnostics, q_hidden_states = [], []

    def observe(index, hidden, scores, values):
        baseline = baseline_q_hidden[index] if baseline_q_hidden is not None else None
        row = _q_metrics(hidden, baseline)
        if capture_q_hidden:
            q_hidden_states.append(hidden.to(device="cpu", dtype=torch.float32))
        ev_bias, ev_eff = _soft_region_metrics(scores, values, evidence)
        di_bias, di_eff = _soft_region_metrics(scores, values, distractor)
        row.update(
            r_bias_evidence=ev_bias, r_bias_distractor=di_bias,
            ev_eff_per_token_logit=ev_eff, di_eff_per_token_logit=di_eff,
            ev_minus_di_eff=ev_eff - di_eff if ev_eff is not None and di_eff is not None else None,
        )
        diagnostics.append(row)

    hidden, metrics = _read(lm, suffix, offset, cache, region_masks, soft, None, 0, True, observe)
    layers = _layer_records(metrics)
    for row, diagnostic, residual in zip(layers, diagnostics, residuals, strict=True):
        row["r_bias_soft"] = row.pop("r_bias")
        row.update(diagnostic)
        row.update(residual)
    return hidden, layers, torch.stack(q_hidden_states) if capture_q_hidden else None


@torch.inference_mode()
def decode_with_diagnostics(decoder, prefix, suffix, regions, eos_id, max_new_tokens, *, spec,
                            fold_basis, vocab_mean_norm, slot_period=None, vocab_size=None,
                            baseline_q_hidden=None, capture_q_hidden=False, chunk_size=8192):
    """记录逐层读出，有 D=0 基准时计算相对 Q 模长比。"""
    lm = _lm(decoder)
    if lm.config.model_type not in {"mistral", "qwen3"} or lm.training:
        raise ValueError("probe requires a Mistral or Qwen3 decoder in evaluation mode")
    if not len(prefix) or not len(suffix) or max_new_tokens < 0:
        raise ValueError("prefix and suffix must be nonempty and generation budget nonnegative")
    if baseline_q_hidden is not None and (
        baseline_q_hidden.shape != (len(lm.model.layers), *suffix.shape)
        or baseline_q_hidden.device.type != "cpu"
        or baseline_q_hidden.dtype != torch.float32
    ):
        raise ValueError("baseline Q must be CPU FP32 with the current layer and suffix dimensions")
    ids = _region_map(regions, len(prefix), len(suffix))
    soft = _soft_positions(ids, prefix.device)
    prefix, l0_metadata = apply_l0_intervention(
        prefix, soft, spec, fold_basis, vocab_mean_norm, slot_period,
    )
    prefix_cache, residuals = prefill_with_intervention(
        lm, prefix, regions, spec, fold_basis, chunk_size=chunk_size,
    )
    if prefix_cache.get_seq_length() != len(prefix):
        raise ValueError("prefix cache length differs from the prepared prefix")
    offset = len(prefix)
    del prefix
    cache = _working_cache(prefix_cache, len(ids) + max(0, max_new_tokens - 1), None, 0, False)
    del prefix_cache
    hidden, layers, q_hidden = _read_first_step(
        lm, suffix, offset, cache, ids, soft, residuals, baseline_q_hidden, capture_q_hidden,
    )
    if max_new_tokens == 0:
        return InterventionProbeResult(
            [], "diagnostics_only", None, None, layers, q_hidden, l0_metadata,
        )
    token_ids, stop_reason, first_logits = _greedy(
        lm, hidden, len(ids), cache, eos_id, max_new_tokens, vocab_size,
    )
    return InterventionProbeResult(token_ids, stop_reason, eos_margin(first_logits, eos_id),
                                   first_logits, layers, q_hidden, l0_metadata)
