"""VDS 的对数课程表与 Reader 因果加性掩码。"""

import math

import torch


def vds_alpha_max_for_step(
    step, max_steps, vds_alpha_max, vds_alpha_warmup, vds_warmup_frac, vds_ramp_frac
) -> float:
    if not (step >= 1 and max_steps >= 1):
        raise ValueError("step and max_steps must be positive (1-based)")
    if not all(math.isfinite(a) and a >= 1 for a in (vds_alpha_max, vds_alpha_warmup)):
        raise ValueError("VDS alpha limits must be finite and at least 1")
    if not (0 <= vds_warmup_frac and 0 <= vds_ramp_frac and vds_warmup_frac + vds_ramp_frac <= 1):
        raise ValueError("VDS warmup and ramp fractions must be nonnegative and sum to at most 1")
    if vds_alpha_max == 1:
        return 1.0

    warmup_steps = round(max_steps * vds_warmup_frac)
    ramp_steps = round(max_steps * vds_ramp_frac)
    warmup_target = min(vds_alpha_warmup, vds_alpha_max)
    if warmup_steps and step <= warmup_steps:
        return math.exp(math.log(warmup_target) * (step / warmup_steps))
    if ramp_steps and step <= warmup_steps + ramp_steps:
        progress = (step - warmup_steps) / ramp_steps
        log_target = math.log(warmup_target)
        return math.exp(log_target + progress * (math.log(vds_alpha_max) - log_target))
    return float(vds_alpha_max)


def build_vds_attention_mask(
    valid_mask, doc_group_ids, distractor_key_mask, log_alpha,
    mask_mode="cross_doc", dtype=torch.bfloat16,
) -> torch.Tensor:
    if mask_mode not in {"cross_doc", "qa_only"}:
        raise ValueError(f"unknown VDS mask mode: {mask_mode}")
    if valid_mask.ndim != 2 or not (
        valid_mask.shape == doc_group_ids.shape == distractor_key_mask.shape
    ):
        raise ValueError("valid_mask, doc_group_ids and distractor_key_mask must have shape [B, L]")
    if not dtype.is_floating_point:
        raise ValueError("the additive attention mask requires a floating-point dtype")
    batch, length = valid_mask.shape
    if log_alpha.shape != (batch,) or not (torch.isfinite(log_alpha) & (log_alpha >= 0)).all():
        raise ValueError("log_alpha must contain one finite, nonnegative value per sample")
    device = valid_mask.device
    causal = torch.ones((length, length), dtype=torch.bool, device=device).tril()
    allowed = causal.unsqueeze(0) & valid_mask[:, None, :]
    mask = torch.zeros((batch, 1, length, length), dtype=dtype, device=device)
    mask.masked_fill_(~allowed[:, None], float("-inf"))
    queries = doc_group_ids[:, :, None]
    bias_pos = allowed & distractor_key_mask[:, None, :]
    if mask_mode == "cross_doc":
        bias_pos &= queries != doc_group_ids[:, None, :]
    else:
        bias_pos &= queries == -2
    return torch.where(bias_pos[:, None], log_alpha[:, None, None, None].to(dtype), mask)
