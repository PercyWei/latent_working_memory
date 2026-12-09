"""对统一的 soft token 位置执行输入级和在线 K/V 干预。"""

from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
import math

import torch
import torch.nn.functional as F

from ..probe import _lm


@dataclass(frozen=True)
class InterventionSpec:
    name: str
    distractors: int | str
    l0_mode: str = "none"
    v_mode: str = "none"
    v_scope: str = "none"
    k_mode: str = "none"
    k_scope: str = "none"
    lambda_v: float = 1.0
    lambda_k: float = 1.0
    norm_target: float | None = None

    def resolve_for_method(self, method):
        if self.k_mode != "auto":
            return self
        return replace(self, k_mode={"sdcc": "mean", "icae": "top4"}[method])

    def condition_name(self):
        name = self.name
        if self.v_mode != "none" and self.lambda_v != 1.0:
            name += f"_lv{self.lambda_v:g}"
        if self.k_mode != "none" and self.lambda_k != 1.0:
            name += f"_lk{self.lambda_k:g}"
        if self.l0_mode == "norm_scale" and self.norm_target is not None:
            name += f"_nt{self.norm_target:g}"
        return name


def scope_layers(scope, num_layers):
    return frozenset(range({"none": 0, "l0": 1, "l0_6": min(7, num_layers),
                            "all": num_layers}[scope]))


def _kv(name, distractors, v="none", k="none", k_mode="auto"):
    return InterventionSpec(name, distractors, v_mode="mean" if v != "none" else "none", v_scope=v,
                            k_mode=k_mode if k != "none" else "none", k_scope=k)


PRESETS = {spec.name: spec for spec in (
    InterventionSpec("d0_baseline", 0),
    InterventionSpec("d0_norm_scale", 0, l0_mode="norm_scale"),
    InterventionSpec("d0_residual", 0, l0_mode="l0_residual"),
    InterventionSpec("d0_static", 0, l0_mode="l0_static"),
    _kv("d0_v_l0_6", 0, v="l0_6"),
    _kv("d0_v_all", 0, v="all"),
    _kv("d0_k_l0", 0, k="l0"),
    _kv("d0_k_l0_6", 0, k="l0_6"),
    _kv("d0_kv_l0_6", 0, v="l0_6", k="l0_6"),
    _kv("d0_kv_all", 0, v="all", k="all"),
    InterventionSpec("dall_baseline", "all"),
    _kv("dall_v_l0_6", "all", v="l0_6"),
    _kv("dall_v_all", "all", v="all"),
    _kv("dall_k_l0", "all", k="l0"),
    _kv("dall_k_l0_6", "all", k="l0_6"),
    _kv("dall_k_l0_mean_only", "all", k="l0", k_mode="mean"),
    _kv("dall_k_l0_6_mean_only", "all", k="l0_6", k_mode="mean"),
    _kv("dall_kv_l0_6", "all", v="l0_6", k="l0_6"),
    _kv("dall_kv_all", "all", v="all", k="all"),
    InterventionSpec("dall_norm_scale", "all", l0_mode="norm_scale"),
)}


def default_groups(distractors, method):
    excluded = {"dall_k_l0_6_mean_only"}
    if method == "sdcc":
        excluded.update(("dall_k_l0_mean_only", "dall_norm_scale"))
    return [name for name, spec in PRESETS.items()
            if spec.distractors == distractors and name not in excluded]


def apply_l0_intervention(prefix, soft_positions, spec, fold_basis, vocab_mean_norm,
                          slot_period=None):
    if spec.l0_mode == "none":
        return prefix, {}

    soft = prefix[soft_positions]
    metadata = {}
    if spec.l0_mode == "norm_scale":
        soft = soft.float()
        target = vocab_mean_norm if spec.norm_target is None else spec.norm_target
        mean_norm = fold_basis["h0_mean_norm"]
        if not math.isfinite(mean_norm) or mean_norm <= 0:
            raise ValueError("L0 norm scaling requires a positive finite fitted mean norm")
        scale = target / mean_norm
        before = soft.norm(dim=-1).mean().item()
        raw = soft.mul_(scale).to(prefix.dtype)
        del soft
        metadata = {
            "l0_norm_scale": scale,
            "l0_target_norm": target,
            "l0_soft_norm_before": before,
            "l0_soft_norm_after": raw.float().norm(dim=-1).mean().item(),
        }
    elif spec.l0_mode in {"l0_static", "l0_residual"}:
        template = fold_basis["h0_slot_template"]
        if template is None:
            skeleton = fold_basis["h0_mean"].to(soft.device).expand_as(soft)
        else:
            period = len(template) if slot_period is None else slot_period
            positions = torch.arange(len(soft), device=soft.device) % period
            skeleton = template.to(soft.device)[positions]
        raw = skeleton if spec.l0_mode == "l0_static" else soft.float() - skeleton.float()
    else:
        raise ValueError(f"unknown L0 intervention: {spec.l0_mode}")

    result = prefix.clone()
    result[soft_positions] = raw.to(prefix.dtype)
    return result, metadata


class OnlineKVIntervention:
    def __init__(self, decoder, soft_positions, spec, fold_basis):
        self.lm = _lm(decoder)
        self.soft_positions = soft_positions
        self.local_soft = soft_positions[:0]
        self.spec = spec
        self.fold_basis = fold_basis
        self.handles = ExitStack()

    def set_chunk(self, start, end):
        soft = self.soft_positions
        self.local_soft = soft[(soft >= start) & (soft < end)] - start

    def _register(self, module, head_shape, transform):
        def hook(_module, _args, output):
            n = len(self.local_soft)
            if n == 0:
                return None
            selected = output[:, self.local_soft]
            data = selected.reshape(output.size(0), n, *head_shape).float()
            result = output.clone()
            result[:, self.local_soft] = transform(data).to(output.dtype).reshape_as(selected)
            return result

        self.handles.callback(module.register_forward_hook(hook).remove)

    def _values(self, values, direction):
        return values - self.spec.lambda_v * (values * direction).sum(-1, keepdim=True) * direction

    def _keys(self, keys, mean, top4):
        removed = mean
        if top4 is not None:
            removed = mean + torch.einsum("bnhd,hdr,hkr->bnhk", keys - mean, top4, top4)
        return keys - self.spec.lambda_k * removed

    def __enter__(self):
        layers = self.lm.model.layers
        spec, basis = self.spec, self.fold_basis
        v_layers = scope_layers(spec.v_scope, len(layers)) if spec.v_mode != "none" else ()
        k_layers = scope_layers(spec.k_scope, len(layers)) if spec.k_mode != "none" else ()
        if k_layers:
            model_type = self.lm.config.model_type
            if model_type not in {"mistral", "qwen3"}:
                raise ValueError(f"unsupported pre-RoPE K hook for model type: {model_type}")
            if spec.k_mode not in {"mean", "top4"}:
                raise ValueError(f"unresolved or unknown K intervention: {spec.k_mode}")
            k_module = "k_norm" if model_type == "qwen3" else "k_proj"

        device = self.soft_positions.device
        try:
            for index in v_layers:
                mean = basis["v_mean"][index].to(device, torch.float32)
                self._register(layers[index].self_attn.v_proj, mean.shape,
                               partial(self._values, direction=F.normalize(mean, dim=-1)))
            for index in k_layers:
                mean = basis["k_mean"][index].to(device, torch.float32)
                top4 = (basis["k_top4"][index].to(device, torch.float32)
                        if spec.k_mode == "top4" else None)
                self._register(getattr(layers[index].self_attn, k_module), mean.shape,
                               partial(self._keys, mean=mean, top4=top4))
        except BaseException:
            self.handles.close()
            raise
        return self

    def __exit__(self, *exc):
        return self.handles.__exit__(*exc)
