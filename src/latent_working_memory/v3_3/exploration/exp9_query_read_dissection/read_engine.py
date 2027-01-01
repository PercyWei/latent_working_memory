"""只读长前缀，问题和生成 token 使用独立的短 KV。"""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, rotate_half

from .. import REGIONS
from ..exp1p_behavior_eval.decode import DecodeResult
from ..probe import _lm, _region_map, eos_margin


@dataclass(frozen=True)
class ReadSpec:
    name: str
    prefix_kind: str = "full"
    mask_layers: frozenset[int] = frozenset()
    v_recenter_layers: frozenset[int] = frozenset()
    v_mode: str = "recenter"
    v_lambda: float = 1.0
    k_debias_layers: frozenset[int] = frozenset()
    k_mode: str = "none"
    k_lambda: float = 1.0
    soft_logit_bias_layers: frozenset[int] = frozenset()
    soft_logit_bias: float = 0.0
    v_scope: str = "soft"
    ban_first_tokens: tuple[str, ...] = ()
    prompt_suffix: str = ""
    use_cross_basis: bool = False


def build_presets(num_layers: int) -> dict[str, ReadSpec]:
    split = min(7, num_layers)
    shallow = frozenset(range(split))
    deep = frozenset(range(split, num_layers))
    all_layers = shallow | deep
    specs = (
        ReadSpec("B"),
        ReadSpec("QB-all", mask_layers=all_layers),
        ReadSpec("QB-s", mask_layers=shallow),
        ReadSpec("QB-d", mask_layers=deep),
        ReadSpec("T", prefix_kind="text"),
        ReadSpec("TQB-s", prefix_kind="text", mask_layers=shallow),
        ReadSpec("TQB-d", prefix_kind="text", mask_layers=deep),
        ReadSpec("QR-s", k_debias_layers=shallow, k_mode="proj_top4", v_recenter_layers=shallow),
        ReadSpec("QR-s-mean", k_debias_layers=shallow, k_mode="proj_mean", v_recenter_layers=shallow),
        ReadSpec("QV-d", v_recenter_layers=deep),
        ReadSpec("QC-d", k_debias_layers=deep, k_mode="contrast_norm_restore"),
        ReadSpec("QV-all", v_recenter_layers=all_layers),
        ReadSpec("QKV-all", k_debias_layers=shallow, k_mode="proj_mean", v_recenter_layers=all_layers),
        ReadSpec("QV-s", v_recenter_layers=shallow),
        ReadSpec("QV-all-zero", v_recenter_layers=all_layers, v_mode="zero"),
        ReadSpec("QV-all-rand", v_recenter_layers=all_layers, v_mode="random"),
        ReadSpec("QV-all-0.5", v_recenter_layers=all_layers, v_lambda=0.5),
        ReadSpec("QV-di", v_recenter_layers=all_layers, v_scope="distractor"),
        ReadSpec("QV-ev", v_recenter_layers=all_layers, v_scope="evidence"),
        ReadSpec("TQB-all", prefix_kind="text", mask_layers=all_layers),
        ReadSpec("D0-slice", prefix_kind="d0"),
        ReadSpec("D0-pos", prefix_kind="d0_pos"),
        ReadSpec("D0-Rec", prefix_kind="d0", k_debias_layers=shallow,
                 k_mode="proj_top4_recenter", v_recenter_layers=shallow),
        ReadSpec("D0-NoRec", prefix_kind="d0", k_debias_layers=shallow,
                 k_mode="proj_top4", v_recenter_layers=shallow),
        ReadSpec("RefBan", ban_first_tokens=("No", "No information available.")),
        ReadSpec("RefPrompt", prompt_suffix=(
            " Always give your best concrete answer from the context; never refuse or say no "
            "information available."
        )),
        ReadSpec("QK-s-mean", k_debias_layers=shallow, k_mode="proj_mean"),
        ReadSpec("QK-s-top4", k_debias_layers=shallow, k_mode="proj_top4"),
        ReadSpec("QK-s-top4-recenter", k_debias_layers=shallow, k_mode="proj_top4_recenter"),
        ReadSpec("QK-s-top8", k_debias_layers=shallow, k_mode="proj_top8"),
        ReadSpec("QKV-s-top4", k_debias_layers=shallow, k_mode="proj_top4",
                 v_recenter_layers=shallow),
        ReadSpec("QKV-all-top4", k_debias_layers=shallow, k_mode="proj_top4",
                 v_recenter_layers=all_layers),
        ReadSpec("QKV-all-top8", k_debias_layers=shallow, k_mode="proj_top8",
                 v_recenter_layers=all_layers),
        ReadSpec("QKV-all-top4-rand", k_debias_layers=shallow, k_mode="proj_top4",
                 v_recenter_layers=all_layers, v_mode="random"),
        ReadSpec("QKV-all-top4-zero", k_debias_layers=shallow, k_mode="proj_top4",
                 v_recenter_layers=all_layers, v_mode="zero"),
        ReadSpec("QKV-all-mean-rand", k_debias_layers=shallow, k_mode="proj_mean",
                 v_recenter_layers=all_layers, v_mode="random"),
        ReadSpec("Bias+2", soft_logit_bias_layers=shallow, soft_logit_bias=2.0),
        ReadSpec("Bias+2-QV", soft_logit_bias_layers=shallow, soft_logit_bias=2.0,
                 v_recenter_layers=all_layers),
        ReadSpec("Bias+2-QV-rand", soft_logit_bias_layers=shallow, soft_logit_bias=2.0,
                 v_recenter_layers=all_layers, v_mode="random"),
        ReadSpec("Bias+3", soft_logit_bias_layers=shallow, soft_logit_bias=3.0),
        ReadSpec("Bias+3-QV", soft_logit_bias_layers=shallow, soft_logit_bias=3.0,
                 v_recenter_layers=all_layers),
        ReadSpec("Bias+3-QV-rand", soft_logit_bias_layers=shallow, soft_logit_bias=3.0,
                 v_recenter_layers=all_layers, v_mode="random"),
        ReadSpec("QV-amp2", v_recenter_layers=all_layers, v_lambda=-1.0),
        ReadSpec("QV-amp4", v_recenter_layers=all_layers, v_lambda=-3.0),
        ReadSpec("QKV-s-top4-vrand", k_debias_layers=shallow, k_mode="proj_top4",
                 v_recenter_layers=shallow, v_mode="random"),
        ReadSpec("QKV-s-top4-recenter", k_debias_layers=shallow, k_mode="proj_top4_recenter",
                 v_recenter_layers=shallow),
        ReadSpec("QKV-s-top4-recenter-cross", k_debias_layers=shallow, k_mode="proj_top4_recenter",
                 v_recenter_layers=shallow, use_cross_basis=True),
        ReadSpec("QKV-all-top4-recenter", k_debias_layers=shallow, k_mode="proj_top4_recenter",
                 v_recenter_layers=all_layers),
        ReadSpec("QKV-full-top4-recenter", k_debias_layers=all_layers, k_mode="proj_top4_recenter",
                 v_recenter_layers=all_layers),
        ReadSpec("Donor-V", v_recenter_layers=all_layers, v_lambda=-1.0),
        ReadSpec("Donor-V-rand", v_recenter_layers=all_layers, v_lambda=-1.0, v_mode="random"),
        ReadSpec("Donor-Vs", v_recenter_layers=shallow, v_lambda=-1.0),
    )
    return {spec.name: spec for spec in specs}


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def prepare_rotary_prefix(lm, prefix_length, device, dtype):
    """返回与预填时同精度的 [位置, head_dim] 旋转表。"""
    positions = torch.arange(prefix_length, device=device)
    cos, sin = lm.model.rotary_emb(torch.empty(0, device=device, dtype=dtype), positions[None])
    return cos[0], sin[0]


def _debias_keys(keys, cos, sin, basis, index, spec):
    # keys 为前缀视图，FP32 下 .float() 仍可能共享原存储。
    k = keys.float()
    pre = k * cos - rotate_half(k) * sin
    mean = basis["k_pre_mean_soft"][index, :, None]
    if spec.k_mode == "proj_mean":
        edited = pre - spec.k_lambda * mean
    else:
        key = "k_pre_top8_soft" if spec.k_mode == "proj_top8" else "k_pre_top4_soft"
        u = basis[key][index]
        projection = ((pre - mean) @ u) @ u.transpose(1, 2)
        if spec.k_mode in ("proj_top4", "proj_top8"):
            edited = pre - spec.k_lambda * (mean + projection)
        elif spec.k_mode == "proj_top4_recenter":
            edited = pre - spec.k_lambda * (
                mean + projection - basis["k_pre_mean_text"][index, :, None]
            )
        elif spec.k_mode in ("contrast_norm_restore", "recenter_norm_restore"):
            residual = pre - mean - projection
            if spec.k_mode == "recenter_norm_restore":
                residual = residual + basis["k_pre_mean_text"][index, :, None]
            edited = residual * (
                pre.norm(dim=-1, keepdim=True) / residual.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            )
        else:
            raise ValueError(f"unknown k_mode: {spec.k_mode}")
    return (edited * cos + rotate_half(edited) * sin).to(keys.dtype)


class _Reader:
    def __init__(self, decoder, prefix_cache, suffix, regions, spec, basis, rotary, chunk_size,
                 prefix_positions: torch.Tensor | None = None,
                 prefix_pos_offset: int | None = None):
        self.lm = _lm(decoder)
        self.prefix = prefix_cache
        self.offset = prefix_cache.get_seq_length()
        self.spec = spec
        self.chunk_size = chunk_size
        if self.lm.training or not self.offset or not len(suffix) or chunk_size < 1:
            raise ValueError("require eval mode, nonempty prefix and suffix, positive chunk size")
        self.custom_positions = prefix_pos_offset is not None
        if prefix_pos_offset is None:
            self.pos_offset = self.offset
            self.prefix_positions = torch.arange(self.offset, device=suffix.device)
        else:
            if (not isinstance(prefix_positions, torch.Tensor)
                    or prefix_positions.dtype != torch.long
                    or prefix_positions.shape != (self.offset,)):
                raise ValueError(f"expected 1D long prefix_positions of length {self.offset}")
            self.pos_offset = prefix_pos_offset
            self.prefix_positions = prefix_positions.to(suffix.device)
        ids = _region_map(regions, self.offset, len(suffix))[:self.offset].to(suffix.device)
        self.distractor = ids == REGIONS.index("distractor_soft")
        evidence = ids == REGIONS.index("evidence_soft")
        self.soft = self.distractor | evidence
        masks = {"soft": self.soft, "distractor": self.distractor, "evidence": evidence}
        if spec.v_scope not in masks:
            raise ValueError(f"unknown v_scope: {spec.v_scope}")
        self.v_mask = masks[spec.v_scope]
        use_k = spec.k_debias_layers and spec.k_mode != "none"
        if use_k or spec.v_recenter_layers:
            if basis is None:
                raise ValueError(f"{spec.name} requires an out-of-sample basis")
            self.basis = {key: value.to(suffix.device) for key, value in basis.items()}
        if spec.v_recenter_layers:
            if spec.v_mode == "recenter":
                shift = self.basis["v_mean_soft"] - self.basis["v_mean_text"]
            elif spec.v_mode == "zero":
                shift = self.basis["v_mean_soft"]
            elif spec.v_mode == "random":
                ref = self.basis["v_mean_soft"] - self.basis["v_mean_text"]
                noise = torch.randn(
                    ref.shape, generator=torch.Generator().manual_seed(12345), dtype=torch.float32,
                ).to(ref.device)
                unit = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                shift = (unit * ref.norm(dim=-1, keepdim=True)).to(ref.dtype)
            else:
                raise ValueError(f"unknown v_mode: {spec.v_mode}")
            self.v_shift = spec.v_lambda * shift[:, :, None]
        if use_k:
            self.rotary = rotary or prepare_rotary_prefix(
                self.lm, self.offset, suffix.device, suffix.dtype,
            )

    def _prefix_block(self, index, block, keys, values):
        """只生成当前打分所需的临时块，保留系统位置的原始 K/V。"""
        spec = self.spec
        if index in spec.k_debias_layers and spec.k_mode != "none":
            cos, sin = (angle[block].float() for angle in self.rotary)
            edited = _debias_keys(keys, cos, sin, self.basis, index, spec)
            keys = torch.where(self.soft[block, None], edited, keys)
        if index in spec.v_recenter_layers:
            edited = values.float() - self.v_shift[index]
            values = torch.where(self.v_mask[block, None], edited.to(values.dtype), values)
        return keys, values

    def _attention(self, index, attn, q, local_k, local_v, q_positions):
        """各 GQA 组以 bmm 计算，长前缀块和因果短 KV 共享在线 softmax。"""
        layer = self.prefix.layers[index]
        heads, length, dim = q.shape
        kv_heads = local_k.size(0)
        window = getattr(attn, "sliding_window", self.lm.config.sliding_window)
        spec = self.spec
        acc = torch.zeros_like(q, dtype=torch.float32)
        maxima = acc.new_full((heads, length, 1), -math.inf)
        denom = torch.zeros_like(maxima)
        q_pos = q_positions[:, None]
        local_positions = torch.arange(self.pos_offset, self.pos_offset + local_k.size(1),
                                       device=q.device)
        # 仅连续位置可按缓存下标跳过整块，D0-pos 按原位置逐项判断。
        window_start = None
        if window is not None and not self.custom_positions:
            window_start = self.offset + local_k.size(1) - length - window + 1
        # 滑窗层可能只存下前缀末尾的一段。
        for base, keys, values in (
            (self.offset - layer.keys.size(2), layer.keys[0], layer.values[0]),
            (self.offset, local_k, local_v),
        ):
            is_prefix = base < self.offset
            for start in range(base, base + keys.size(1), self.chunk_size):
                end = min(start + self.chunk_size, base + keys.size(1))
                if window_start is not None and end <= window_start:
                    continue
                block = slice(start, end)
                local_block = slice(start - base, end - base)
                k, v = keys[:, local_block], values[:, local_block]
                key_pos = None
                if is_prefix:
                    k, v = self._prefix_block(index, block, k, v)
                    if window is not None or self.custom_positions:
                        key_pos = self.prefix_positions[block]
                else:
                    key_pos = local_positions[local_block]
                # 每个 K/V 块只变换一次，限制同时打分的查询数。
                for row in range(0, length, 64):
                    rows = slice(row, min(row + 64, length))
                    query = q[:, rows].reshape(kv_heads, -1, dim)
                    scores = torch.bmm(query, k.transpose(1, 2)).float()
                    scores = scores.view(heads, -1, end - start).mul_(attn.scaling)
                    if is_prefix:
                        if index in spec.mask_layers:
                            scores.masked_fill_(self.distractor[block], -math.inf)
                        if index in spec.soft_logit_bias_layers and spec.soft_logit_bias:
                            scores.add_(self.soft[block], alpha=spec.soft_logit_bias)
                    if key_pos is not None:
                        blocked = key_pos > q_pos[rows]
                        if window is not None:
                            blocked |= key_pos <= q_pos[rows] - window
                        scores.masked_fill_(blocked, -math.inf)

                    # 全遮蔽块的权重为零，避免出现 -inf - (-inf)。
                    old = maxima[:, rows]
                    new = torch.maximum(old, scores.amax(dim=-1, keepdim=True))
                    shift = new.masked_fill(new.isneginf(), 0)
                    scale = (old - shift).exp_()
                    weights = scores.sub_(shift).exp_()
                    denom[:, rows].mul_(scale).add_(weights.sum(dim=-1, keepdim=True))
                    grouped = weights.to(v.dtype).view(kv_heads, -1, end - start)
                    total = acc[:, rows]
                    total.mul_(scale).add_(torch.bmm(grouped, v).view_as(total))
                    old.copy_(new)
                    del scores, weights, grouped
        return (acc / denom).to(q.dtype).transpose(0, 1).reshape(length, -1)

    def advance(self, hidden, local, first, vocab_size, probes=None):
        """推进一段短输入，只为 first 起的监督或解码位置计算 logits。"""
        lm = self.lm
        pos_base = self.pos_offset + local.get_seq_length()
        new_pos = torch.arange(pos_base, pos_base + len(hidden), device=hidden.device)
        rotary = lm.model.rotary_emb(hidden, new_pos[None])
        for index, layer in enumerate(lm.model.layers):
            if probes is not None and index in (7, 14, 22):
                probes[index] = hidden[first].to("cpu", torch.float32, copy=True)
            attn = layer.self_attn
            x = layer.input_layernorm(hidden)
            shape = (len(x), -1, attn.head_dim)
            q, k = attn.q_proj(x).view(shape), attn.k_proj(x).view(shape)
            if lm.config.model_type == "qwen3":
                q, k = attn.q_norm(q), attn.k_norm(k)
            q, k = apply_rotary_pos_emb(q[None], k[None], *rotary, unsqueeze_dim=2)
            v = attn.v_proj(x).view(shape)
            local_k, local_v = local.update(k.transpose(1, 2), v[None].transpose(1, 2), index)
            out = self._attention(index, attn, q[0].transpose(0, 1), local_k[0], local_v[0],
                                  new_pos)
            hidden = hidden + attn.o_proj(out)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return lm.get_output_embeddings()(lm.model.norm(hidden[first:]))[:, :vocab_size]


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def score_teacher_forced(decoder, prefix_cache, suffix_embeds, gold_token_ids, refusal_token_ids,
                         eos_id, regions, spec, fold_basis=None, rotary_prefix=None,
                         vocab_size=None, chunk_size=8192,
                         prefix_positions: torch.Tensor | None = None,
                         prefix_pos_offset: int | None = None):
    if not len(gold_token_ids):
        raise ValueError("gold_token_ids must be nonempty")
    reader = _Reader(decoder, prefix_cache, suffix_embeds, regions, spec, fold_basis,
                     rotary_prefix, chunk_size, prefix_positions, prefix_pos_offset)

    def score(tokens, probes=None):
        targets = torch.as_tensor(tokens, device=suffix_embeds.device, dtype=torch.long)
        prior = reader.lm.get_input_embeddings()(targets[:-1])
        inputs = torch.cat((suffix_embeds, prior))
        logits = reader.advance(inputs, DynamicCache(), len(suffix_embeds) - 1, vocab_size, probes)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        losses = F.nll_loss(log_probs, targets, reduction="none")
        return losses, log_probs[0, eos_id], logits[0]

    probes = {}
    losses, first_logprob, first_logits = score(gold_token_ids, probes)
    eos_logprob = first_logprob.item()
    delta = eos_margin(first_logits, eos_id)
    del first_logprob, first_logits
    refusal = None
    if refusal_token_ids is not None and len(refusal_token_ids):
        refusal = score(refusal_token_ids)[0].mean().item()
    return {
        "gold_nll_mean": losses.mean().item(), "gold_nll_sum": losses.sum().item(),
        "gold_tokens": len(gold_token_ids), "refusal_nll_mean": refusal,
        "first_eos_logprob": eos_logprob, "delta_eos": delta, "q_hidden_probe": probes,
    }


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def greedy_decode_with_spec(decoder, prefix_cache, suffix_embeds, eos_id, max_new_tokens, regions,
                            spec, fold_basis=None, rotary_prefix=None, vocab_size=None,
                            chunk_size=8192, prefix_positions: torch.Tensor | None = None,
                            prefix_pos_offset: int | None = None,
                            ban_first_token_ids: tuple[int, ...] = ()):
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    reader = _Reader(decoder, prefix_cache, suffix_embeds, regions, spec, fold_basis,
                     rotary_prefix, chunk_size, prefix_positions, prefix_pos_offset)
    local = DynamicCache()
    inputs = suffix_embeds
    token_ids = []
    for step in range(max_new_tokens):
        logits = reader.advance(inputs, local, -1, vocab_size)[0]
        if step == 0:
            if ban_first_token_ids:
                logits = logits.clone()
                logits[list(ban_first_token_ids)] = -math.inf
            delta = eos_margin(logits, eos_id)
        token = logits.argmax()
        token_ids.append(token.item())
        if token_ids[-1] == eos_id:
            return DecodeResult(token_ids, "eos", delta)
        if step + 1 < max_new_tokens:
            inputs = reader.lm.get_input_embeddings()(token[None])
    return DecodeResult(token_ids, "max_new_tokens", delta)
