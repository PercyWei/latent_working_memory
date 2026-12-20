"""共享 Qwen3 上的独立写入、紧凑读取、显式动作和各阶段监督前向。"""

from collections import OrderedDict
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import chain, islice
import math
import random
import re

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache, Qwen3ForCausalLM

from latent_working_memory.runtime import initialize_device

from .adapters import AdapterBackbone
from .attention import (
    UnitKV,
    contextualized_encode,
    forward_decoder_layers,
    prefill_units,
    prepare_context_kv,
    suffix_forward,
)
from .chunking import Chunk
from .config import ExperimentConfig
from .losses import answer_loss, chunked_cross_entropy, explicit_action_loss, stage_c_loss
from .modules import (
    AdaptiveMeanPoolCompressor,
    CrossSpaceProjector,
    GistCompressor,
    HaltingGateHead,
    InnerAttentionRouter,
    InterRoundResidual,
    LatentTokenEmbeddings,
    SimilarityRouter,
    TokenWrapping,
)
from .training.coverage import coverage_qa_loss
from .training.online_gain import online_qa_loss
from .training.samples import ntp_layout


@dataclass
class _ActivationBudget:
    """同一样本的编码、预填和多轮读取共享保留激活的 token × 层数。"""

    layers: int
    remaining: int

    def take(self, tokens: int, units=(), reserve_half=False) -> int:
        # 后缀反传还要保留上下文 KV 和路由打分，按每 16 个上下文 token 折算 1 个完整激活。
        context = sum(unit[0][0].size(2) for unit in units)
        cost = tokens + math.ceil(context / 16)
        if not cost:
            return 0
        # 分块编码和预填给后续多轮短前向留出空间。
        available = self.remaining // 2 if reserve_half else self.remaining
        keep = min(self.layers, available // cost)
        self.remaining -= keep * cost
        return keep


@dataclass
class ContextMemory:
    token_ids: tuple[Tensor, ...]
    system_kv: list[UnitKV]
    coarse_kv: Sequence[UnitKV | None]
    coarse: Tensor | None
    id_lengths: tuple[int, ...]
    explicit: bool
    expanded_kv: OrderedDict[int, UnitKV] = field(default_factory=OrderedDict)
    activation_budget: _ActivationBudget | None = None


@dataclass
class _View:
    units: list[UnitKV]
    remaining: list[int]
    columns: list[int]
    bias: Tensor | None
    rotated_kv: tuple[tuple[Tensor, Tensor], ...] | None = None


_ACTION = re.compile(
    r"\s*(?:<think>.*?</think>\s*)?(?:<expand>\s*(\d+)\s*</expand>|<answer>(.*?)</answer>)\s*",
    re.DOTALL,
)
_BLOCK_PREFILL_STAGE_ERROR = "Block Attention prefill requires stage_a or later; stage0 uses causal generation"
_STAGE_A_UNCHECKPOINTED_TOKEN_LAYERS = 28_000


def _attention_implementation(compute, device):
    if device.type == "cuda" and compute.dtype != "bfloat16":
        raise ValueError("CUDA execution requires compute.dtype=bfloat16")
    if device.type != "cuda" and compute.attention_implementation == "flash_attention_2":
        return "sdpa"
    return compute.attention_implementation


class MemoryCoupledLatentLoopModel(AdapterBackbone):
    def __init__(self, config: ExperimentConfig, backbone=None, tokenizer=None, device=None):
        encoding = config.model.encoding
        expansion = config.model.expansion
        has_latent_controller = expansion is not None and expansion.router_type is not None
        dtype = getattr(torch, config.compute.dtype)
        if device is None:
            device = (
                backbone.device
                if backbone is not None
                else "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        device = torch.device(device)
        backend = _attention_implementation(config.compute, device)
        if device.type == "cuda":
            device = initialize_device(device)
        if backbone is None:
            backbone = Qwen3ForCausalLM.from_pretrained(
                config.model_name_or_path,
                local_files_only=True,
                dtype=dtype,
                attn_implementation=backend,
                device_map={"": device},
            )
        base = backbone.config
        if base.model_type != "qwen3" or any(t != "full_attention" for t in base.layer_types):
            raise ValueError("compact prefill requires a full-attention Qwen3 backbone")
        if (base.rope_scaling or {}).get("rope_type", "default") != "default":
            raise ValueError("compact prefill requires fixed default RoPE")
        if base.attention_dropout:
            raise ValueError("chunk replay requires zero backbone attention dropout")
        if has_latent_controller and expansion.router_type == "inner_attention":
            router_layers = (
                expansion.router_layers
                if expansion.router_layers is not None
                else tuple(range(base.num_hidden_layers // 2, base.num_hidden_layers))
            )
            if max(router_layers) >= base.num_hidden_layers:
                raise ValueError("router_layers exceeds Qwen3 layer count")
        else:
            router_layers = ()

        # 只转换权重；RoPE 的 FP32 inv_freq 在长上下文上需要保留原有精度。
        backbone.requires_grad_(False)
        for p in backbone.parameters():
            if p.dtype != dtype:
                p.data = p.data.to(dtype)
        super().__init__(backbone, config.model.lora)
        self.config = config
        self.tokenizer = tokenizer
        self._has_latent_controller = has_latent_controller
        self.router_layers = router_layers
        d = base.hidden_size
        self.m2 = (
            AdaptiveMeanPoolCompressor(encoding.num_coarse_tokens)
            if encoding.pooling_type == "mean_pool"
            else GistCompressor(encoding.num_coarse_tokens, d)
        )
        self.m3 = CrossSpaceProjector(d)
        self.m4 = TokenWrapping(d, config.model.wrapping)
        if self._has_latent_controller:
            self.m6 = LatentTokenEmbeddings(expansion.num_latent_tokens, d)
            self.m7 = InterRoundResidual(d)
            self.m8 = (
                InnerAttentionRouter(
                    self.router_layers, base.num_attention_heads, expansion.latent_readout
                )
                if expansion.router_type == "inner_attention"
                else SimilarityRouter(d, expansion.latent_readout)
            )
            self.m9 = HaltingGateHead(d, expansion.latent_readout)
        else:
            self.m6 = self.m7 = self.m8 = self.m9 = None
        if config.stage == "stage_c" and config.training.objective.use_soft_gate:
            self.gate_temperature = config.training.objective.gate_temperature
        self.place_on_device(device)
        self.configure_stage()

    def place_on_device(self, device):
        backend = _attention_implementation(self.config.compute, device)
        self.to(device)
        if device.type == "cuda" and self.decoder.embed_tokens.weight.dtype != torch.bfloat16:
            raise ValueError("CUDA execution requires a BF16 Qwen3 backbone")
        if self.decoder.config._attn_implementation != backend:
            self.backbone.get_base_model().set_attn_implementation(backend)

    def module_parameters(self):
        return {
            "m1": self._adapter_parameters("encoder"),
            "m5": self._adapter_parameters("decoder") if self._has_decoder_lora else [],
            **{
                name: list(mod.parameters()) if (mod := getattr(self, name)) is not None else []
                for name in ("m2", "m3", "m4", "m6", "m7", "m8", "m9")
            },
        }

    def configure_stage(self, stage0_phase=None):
        stage = self.config.stage
        training = self.config.training
        if stage == "stage0":
            if stage0_phase is None:
                warmup_steps = training.objective.warmup_steps(training.loop.total_steps)
                stage0_phase = 1 if warmup_steps else 2
            if stage0_phase not in (1, 2):
                raise ValueError("stage0_phase must be 1 or 2")
        elif stage0_phase is not None:
            raise ValueError("stage0_phase only applies to stage0")
        self.stage0_phase = stage0_phase
        stages = {
            "stage0": {2, 3, 4} if stage0_phase == 1 else {1, 2, 3, 4},
            "stage_a": {4, 5},
            "stage_b": {5, 6, 7, 8, 9},
            "stage_b_explicit": {5},
            "stage_c": set(range(1, 10)),
        }
        active = stages[stage]
        if stage == "stage_c":
            control = training.objective.attribution_control
            if control == "c1_frozen_comp":
                active -= {1, 2, 3}
            elif control == "c3_single_step_q":
                active = {1, 2, 3}
        self._adapter_grad = {
            "encoder": 1 in active,
            **({"decoder": 5 in active} if self._has_decoder_lora else {}),
        }
        for name, params in self.module_parameters().items():
            for p in params:
                p.requires_grad_(int(name[1:]) in active)
        self.train(self.training)

    def _method_parameters(self):
        method = {id(p) for group in self.module_parameters().values() for p in group}
        return {k: p for k, p in self.named_parameters() if id(p) in method}

    def trainable_state_dict(self):
        return {k: p.detach().to("cpu", copy=True) for k, p in self._method_parameters().items()}

    @torch.no_grad()
    def load_trainable_state_dict(self, state, allowed_missing_keys=()):
        params = self._method_parameters()
        unexpected = state.keys() - params.keys()
        if unexpected:
            raise ValueError(f"unexpected method parameter names: {sorted(unexpected)}")
        missing = (params.keys() - state.keys()) - set(allowed_missing_keys)
        if missing:
            raise ValueError(f"missing method parameter names: {sorted(missing)}")
        for name, value in state.items():
            param = params[name]
            if value.shape != param.shape or value.dtype != param.dtype:
                raise ValueError(f"method parameter {name!r} shape or dtype differs")
        for name, value in state.items():
            params[name].copy_(value)

    def _ids(self, ids):
        return torch.as_tensor(ids, device=self.device, dtype=torch.long)

    def _embed(self, ids):
        return self.decoder.embed_tokens(self._ids(ids))

    def _embed_blocks(self, blocks):
        """同一编码批次的 token 一次查表，按原块长拆分后再作包装、填充。"""
        ids = list(chain.from_iterable(blocks))
        return self._embed(ids).split(list(map(len, blocks)))

    def _fine_units(self, blocks):
        # ContextMemory 的原文块已是 CPU Tensor，直接拼接，避免逐个 token 转回 Python。
        embedded = self._embed(torch.cat(blocks)).split(list(map(len, blocks)))
        return [self.m4.fine(block) for block in embedded]

    def _activation_budget(self):
        if self.training and torch.is_grad_enabled() and self.config.training.continuous_gain:
            limit = 40_000 if self.config.stage == "stage_c" else 80_000
            return _ActivationBudget(len(self.decoder.layers), limit)
        return None

    def _checkpoint_keep_layers(self, total_tokens: int, budget=None, units=(), reserve_half=False) -> int:
        if budget is not None:
            return budget.take(total_tokens, units, reserve_half) if torch.is_grad_enabled() else 0
        if self.config.stage != "stage_a" or total_tokens <= 0:
            return 0
        return min(len(self.decoder.layers), _STAGE_A_UNCHECKPOINTED_TOKEN_LAYERS // total_tokens)

    def encode_chunks(self, chunks, chunk_indices=None, pooled=None, budget=None):
        """可选的 pooled 列表按编码批次收集投影前的表示，供写入诊断复用。"""
        encoding, compute = self.config.model.encoding, self.config.compute
        if not chunks or any(len(c.token_ids) > encoding.max_chunk_tokens for c in chunks):
            raise ValueError("expected nonempty memory with chunks within max_chunk_tokens")
        indices = tuple(range(len(chunks)) if chunk_indices is None else chunk_indices)
        if (
            not indices
            or any(not 0 <= j < len(chunks) for j in indices)
            or any(a >= b for a, b in zip(indices, indices[1:]))
        ):
            raise ValueError("chunk_indices must be nonempty, strictly increasing, and in range")
        self._activate("encoder")
        gist = self.m2.weight if isinstance(self.m2, GistCompressor) else None
        encoder_trainable = (
            self._adapter_grad["encoder"]
            or (gist is not None and gist.requires_grad)
            or any(p.requires_grad for p in self.m3.parameters())
        )
        use_ckpt = compute.checkpoint_encoder and torch.is_grad_enabled() and (
            self._adapter_grad["encoder"] or (gist is not None and gist.requires_grad)
        )
        width = compute.encode_batch_size
        dropout = self.config.model.lora.encoder.dropout
        if self.training and self._adapter_grad["encoder"] and dropout:
            width = 1
        elif not torch.is_grad_enabled() and not self.training:
            width = max(width, 64)
        with nullcontext() if encoder_trainable else torch.no_grad():
            if encoding.mask_type == "chunk_contextualized":
                raw = self._embed_blocks([c.token_ids for c in chunks[: indices[-1] + 1]])
                encoded = contextualized_encode(
                    self.decoder, raw, indices, gist, use_ckpt,
                    step_context=partial(self._adapter_scope, "encoder"),
                )
                features = encoded if gist is not None else torch.stack([self.m2(h) for h in encoded])
                if pooled is not None:
                    pooled.append(features.detach())
                return self.m3(features)
            selected = [chunks[j] for j in indices]
            result = []
            for start in range(0, len(selected), width):
                inputs = self._embed_blocks([c.token_ids for c in selected[start : start + width]])
                if gist is not None:
                    inputs = [torch.cat((x, gist.to(x.dtype))) for x in inputs]
                padded = pad_sequence(inputs, batch_first=True)
                if use_ckpt:
                    hidden = forward_decoder_layers(
                        self.decoder, padded, use_checkpoint=True,
                        step_context=partial(self._adapter_scope, "encoder"),
                        checkpoint_keep_layers=(
                            budget.take(padded.size(0) * padded.size(1), reserve_half=True) if budget else 0
                        ),
                    )
                else:
                    hidden = self.decoder(inputs_embeds=padded, use_cache=False).last_hidden_state
                features = torch.stack(
                    [self.m2(h[: len(x)]) for x, h in zip(inputs, hidden, strict=True)]
                )
                if pooled is not None:
                    pooled.append(features.detach())
                result.append(self.m3(features))
            return torch.cat(result)

    def encode_chunks_batch(self, chunk_groups: Sequence[Sequence[Chunk]]) -> list[Tensor]:
        if (
            self.config.model.encoding.mask_type == "chunk_independent"
            and not torch.is_grad_enabled()
            and len(chunk_groups) > 1
        ):
            sizes = [len(group) for group in chunk_groups]
            if not all(sizes):
                raise ValueError("expected nonempty memory with chunks within max_chunk_tokens")
            return list(self.encode_chunks(list(chain.from_iterable(chunk_groups))).split(sizes))
        return [self.encode_chunks(group) for group in chunk_groups]

    def prefill_memory(self, chunks, system_ids=(), coarse=None, explicit=False, skip_chunks=()):
        if self.config.stage == "stage0":
            raise ValueError(_BLOCK_PREFILL_STAGE_ERROR)
        if not chunks:
            raise ValueError("expected nonempty memory with chunks within max_chunk_tokens")
        skip = set(skip_chunks)
        if any(j < 0 or j >= len(chunks) for j in skip):
            raise ValueError("skip_chunks index out of range")
        similarity = isinstance(self.m8, SimilarityRouter)
        budget = self._activation_budget()
        unexpanded = None
        if skip and coarse is None and not explicit and not similarity:
            unexpanded = [j for j in range(len(chunks)) if j not in skip]
            if not unexpanded and any(
                len(c.token_ids) > self.config.model.encoding.max_chunk_tokens for c in chunks
            ):
                raise ValueError("expected nonempty memory with chunks within max_chunk_tokens")
            slots = self.encode_chunks(chunks, unexpanded) if unexpanded else ()
        else:
            if coarse is None:
                coarse = self.encode_chunks(chunks, budget=budget)
            expected_shape = (
                len(chunks),
                self.config.model.encoding.num_coarse_tokens,
                self.decoder.config.hidden_size,
            )
            if coarse.shape != expected_shape:
                raise ValueError("coarse tensor must have shape [N,m,d] for the supplied chunks")
            slots = coarse
        self._activate("decoder")
        labels = [()] * len(chunks)
        if explicit:
            if self.tokenizer is None:
                raise ValueError("explicit actions require a tokenizer")
            labels = [
                self.tokenizer.encode(f"[{j + 1}]", add_special_tokens=False)
                for j in range(len(chunks))
            ]
            slots = [
                torch.cat((label, c)) if len(label) else c
                for c, label in zip(slots, self._embed_blocks(labels), strict=True)
            ]
        units = [self.m4.coarse(c) for c in slots]
        use_ckpt = self.config.compute.checkpoint_decoder and torch.is_grad_enabled()
        if not use_ckpt:
            budget = None
        coarse_kv: Sequence[UnitKV | None] = []
        if units:
            coarse_kv = prefill_units(
                self.decoder, units, [self.m4.coarse_drop_prefix] * len(units),
                use_checkpoint=use_ckpt,
                step_context=partial(self._adapter_scope, "decoder"),
                checkpoint_keep_layers=(
                    self._checkpoint_keep_layers(len(units) * max(map(len, units)), budget, reserve_half=True)
                    if use_ckpt else 0
                ),
            )
        if unexpanded is not None:
            scattered: list[UnitKV | None] = [None] * len(chunks)
            for j, kv in zip(unexpanded, coarse_kv, strict=True):
                scattered[j] = kv
            coarse_kv = tuple(scattered)
        system = self._embed(system_ids)
        if self.m4.wrap_memory:
            system = torch.cat((system, self.m4.mem_start))
        return ContextMemory(
            tuple(torch.tensor(c.token_ids, dtype=torch.int32, device="cpu") for c in chunks),
            prefill_units(
                self.decoder, [system] if len(system) else [], use_checkpoint=use_ckpt,
                step_context=partial(self._adapter_scope, "decoder"),
                checkpoint_keep_layers=budget.take(len(system)) if budget else 0,
            ),
            coarse_kv,
            coarse if similarity else None,
            tuple(map(len, labels)),
            explicit,
            activation_budget=budget,
        )

    def _prefill_expanded(self, memory, indices):
        """独立预填缺失的原文块，是否向当前轮暴露仍由 _view 的 expanded 决定。"""
        self._activate("decoder")
        if any(j < 0 or j >= len(memory.token_ids) for j in indices):
            raise ValueError("expanded chunk index out of range")
        missing = [j for j in indices if j not in memory.expanded_kv]
        if missing:
            raw = self._fine_units([memory.token_ids[j] for j in missing])
            use_ckpt = self.config.compute.checkpoint_decoder and torch.is_grad_enabled()
            fine_kv = prefill_units(
                self.decoder, raw, [self.m4.fine_drop_prefix] * len(missing),
                use_checkpoint=use_ckpt,
                step_context=partial(self._adapter_scope, "decoder"),
                checkpoint_keep_layers=(
                    self._checkpoint_keep_layers(
                        len(raw) * max(map(len, raw)), memory.activation_budget, reserve_half=True,
                    ) if use_ckpt else 0
                ),
            )
            memory.expanded_kv.update(zip(missing, fine_kv, strict=True))

    def _view(self, memory, expanded, gates=None):
        """图内 KV 仅在当前样本复用；推理按访问顺序保留展开块。"""
        self._prefill_expanded(memory, sorted(expanded))
        units = list(memory.system_kv)
        offset = sum(u[0][0].size(2) for u in units)
        columns, remaining = [], []
        biases = []
        if gates:
            zero = next(iter(gates.values())).new_zeros(())
            biases.append(zero.expand(offset))
        for j, kv in enumerate(memory.coarse_kv):
            if j in expanded:
                kv = memory.expanded_kv[j]
                memory.expanded_kv.move_to_end(j)
            else:
                remaining.append(j)
                first = offset + self.m4.content_offset + memory.id_lengths[j]
                columns.extend(range(first, first + self.config.model.encoding.num_coarse_tokens))
            length = kv[0][0].size(2)
            if gates:
                biases.append(gates.get(j, zero).expand(length))
            units.append(kv)
            offset += length
        while len(memory.expanded_kv) > self.config.compute.max_cached_expanded:
            memory.expanded_kv.popitem(last=False)
        return _View(units, remaining, columns, torch.cat(biases) if gates else None)

    def _question(self, ids):
        if not len(ids):
            raise ValueError("the question must contain a readout token")
        q = self._embed(ids)
        return torch.cat((self.m4.mem_end, q)) if self.m4.wrap_memory else q

    def _latent_prefix(self, prefix, previous):
        latent = self.m6.weight
        if previous is not None:
            latent = latent + self.m7(previous[0])
            if self.config.model.expansion.latent_update == "overwrite":
                prefix = prefix[:-len(latent)]
        return torch.cat((prefix, latent))

    def _decision(self, memory, expanded, prefix, previous, use_latent=True, halt_only=False):
        if not self._has_latent_controller:
            raise RuntimeError("_decision requires a latent controller")
        if use_latent:
            prefix = self._latent_prefix(prefix, previous)
        z, scores, _ = self._decision_states(memory, expanded, prefix, len(prefix), use_latent, halt_only)
        return prefix, z, scores, self.m9(z)[0]

    def _decision_states(self, memory, expanded, suffix, end, use_latent, halt_only):
        """end 是决策前缀长度。在线训练后接答案时，路由行和跨轮状态仍在此前缀内。"""
        expansion = self.config.model.expansion
        k = expansion.num_latent_tokens
        view = self._view(memory, expanded)
        if not torch.is_grad_enabled() and view.rotated_kv is None:
            view.rotated_kv = prepare_context_kv(self.decoder, view.units)
        rows = k if use_latent and expansion.latent_readout != "last_token" else 1
        hidden, slices = suffix_forward(
            self.decoder,
            view.units,
            suffix[None],
            () if halt_only else self.router_layers,
            None if halt_only else torch.arange(end - rows, end, device=self.device),
            None if halt_only else self._ids(view.columns),
            rotated_kv=view.rotated_kv if not torch.is_grad_enabled() else None,
            use_checkpoint=self.config.compute.checkpoint_decoder and torch.is_grad_enabled(),
            step_context=partial(self._adapter_scope, "decoder"),
            checkpoint_keep_layers=self._checkpoint_keep_layers(len(suffix), memory.activation_budget, view.units),
        )
        z = hidden[:, end - (k if use_latent else 1):end]
        if halt_only:
            return z, None, hidden
        if isinstance(self.m8, InnerAttentionRouter):
            scores = self.m8(slices, len(view.remaining))[0]
        else:
            scores = self.m8(z, memory.coarse[view.remaining])[0]
        full = scores.new_full((len(memory.token_ids),), -torch.inf)
        full = full.scatter(0, self._ids(view.remaining), scores)
        return z, full, hidden

    def _ecr(self, memory, expanded):
        overhead = sum(u[0][0].size(2) for u in memory.system_kv) + int(self.m4.wrap_memory)
        fine_extra = 2 * int(self.m4.wrap_fine)
        # 从实际 KV 宽度计数，已自然包含保留的粗块边界与编号。
        mixed = sum(
            len(memory.token_ids[j]) + fine_extra if j in expanded else kv[0][0].size(2)
            for j, kv in enumerate(memory.coarse_kv)
        )
        return sum(len(t) for t in memory.token_ids) / (mixed + overhead)

    def _permitted(self, memory, expanded, j):
        expansion = self.config.model.expansion
        if expansion is None:
            raise RuntimeError("_permitted requires model.expansion")
        return (
            0 <= j < len(memory.token_ids)
            and j not in expanded
            and (expansion.max_total_expanded is None or len(expanded) < expansion.max_total_expanded)
            and (not expansion.min_ecr or self._ecr(memory, expanded | {j}) >= expansion.min_ecr)
        )

    def _teacher_step(self, memory, expanded, candidates):
        """按原证据顺序选首个允许展开的块，返回与自主展开相同的索引元组。"""
        for j in candidates:
            if self._permitted(memory, expanded, j):
                return (j,)
        return ()

    def _round_expand_cap(self, num_chunks: int) -> int:
        expansion = self.config.model.expansion
        cap = expansion.max_expand_per_round
        if expansion.max_expand_ratio_per_round is not None:
            ratio_cap = max(1, math.ceil(expansion.max_expand_ratio_per_round * num_chunks))
            cap = min(cap, ratio_cap)
        return cap

    def _select(self, memory, expanded, scores):
        expansion = self.config.model.expansion
        round_cap = self._round_expand_cap(len(memory.token_ids))
        probs, order = scores.detach().softmax(0).sort(descending=True, stable=True)
        selected, mass = set(), 0.0
        # 分别批量取回索引和概率，保留原顺序和 Python 浮点累加精度。
        for j, prob in zip(order.tolist(), probs.tolist(), strict=True):
            if not self._permitted(memory, expanded | selected, j):
                continue
            selected.add(j)
            mass += prob
            if mass >= expansion.cum_prob_threshold or len(selected) >= round_cap:
                break
        return tuple(sorted(selected))

    def _stop_token_ids(self) -> set[int]:
        eos = self.backbone.get_base_model().generation_config.eos_token_id
        stops = eos if isinstance(eos, (list, tuple)) else (eos,)
        return {
            token for token in (*stops, getattr(self.tokenizer, "eos_token_id", None))
            if isinstance(token, int)
        }

    def _generate(self, view, prefix, max_new_tokens, action=False) -> list[int]:
        return self._generate_with_scores(view, prefix, max_new_tokens, action, score=False)[0]

    def _generate_with_scores(
        self, view, prefix, max_new_tokens, action=False, score=True,
    ) -> tuple[list[int], list[float], list[float]]:
        self._activate("decoder")
        if torch.is_grad_enabled():
            rotated_kv = prepare_context_kv(self.decoder, view.units)
        else:
            if view.rotated_kv is None:
                view.rotated_kv = prepare_context_kv(self.decoder, view.units)
            rotated_kv = view.rotated_kv
        cache = DynamicCache(rotated_kv) if rotated_kv else DynamicCache()
        ctx_len = rotated_kv[0][0].size(2) if rotated_kv else 0
        return self._greedy_decode_batch(
            [prefix], max_new_tokens, self._stop_token_ids(), cache, [ctx_len],
            score=score, action=action,
        )[0]

    def _pad_prompts(self, prompts, ctx_lens):
        dtype = self.decoder.embed_tokens.weight.dtype
        if len(prompts) == 1:
            return prompts[0][None].to(dtype), None
        prompt = pad_sequence(prompts, batch_first=True, padding_side="left").to(dtype)
        ctx_max, q_max = max(ctx_lens), prompt.size(1)
        ctx_lengths = self._ids(ctx_lens)[:, None]
        q_lengths = self._ids([len(row) for row in prompts])[:, None]
        query_mask = torch.arange(q_max, device=self.device) >= q_max - q_lengths
        context_mask = torch.arange(ctx_max, device=self.device) >= ctx_max - ctx_lengths
        return prompt, torch.cat((context_mask, query_mask), dim=1)

    def _greedy_decode_batch(
        self, prompts, max_new_tokens, eos, cache, ctx_lens, score=False, action=False,
    ):
        batch_size = len(prompts)
        budgets = [max_new_tokens] * batch_size if isinstance(max_new_tokens, int) else max_new_tokens
        prompt, attention_mask = self._pad_prompts(prompts, ctx_lens)
        ctx_max = max(ctx_lens)
        cache_position = torch.arange(ctx_max, ctx_max + prompt.size(1), device=self.device)
        if attention_mask is None:
            position_ids = cache_position[None]
        else:
            position_ids = (attention_mask.long().cumsum(-1)[:, ctx_max:] - 1).clamp_min(0)

        inputs = {"inputs_embeds": prompt}
        tokens = [[] for _ in prompts]
        finished = [budget <= 0 for budget in budgets]
        scores = []
        for step in range(max(budgets)):
            h = self.decoder(
                **inputs, attention_mask=attention_mask, position_ids=position_ids,
                cache_position=cache_position, past_key_values=cache, use_cache=True,
            ).last_hidden_state
            logits = self.lm_head(h[:, -1]).detach()
            next_ids = logits.argmax(-1, keepdim=True)
            if score:
                logp = logits.float().log_softmax(-1)
                top2 = logp.topk(2).values.exp()
                scores.append(torch.stack(
                    (logp.gather(-1, next_ids)[:, 0], top2[:, 0] - top2[:, 1]), dim=-1,
                ))
            for row, token in enumerate(next_ids[:, 0].tolist()):
                if not finished[row]:
                    tokens[row].append(token)
                    finished[row] = (
                        token in eos
                        or bool(action and _ACTION.fullmatch(
                            self.tokenizer.decode(tokens[row], skip_special_tokens=False)
                        ))
                        or step + 1 == budgets[row]
                    )
            if all(finished):
                break
            inputs = {"input_ids": next_ids}
            if attention_mask is not None:
                attention_mask = torch.cat(
                    (attention_mask, attention_mask.new_ones((batch_size, 1))), dim=1,
                )
            position_ids = position_ids[:, -1:] + 1
            cache_position = cache_position[-1:] + 1

        histories = torch.stack(scores, dim=1).tolist() if scores else [()] * batch_size
        results = []
        for row_tokens, history in zip(tokens, histories, strict=True):
            history = history[: len(row_tokens)]
            results.append((row_tokens, [p for p, _ in history], [m for _, m in history]))
        return results

    @torch.inference_mode()
    def causal_generate_batch(
        self, samples, coarse_list, max_new_tokens=32, *, expanded_sets=None, score=True,
    ) -> list[tuple[list[int], list[float], list[float]]]:
        if not samples:
            return []
        if max_new_tokens < 1:
            return [([], [], []) for _ in samples]
        if expanded_sets is None:
            expanded_sets = [()] * len(samples)
        prompts = [
            self._stage0_inputs(dict(sample, kind="ae", answer_ids=[]), coarse, expanded)[0]
            for sample, coarse, expanded in zip(samples, coarse_list, expanded_sets, strict=True)
        ]
        with self.without_adapters():
            return self._greedy_decode_batch(
                prompts, max_new_tokens, self._stop_token_ids(), DynamicCache(),
                [0] * len(prompts), score=score,
            )

    @torch.inference_mode()
    def prefill_generate_batch(
        self, samples, coarse_list, max_new_tokens=32, expanded_sets=None,
    ) -> list[tuple[list[int], list[float], list[float]]]:
        if self.config.stage == "stage0":
            raise ValueError(_BLOCK_PREFILL_STAGE_ERROR)
        if not samples:
            return []
        if max_new_tokens < 1:
            return [([], [], []) for _ in samples]
        expanded_list = (
            [set() for _ in samples] if expanded_sets is None else [set(indices) for indices in expanded_sets]
        )
        if len(expanded_list) != len(samples):
            raise ValueError("expanded_sets must contain one set per sample")
        if any(
            not 0 <= j < len(sample["chunks"])
            for sample, expanded in zip(samples, expanded_list, strict=True)
            for j in expanded
        ):
            raise ValueError("expanded chunk index out of range")
        if len(samples) == 1:
            sample, = samples
            coarse, = coarse_list
            expanded = expanded_list[0]
            memory = self.prefill_memory(sample["chunks"], sample.get("system_ids", ()), coarse)
            return [self._generate_with_scores(
                self._view(memory, expanded), self._question(sample["question_ids"]), max_new_tokens,
            )]

        return self.generate_from_memories(
            self.prefill_memory_batch(samples, coarse_list, skip_sets=expanded_list),
            samples, max_new_tokens, expanded_list,
        )

    @torch.inference_mode()
    def prefill_memory_batch(self, samples, coarse, skip_sets=None):
        """批量预填系统提示和粗块，多种读取方式共享同一份 Pre-RoPE KV。"""
        self._activate("decoder")
        coarse_kv = [[None] * len(sample["chunks"]) for sample in samples]
        coarse_slots = (
            (i, j, slot)
            for i, slots in enumerate(coarse)
            for j, slot in enumerate(slots)
            if skip_sets is None or j not in skip_sets[i]
        )
        while batch := list(islice(coarse_slots, 256)):
            caches = prefill_units(
                self.decoder, [self.m4.coarse(c) for _, _, c in batch],
                [self.m4.coarse_drop_prefix] * len(batch),
            )
            for (i, j, _), cache in zip(batch, caches, strict=True):
                coarse_kv[i][j] = cache

        systems = [tuple(sample.get("system_ids", ())) for sample in samples]
        system_kv = {}
        for sys_ids in dict.fromkeys(systems):
            if self.m4.wrap_memory or sys_ids:
                system = self._embed(sys_ids)
                if self.m4.wrap_memory:
                    system = torch.cat((system, self.m4.mem_start))
                system_kv[sys_ids] = prefill_units(self.decoder, [system])

        return [
            ContextMemory(
                tuple(torch.tensor(c.token_ids, dtype=torch.int32, device="cpu") for c in sample["chunks"]),
                system_kv.get(sys_ids, []), caches,
                slots if isinstance(self.m8, SimilarityRouter) else None,
                (0,) * len(caches), False,
            )
            for sample, sys_ids, slots, caches in zip(samples, systems, coarse, coarse_kv, strict=True)
        ]

    def _prefill_views(self, memories, expanded_sets):
        # 各轮只预填新增的原文块。切换到真值视图时，仅保留仍需读取的展开块。
        for memory, expanded in zip(memories, expanded_sets, strict=True):
            for j in memory.expanded_kv.keys() - expanded:
                del memory.expanded_kv[j]
        missing = (
            (memory, j)
            for memory, expanded in zip(memories, expanded_sets, strict=True)
            for j in sorted(expanded) if j not in memory.expanded_kv
        )
        while batch := list(islice(missing, 32)):
            caches = prefill_units(
                self.decoder, self._fine_units([m.token_ids[j] for m, j in batch]),
                [self.m4.fine_drop_prefix] * len(batch),
            )
            for (memory, j), cache in zip(batch, caches, strict=True):
                memory.expanded_kv[j] = cache
        return [
            self._view(memory, expanded)
            for memory, expanded in zip(memories, expanded_sets, strict=True)
        ]

    def _pad_contexts(self, views):
        ctx_lens = [sum(unit[0][0].size(2) for unit in view.units) for view in views]
        ctx_max = max(ctx_lens)
        padded_kv = []
        for row, (view, length) in enumerate(zip(views, ctx_lens, strict=True)):
            if not length:
                continue
            rotated_kv = prepare_context_kv(self.decoder, view.units)
            view.units.clear()
            if len(views) == 1:
                return list(rotated_kv), ctx_lens
            if not padded_kv:
                padded_kv = [
                    (
                        k.new_zeros((len(views), k.size(1), ctx_max, k.size(3))),
                        v.new_zeros((len(views), v.size(1), ctx_max, v.size(3))),
                    )
                    for k, v in rotated_kv
                ]
            for (dst_k, dst_v), (k, v) in zip(padded_kv, rotated_kv, strict=True):
                dst_k[row, :, -length:] = k[0]
                dst_v[row, :, -length:] = v[0]
            del rotated_kv, k, v
        return padded_kv, ctx_lens

    def _decode_contexts(self, padded_kv, ctx_lens, prompts, max_new_tokens):
        # DynamicCache 初始化时会拷贝每层 KV，逐层移交以免同时保留两份完整上下文。
        cache = DynamicCache(padded_kv.pop(0) for _ in range(len(padded_kv)))
        return self._greedy_decode_batch(
            prompts, max_new_tokens, self._stop_token_ids(), cache, ctx_lens, score=True,
        )

    @torch.inference_mode()
    def generate_from_memories(self, memories, samples, max_new_tokens, expanded_sets=None):
        expanded = [set() for _ in samples] if expanded_sets is None else expanded_sets
        views = self._prefill_views(memories, expanded)
        del memories
        prompts = [self._question(sample["question_ids"]) for sample in samples]
        return self._decode_contexts(*self._pad_contexts(views), prompts, max_new_tokens)

    @torch.inference_mode()
    def first_halt_probs_batch(self, memories, samples, chunk_counts):
        """在预填好的粗块前缀上只计算首轮 M9，各长度按实际可见块数施加 RoPE。"""
        self._activate("decoder")
        views = [
            _View([*memory.system_kv, *memory.coarse_kv[:count]], [], [], None)
            for memory, count in zip(memories, chunk_counts, strict=True)
        ]
        kv, ctx_lens = self._pad_contexts(views)
        prefixes = [self._latent_prefix(self._question(sample["question_ids"]), None) for sample in samples]
        prompts, mask = self._pad_prompts(prefixes, ctx_lens)
        hidden, _ = suffix_forward(self.decoder, (), prompts, rotated_kv=kv, attention_mask=mask)
        k = self.config.model.expansion.num_latent_tokens
        return self.m9(hidden[:, -k:]).sigmoid().cpu()

    def _decision_batch(self, memories, expanded_sets, prefixes, answer_tokens=None):
        views = self._prefill_views(memories, expanded_sets)
        padded_kv, ctx_lens = self._pad_contexts(views)
        prompts, mask = self._pad_prompts(prefixes, ctx_lens)
        expansion = self.config.model.expansion
        k = expansion.num_latent_tokens
        rows = k if expansion.latent_readout != "last_token" else 1
        # 粗块内容列随左填充右移。补齐的列只用于并行计算，选块前按实际块数截断。
        ctx_max = max(ctx_lens)
        columns = pad_sequence([
            self._ids(view.columns) + (ctx_max - length)
            for view, length in zip(views, ctx_lens, strict=True)
        ], batch_first=True)
        hidden, slices = suffix_forward(
            self.decoder, (), prompts, self.router_layers,
            torch.arange(prompts.size(1) - rows, prompts.size(1), device=self.device),
            columns, rotated_kv=padded_kv, attention_mask=mask,
        )
        # 诊断时让作答直接接管同轮已旋转、填充的上下文。生成的答案不进入后续决策。
        decoded = None
        if answer_tokens is not None:
            decoded = self._decode_contexts(padded_kv, ctx_lens, prefixes, answer_tokens)
        del padded_kv
        z = hidden[:, -k:]
        if isinstance(self.m8, InnerAttentionRouter):
            scores = self.m8(slices, max(len(view.remaining) for view in views))
        else:
            scores = [
                self.m8(z[i:i + 1], memory.coarse[view.remaining])[0]
                for i, (memory, view) in enumerate(zip(memories, views, strict=True))
            ]
        full_scores = []
        for score, view, memory in zip(scores, views, memories, strict=True):
            full = score.new_full((len(memory.token_ids),), -torch.inf)
            full[self._ids(view.remaining)] = score[:len(view.remaining)]
            full_scores.append(full)
        return z, full_scores, self.m9(z).sigmoid().cpu(), decoded

    @torch.inference_mode()
    def read_loop_batch(self, memories, samples, max_new_tokens=32, ignore_halt_rounds=0, collect_rounds=False):
        """前 ignore_halt_rounds 轮忽略 M9。collect_rounds 沿完整轨迹在每个可达状态作答。"""
        if not self._has_latent_controller:
            raise RuntimeError("read_loop_batch requires a latent controller")
        prefixes = [self._question(sample["question_ids"]) for sample in samples]
        previous = [None] * len(samples)
        expanded = [set() for _ in samples]
        traces = [[] for _ in samples]
        halt_probs = [[] for _ in samples]
        stop_reasons = ["round_limit"] * len(samples)
        answers = [[] for _ in samples]
        active = list(range(len(samples)))
        expansion = self.config.model.expansion
        for r in range(expansion.max_rounds):
            for i in active:
                prefixes[i] = self._latent_prefix(prefixes[i], previous[i])
            # 终轮和已展开全部块的样本不再选块，作答前向会重读最后的前缀。
            active = [i for i in active if len(expanded[i]) < len(memories[i].token_ids)]
            if not active or r + 1 == expansion.max_rounds:
                break
            z, scores, probs, decoded = self._decision_batch(
                [memories[i] for i in active], [expanded[i] for i in active],
                [prefixes[i] for i in active], max_new_tokens if collect_rounds else None,
            )
            stopped = (probs >= expansion.halt_threshold).tolist()
            continuing = []
            for row, (i, prob) in enumerate(zip(active, probs.tolist(), strict=True)):
                halt_probs[i].append(prob)
                if collect_rounds:
                    answers[i].append((decoded[row], self._ecr(memories[i], expanded[i])))
                elif r >= ignore_halt_rounds and stopped[row]:
                    # 已受硬预算限制时没有真实选择，即使 M9 也预测停机，仍按被迫终止计。
                    possible = any(
                        self._permitted(memories[i], expanded[i], j)
                        for j in range(len(memories[i].token_ids))
                    )
                    stop_reasons[i] = "m9" if possible else "no_selection"
                    continue
                added = self._select(memories[i], expanded[i], scores[row])
                if not added:
                    stop_reasons[i] = "no_selection"
                    continue
                expanded[i].update(added)
                traces[i].append(added)
                previous[i] = z[row:row + 1]
                continuing.append(i)
            active = continuing
        # 轨迹中 no_selection 的终态已经随决策作答。读完全部块或达到上限的终态无需决策。
        pending = [i for i, reason in enumerate(stop_reasons) if not collect_rounds or reason != "no_selection"]
        if pending:
            views = self._prefill_views([memories[i] for i in pending], [expanded[i] for i in pending])
            decoded = self._decode_contexts(
                *self._pad_contexts(views), [prefixes[i] for i in pending], max_new_tokens,
            )
            for i, answer in zip(pending, decoded, strict=True):
                answers[i].append((answer, self._ecr(memories[i], expanded[i])))
        results = []
        for i, memory in enumerate(memories):
            result = {
                "expansions": tuple(traces[i]), "halt_probs": halt_probs[i],
                "stop_reason": "all_expanded" if len(expanded[i]) == len(memory.token_ids) else stop_reasons[i],
            }
            if collect_rounds:
                result["answers"] = answers[i]
            else:
                (ids, logps, margins), ecr = answers[i][0]
                result.update(token_ids=ids, logps=logps, margins=margins, ecr=ecr)
            results.append(result)
        return results

    @torch.no_grad()
    def read_loop(self, memory, question_ids, max_new_tokens=32):
        if not self._has_latent_controller:
            raise RuntimeError("read_loop requires a latent controller")
        if memory.explicit or max_new_tokens < 1:
            raise ValueError(
                "implicit reading requires ordinary memory and a positive token budget"
            )
        first = self._decision(memory, set(), self._question(question_ids), None)
        return self._read_from_decision(memory, first, max_new_tokens)

    def _read_from_decision(self, memory, first, max_new_tokens):
        prefix, z, scores, halt = first
        expanded, trace = set(), []
        expansion = self.config.model.expansion
        for r in range(expansion.max_rounds):
            if (
                halt.sigmoid() >= expansion.halt_threshold
                or r + 1 == expansion.max_rounds
                or len(expanded) == len(memory.token_ids)
            ):
                break
            added = self._select(memory, expanded, scores)
            if not added:
                break
            trace.append(added)
            expanded.update(added)
            prefix, z, scores, halt = self._decision(memory, expanded, prefix, z)
        ids = self._generate(self._view(memory, expanded), prefix, max_new_tokens)
        return {"token_ids": ids, "expansions": tuple(trace), "ecr": self._ecr(memory, expanded)}

    @torch.no_grad()
    def explicit_read_loop(self, memory, question_ids, max_new_tokens=64):
        expansion = self.config.model.expansion
        if expansion is None:
            raise RuntimeError("explicit_read_loop requires model.expansion")
        if not memory.explicit or max_new_tokens < 1:
            raise ValueError(
                "explicit reading requires numbered memory and a positive token budget"
            )
        prefix = self._question(question_ids)
        ids = self._generate(self._view(memory, set()), prefix, max_new_tokens, action=True)
        return self._read_from_action(memory, prefix, ids, max_new_tokens)

    def _read_from_action(self, memory, prefix, ids, max_new_tokens):
        expanded, trace = set(), []
        answer, status = None, "round_limit"
        max_rounds = self.config.model.expansion.max_rounds
        for r in range(max_rounds):
            action = _ACTION.fullmatch(self.tokenizer.decode(ids, skip_special_tokens=False))
            if action is None:
                status = "invalid_action"
                break
            if action[2] is not None:
                answer, status = action[2].strip(), "answer"
                break
            if r + 1 == max_rounds:
                break
            j = int(action[1]) - 1
            if not self._permitted(memory, expanded, j):
                status = "invalid_expansion"
                break
            expanded.add(j)
            trace.append((j,))
            prefix = torch.cat((prefix, self._embed(ids)))
            ids = self._generate(self._view(memory, expanded), prefix, max_new_tokens, action=True)
        return {
            "answer": answer,
            "status": status,
            "token_ids": ids,
            "expansions": tuple(trace),
            "ecr": self._ecr(memory, expanded),
        }

    def _predict(self, view, prefix, targets, budget=None):
        if not len(targets):
            raise ValueError("a supervised answer/action must contain at least one token")
        suffix = torch.cat((prefix, self._embed(targets[:-1])))
        if not torch.is_grad_enabled() and view.rotated_kv is None:
            view.rotated_kv = prepare_context_kv(self.decoder, view.units)
        h, _ = suffix_forward(
            self.decoder, view.units, suffix[None], context_bias=view.bias,
            rotated_kv=view.rotated_kv if not torch.is_grad_enabled() else None,
            use_checkpoint=self.config.compute.checkpoint_decoder and torch.is_grad_enabled(),
            step_context=partial(self._adapter_scope, "decoder"),
            checkpoint_keep_layers=self._checkpoint_keep_layers(len(suffix), budget, view.units),
        )
        return self.lm_head(h[0, -len(targets) :])

    def _answer(self, memory, expanded, prefix, targets, gates=None):
        logits = self._predict(self._view(memory, expanded, gates), prefix, targets, memory.activation_budget)
        return answer_loss(logits, self._ids(targets))

    def _native(self, sample):
        self._activate("decoder")
        targets = sample["answer_ids"]
        prompt = (*sample.get("system_ids", ()), *sample["question_ids"])
        if not prompt or not len(targets):
            raise ValueError("native supervision requires nonempty prompt and answer")
        ids = self._ids((*prompt, *targets[:-1]))
        use_ckpt = self.config.compute.checkpoint_decoder and torch.is_grad_enabled()
        if use_ckpt and len(ids) > 512:
            h = forward_decoder_layers(
                self.decoder, self._embed(ids)[None], use_checkpoint=True,
                step_context=partial(self._adapter_scope, "decoder"),
                checkpoint_keep_layers=self._checkpoint_keep_layers(len(ids), self._activation_budget()),
            )
        else:
            h = self.decoder(input_ids=ids[None], use_cache=False).last_hidden_state
        hidden, labels = h[0, -len(targets) :], self._ids(targets)
        if use_ckpt and len(targets) > 512:
            return chunked_cross_entropy(hidden, labels, self.lm_head, reduction="sum")
        return answer_loss(self.lm_head(hidden), labels)

    @staticmethod
    def stage0_token_count(sample):
        if sample["kind"] == "ae":
            return len(sample["answer_ids"])
        if sample["kind"] == "ntp":
            return ntp_layout(sample).token_count
        raise ValueError("stage 0 requires ntp or ae")

    def _stage0_inputs(self, sample, coarse, expanded=()):
        chunks = sample["chunks"]
        segments = []
        labels = []

        def append(x, targets=None):
            if not len(x):
                return
            segments.append(x)
            labels.append(
                self._ids(targets)
                if targets is not None
                else torch.full((len(x),), -100, device=self.device, dtype=torch.long)
            )

        def append_coarse_span(span_coarse):
            if self.m4.wrap_memory:
                append(self.m4.mem_start)
            for c in span_coarse:
                if self.m4.wrap_coarse:
                    c = torch.cat((self.m4.coarse_start, c, self.m4.coarse_end))
                append(c)
            if self.m4.wrap_memory:
                append(self.m4.mem_end)

        if sample["kind"] == "ntp":
            if sample.get("system_ids"):
                raise ValueError("Stage 0 interleaved NTP does not accept system_ids")
            layout = ntp_layout(sample)
            if len(coarse) != len(layout.compressed):
                raise ValueError("coarse length does not match compressed Stage 0 spans")
            offset = 0
            for (comp_len, _), (raw_start, raw_end) in zip(sample["spans"], layout.raw_spans, strict=True):
                append_coarse_span(coarse[offset : offset + comp_len])
                offset += comp_len
                raw = [token for chunk in chunks[raw_start:raw_end] for token in chunk.token_ids]
                append(self._embed(raw), raw)
        else:
            if len(coarse) != len(chunks):
                raise ValueError("coarse length does not match chunks")
            append(self._embed(sample.get("system_ids", ())))
            # 真值展开沿用 Stage 0 的交错格式，只在连续粗块两侧加记忆边界。
            start = 0
            for j in sorted(expanded):
                if not 0 <= j < len(chunks):
                    raise ValueError("expanded chunk index out of range")
                if start < j:
                    append_coarse_span(coarse[start:j])
                append(self._embed(chunks[j].token_ids))
                start = j + 1
            if start < len(coarse):
                append_coarse_span(coarse[start:])
            append(self._embed(sample["question_ids"]))
            append(self._embed(sample["answer_ids"]), sample["answer_ids"])
        return torch.cat(segments).to(self.decoder.embed_tokens.weight.dtype), torch.cat(labels)

    def forward_stage0(self, sample, coarse=None):
        chunks = sample["chunks"]
        if self.stage0_token_count(sample) < 1:
            raise ValueError("stage 0 requires supervised tokens")
        indices = ntp_layout(sample).compressed if sample["kind"] == "ntp" else None
        if coarse is None:
            coarse = self.encode_chunks(chunks, indices)
        if coarse.shape != (
            len(indices) if indices is not None else len(chunks),
            self.config.model.encoding.num_coarse_tokens,
            self.decoder.config.hidden_size,
        ):
            raise ValueError("coarse tensor must have shape [N,m,d] for the supplied chunks")
        x, labels = self._stage0_inputs(sample, coarse)
        target = labels[1:]
        with self.without_adapters():
            h = forward_decoder_layers(
                self.decoder, x[None, :-1],
                use_checkpoint=(
                    self.config.compute.checkpoint_decoder and torch.is_grad_enabled()
                ),
                step_context=partial(self._adapter_scope, None),
            )
        valid = target != -100
        return chunked_cross_entropy(h[0, valid], target[valid], self.lm_head)

    def _training_memory(self, sample, coarse, memory, explicit=False, skip_chunks=()):
        """复用预填结果时仅复制展开缓存，避免不同监督轨迹互相改写 LRU 顺序。"""
        if memory is not None:
            return replace(memory, expanded_kv=memory.expanded_kv.copy())
        return self.prefill_memory(
            sample["chunks"], sample.get("system_ids", ()), coarse,
            explicit=explicit, skip_chunks=skip_chunks,
        )

    def forward_stage_a(self, sample, coarse=None, memory=None):
        if sample["kind"] == "general_instruct":
            return self._native(sample)
        expanded = set()
        if sample["kind"] != "zero_expand_reg":
            expanded.update(sample.get("expanded", sample.get("evidence", ())))
        skip = ()
        if coarse is None and expanded and self.config.model.encoding.mask_type == "chunk_independent":
            skip = expanded
        memory = self._training_memory(sample, coarse, memory, skip_chunks=skip)
        return self._answer(
            memory, expanded, self._question(sample["question_ids"]), sample["answer_ids"]
        )

    def _collaborate(self, sample, coarse=None, metrics=None, memory=None):
        """隐式 Stage B/C 共用主 QA 入口。两种在线收益监督共享同一条展开轨迹。"""
        if not self._has_latent_controller:
            raise RuntimeError("_collaborate requires a latent controller")
        objective = online_qa_loss if self.config.training.online_gain else coverage_qa_loss
        return objective(self, sample, coarse, memory, metrics)

    def forward_stage_b(self, sample, metrics=None, coarse=None, memory=None):
        if sample["kind"] == "general_instruct":
            loss = self._native(sample)
            if self.config.training.online_gain and metrics is not None:
                metrics["instruct_loss"] = loss.detach()
            return loss
        if sample["kind"] == "zero_expand_reg":
            # 强制仅读粗表示只约束阅读能力，停机标签由主 QA 的展开收益确定。
            loss = self.forward_stage_a(sample, coarse, memory)
            if metrics is not None:
                metrics["reg_loss"] = loss.detach()
            return loss
        return self._collaborate(sample, coarse, metrics, memory)

    def forward_stage_c(self, sample, coarse=None, metrics=None, memory=None):
        objective = self.config.training.objective
        kind = sample["kind"]
        if objective.attribution_control == "c3_single_step_q" and (
            kind != "qa_collab" or not sample["evidence"]
        ):
            return self.m6.weight.new_zeros(())
        if kind == "general_instruct":
            answer = self._native(sample)
        else:
            # 连续收益版由 prefill_memory 统一编码，让写入和读取共享同一份预算。
            if coarse is None and memory is None and not self.config.training.continuous_gain:
                coarse = self.encode_chunks(sample["chunks"])
            if objective.attribution_control == "c1_frozen_comp" and coarse is not None:
                coarse = coarse.detach()
            if kind == "qa_collab":
                return self._collaborate(sample, coarse, metrics, memory)
            if kind != "zero_expand_reg":
                raise ValueError(f"unexpected Stage C microbatch {kind!r}")
            answer = self.forward_stage_a(sample, coarse, memory)
        answer = answer / len(sample["answer_ids"])
        if metrics is not None:
            if not self.config.training.online_gain or kind == "zero_expand_reg":
                metrics["reg_loss"] = answer.detach()
            if kind == "general_instruct":
                metrics["instruct_loss"] = answer.detach()
            elif not self.config.training.online_gain:
                metrics["zero_expand_loss"] = answer.detach()
                key = "zero_expand_lm_loss" if sample.get("is_continuation") else "zero_expand_qa_loss"
                metrics[key] = answer.detach()
        return stage_c_loss(kind, answer, None, None, objective)

    def forward_stage_b_explicit(self, sample, coarse=None, memory=None):
        if sample["kind"] == "general_instruct":
            return self._native(sample)
        if sample["kind"] == "zero_expand_reg":
            sample = {**sample, "evidence": (), "actions": None}
        memory = self._training_memory(sample, coarse, memory, explicit=True)
        prefix = self._question(sample["question_ids"])
        expanded, logits, labels = set(), [], []
        scripted = sample.get("actions")
        evidence = sample.get("evidence", ())
        max_rounds = self.config.model.expansion.max_rounds
        if scripted is not None and (not scripted or len(scripted) > max_rounds):
            raise ValueError("explicit trajectory must fit the round budget")
        for r in range(max_rounds):
            if scripted is not None:
                text = scripted[r]
            elif r + 1 < max_rounds and (step := self._teacher_step(memory, expanded, evidence)):
                text = f"<expand>{step[0] + 1}</expand>"
            else:
                answer = self.tokenizer.decode(sample["answer_ids"], skip_special_tokens=True)
                text = f"<answer>{answer}</answer>"
            action = _ACTION.fullmatch(text)
            if action is None:
                raise ValueError(f"invalid explicit training action {text!r}")
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            view = self._view(memory, expanded)
            logits.append(self._predict(view, prefix, ids))
            labels.append(self._ids(ids))
            if action[2] is not None:
                if scripted is not None and r != len(scripted) - 1:
                    raise ValueError("explicit answer must terminate the trajectory")
                break
            if scripted is not None and r + 1 == len(scripted):
                raise ValueError("explicit trajectory must end with an answer")
            j = int(action[1]) - 1
            if not self._permitted(memory, expanded, j):
                raise ValueError(f"illegal teacher expansion {j + 1}")
            p_self = sample.get("self_probability", 0.0)
            if scripted is None and p_self and random.random() < p_self:
                with torch.no_grad():
                    rollin = self._generate(view, prefix, len(ids), action=True)
                parsed = _ACTION.fullmatch(self.tokenizer.decode(rollin, skip_special_tokens=False))
                if parsed and parsed[1] and self._permitted(memory, expanded, int(parsed[1]) - 1):
                    j, ids = int(parsed[1]) - 1, rollin
            expanded.add(j)
            prefix = torch.cat((prefix, self._embed(ids)))
        return explicit_action_loss(torch.cat(logits), torch.cat(labels))

    def forward(self, sample, metrics=None, *, coarse=None, memory=None):
        stage = self.config.stage
        if stage == "stage_c":
            return self.forward_stage_c(sample, coarse=coarse, metrics=metrics, memory=memory)
        if stage == "stage_b":
            loss = self.forward_stage_b(sample, metrics, coarse=coarse, memory=memory)
        elif stage == "stage0":
            loss = self.forward_stage0(sample, coarse=coarse)
        else:
            loss = getattr(self, f"forward_{stage}")(sample, coarse=coarse, memory=memory)
        if metrics is not None and not metrics:
            metrics["ans_loss"] = loss.detach()
        return loss
