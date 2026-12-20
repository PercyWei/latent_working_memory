"""共享 Qwen3 上的独立写入、紧凑读取、显式动作和各阶段监督前向。"""

from collections import OrderedDict
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from itertools import chain, islice
import math
import random
import re

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer
from peft.tuners.lora.variants import LoraVariant
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache, Qwen3ForCausalLM

from latent_working_memory.runtime import capture_rng, initialize_device, restore_rng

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
from .losses import (
    answer_loss,
    chunked_cross_entropy,
    explicit_action_loss,
    halting_loss,
    routing_kl,
    stage_b_loss,
    stage_c_loss,
)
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
from .training.online_gain import online_qa_loss
from .training.samples import ntp_span_indices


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


class _ComputeDtypeLoraVariant(LoraVariant):
    """保持 LoRA 权重为 FP32，前向与反传统一按基座输出精度计算。"""

    @staticmethod
    def merge_safe(module, active_adapter, orig_weight):
        return orig_weight + module.get_delta_weight(active_adapter).to(orig_weight.dtype)

    @staticmethod
    def merge_unsafe(module, active_adapter, orig_weight):
        orig_weight.data += module.get_delta_weight(active_adapter).to(orig_weight.dtype)

    @staticmethod
    def unmerge(module, active_adapter, orig_weight):
        return orig_weight.data - module.get_delta_weight(active_adapter).to(orig_weight.dtype)

    @staticmethod
    def forward(module, active_adapter, x, result, **kwargs):
        lora_A = module.lora_A[active_adapter]
        lora_B = module.lora_B[active_adapter]
        dropout = module.lora_dropout[active_adapter]
        scaling = module.scaling[active_adapter]
        dtype = result.dtype
        bias_a = lora_A.bias.to(dtype) if lora_A.bias is not None else None
        bias_b = lora_B.bias.to(dtype) if lora_B.bias is not None else None
        hidden = F.linear(dropout(x.to(dtype)), lora_A.weight.to(dtype), bias_a)
        delta = F.linear(hidden, lora_B.weight.to(dtype), bias_b)
        return result + delta * scaling


class MemoryCoupledLatentLoopModel(nn.Module):
    def __init__(self, config: ExperimentConfig, backbone=None, tokenizer=None, device=None):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        encoding = config.model.encoding
        expansion, lora = config.model.expansion, config.model.lora
        self._has_decoder_lora = lora.decoder is not None
        self._has_latent_controller = expansion is not None and expansion.router_type is not None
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
        backend = self._attention_implementation(device)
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
        if self._has_latent_controller and expansion.router_type == "inner_attention":
            self.router_layers = (
                expansion.router_layers
                if expansion.router_layers is not None
                else tuple(range(base.num_hidden_layers // 2, base.num_hidden_layers))
            )
            if max(self.router_layers) >= base.num_hidden_layers:
                raise ValueError("router_layers exceeds Qwen3 layer count")
        else:
            self.router_layers = ()

        # 只转换权重；RoPE 的 FP32 inv_freq 在长上下文上需要保留原有精度。
        backbone.requires_grad_(False)
        for p in backbone.parameters():
            if p.dtype != dtype:
                p.data = p.data.to(dtype)
        projections = list(lora.target_modules)
        self.backbone = get_peft_model(
            backbone,
            LoraConfig(
                r=lora.encoder.rank,
                lora_alpha=lora.encoder.alpha,
                lora_dropout=lora.encoder.dropout,
                target_modules=projections,
            ),
            adapter_name="encoder",
        )
        if self._has_decoder_lora:
            self.backbone.add_adapter(
                "decoder",
                LoraConfig(
                    r=lora.decoder.rank,
                    lora_alpha=lora.decoder.alpha,
                    lora_dropout=lora.decoder.dropout,
                    target_modules=projections,
                ),
            )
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
        self._lora_layers = [
            layer for layer in self.backbone.modules() if isinstance(layer, LoraLayer)
        ]
        variant = _ComputeDtypeLoraVariant()
        for layer in self._lora_layers:
            layer.cast_input_dtype_enabled = False
            for name in layer.lora_A:
                layer.lora_variant[name] = variant
        self._decoder_layer_loras = tuple(
            tuple(layer for layer in block.modules() if isinstance(layer, LoraLayer))
            for block in self.decoder.layers
        )
        if config.stage == "stage_c" and config.training.objective.use_soft_gate:
            self.gate_temperature = config.training.objective.gate_temperature
        self.place_on_device(device)
        self.configure_stage()

    def _attention_implementation(self, device):
        compute = self.config.compute
        if device.type == "cuda" and compute.dtype != "bfloat16":
            raise ValueError("CUDA execution requires compute.dtype=bfloat16")
        if device.type != "cuda" and compute.attention_implementation == "flash_attention_2":
            return "sdpa"
        return compute.attention_implementation

    def place_on_device(self, device):
        backend = self._attention_implementation(device)
        self.to(device)
        if device.type == "cuda" and self.decoder.embed_tokens.weight.dtype != torch.bfloat16:
            raise ValueError("CUDA execution requires a BF16 Qwen3 backbone")
        if self.decoder.config._attn_implementation != backend:
            self.backbone.get_base_model().set_attn_implementation(backend)

    @property
    def decoder(self):
        return self.backbone.get_base_model().model

    @property
    def lm_head(self):
        return self.backbone.get_base_model().lm_head

    @property
    def device(self):
        return self.decoder.embed_tokens.weight.device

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

    def train(self, mode=True):
        super().train(mode)
        # 冻结的写入端在 A/B 保持确定性。只有确实在训练的 LoRA 才采样 dropout。
        for layer in self._lora_layers:
            for name, dropout in layer.lora_dropout.items():
                dropout.train(mode and self._adapter_grad[name])
        return self

    def _adapter_parameters(self, name):
        return [
            p
            for layer in self._lora_layers
            for p in (layer.lora_A[name].weight, layer.lora_B[name].weight)
        ]

    def _restore_adapter_grads(self):
        for name, trainable in self._adapter_grad.items():
            for p in self._adapter_parameters(name):
                p.requires_grad_(trainable)

    def _activate(self, name):
        if self.backbone.active_adapter != name:
            self.backbone.set_adapter(name)
            # PEFT 会冻结另一套 LoRA；两条已构建的计算图反传时仍须能累加叶子梯度。
            self._restore_adapter_grads()

    @contextmanager
    def _adapter_scope(self, name: str | None, layer_index: int | None = None):
        # 检查点重算时恢复该计算图的 LoRA 路由，保留叶子的 requires_grad。
        layers = (
            self._decoder_layer_loras[layer_index]
            if layer_index is not None
            else self._lora_layers
        )
        adapter = [name] if name is not None else None
        disabled = adapter is None
        if not layers or all(
            layer._disable_adapters == disabled and (disabled or layer._active_adapter == adapter)
            for layer in layers
        ):
            yield
            return
        saved = [(layer._active_adapter, layer._disable_adapters) for layer in layers]
        for layer in layers:
            if adapter is not None:
                layer._active_adapter = adapter
            layer._disable_adapters = disabled
        try:
            yield
        finally:
            for layer, (active, was_disabled) in zip(layers, saved, strict=True):
                layer._active_adapter = active
                layer._disable_adapters = was_disabled

    def _method_parameters(self):
        method = {id(p) for group in self.module_parameters().values() for p in group}
        return {k: p for k, p in self.named_parameters() if id(p) in method}

    def trainable_state_dict(self):
        return {k: p.detach().cpu().clone() for k, p in self._method_parameters().items()}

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
                raw = [self._embed(c.token_ids) for c in chunks[: indices[-1] + 1]]
                encoded = contextualized_encode(
                    self.decoder, raw, indices, gist, use_ckpt,
                    step_context=lambda index=None: self._adapter_scope("encoder", index),
                )
                features = encoded if gist is not None else torch.stack([self.m2(h) for h in encoded])
                if pooled is not None:
                    pooled.append(features.detach())
                return self.m3(features)
            selected = [chunks[j] for j in indices]
            result = []
            for start in range(0, len(selected), width):
                inputs = [self._embed(c.token_ids) for c in selected[start : start + width]]
                if gist is not None:
                    inputs = [torch.cat((x, gist.to(x.dtype))) for x in inputs]
                padded = pad_sequence(inputs, batch_first=True)
                if use_ckpt:
                    hidden = forward_decoder_layers(
                        self.decoder, padded, use_checkpoint=True,
                        step_context=lambda index=None: self._adapter_scope("encoder", index),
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
                torch.cat((self._embed(label), c)) if label else c
                for c, label in zip(slots, labels, strict=True)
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
                step_context=lambda index=None: self._adapter_scope("decoder", index),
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
                step_context=lambda index=None: self._adapter_scope("decoder", index),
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
            raw = [self.m4.fine(self._embed(memory.token_ids[j])) for j in missing]
            use_ckpt = self.config.compute.checkpoint_decoder and torch.is_grad_enabled()
            fine_kv = prefill_units(
                self.decoder, raw, [self.m4.fine_drop_prefix] * len(missing),
                use_checkpoint=use_ckpt,
                step_context=lambda index=None: self._adapter_scope("decoder", index),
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
            step_context=lambda index=None: self._adapter_scope("decoder", index),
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
        probs = scores.detach().softmax(0)
        selected, mass = set(), 0.0
        for j in probs.argsort(descending=True, stable=True).tolist():
            if not self._permitted(memory, expanded | selected, j):
                continue
            selected.add(j)
            mass += float(probs[j])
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
        return self._generate_with_scores(view, prefix, max_new_tokens, action)[0]

    def _generate_with_scores(
        self, view, prefix, max_new_tokens, action=False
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
            score=True, action=action,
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
        try:
            with self.backbone.disable_adapter():
                return self._greedy_decode_batch(
                    prompts, max_new_tokens, self._stop_token_ids(), DynamicCache(),
                    [0] * len(prompts), score=score,
                )
        finally:
            self._restore_adapter_grads()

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
            ids = [m.token_ids[j] for m, j in batch]
            embedded = self._embed(torch.cat(ids)).split(list(map(len, ids)))
            caches = prefill_units(
                self.decoder, [self.m4.fine(block) for block in embedded],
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
        prefix, z = self._question(question_ids), None
        expanded, trace = set(), []
        expansion = self.config.model.expansion
        for r in range(expansion.max_rounds):
            prefix, z, scores, halt = self._decision(memory, expanded, prefix, z)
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
        expanded, trace = set(), []
        prefix = self._question(question_ids)
        answer, status = None, "round_limit"
        max_rounds = expansion.max_rounds
        for r in range(max_rounds):
            ids = self._generate(self._view(memory, expanded), prefix, max_new_tokens, action=True)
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
            step_context=lambda index=None: self._adapter_scope("decoder", index),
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
                step_context=lambda index=None: self._adapter_scope("decoder", index),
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
            chunks = sample["chunks"]
            _, raw_spans = ntp_span_indices(chunks, sample["spans"])
            return sum(len(c.token_ids) for start, end in raw_spans for c in chunks[start:end])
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
            compressed, raw_spans = ntp_span_indices(chunks, sample["spans"])
            if len(coarse) != len(compressed):
                raise ValueError("coarse length does not match compressed Stage 0 spans")
            offset = 0
            for (comp_len, _), (raw_start, raw_end) in zip(sample["spans"], raw_spans, strict=True):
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
        indices = ntp_span_indices(chunks, sample["spans"])[0] if sample["kind"] == "ntp" else None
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
        try:
            with self.backbone.disable_adapter():
                h = forward_decoder_layers(
                    self.decoder, x[None, :-1],
                    use_checkpoint=(
                        self.config.compute.checkpoint_decoder and torch.is_grad_enabled()
                    ),
                    step_context=lambda index=None: self._adapter_scope(None, index),
                )
        finally:
            self._restore_adapter_grads()
        valid = target != -100
        return chunked_cross_entropy(h[0, valid], target[valid], self.lm_head)

    def forward_stage_a(self, sample, coarse=None, memory=None):
        if sample["kind"] == "general_instruct":
            return self._native(sample)
        expanded = set(sample.get("expanded", sample.get("evidence", ())))
        if sample["kind"] == "zero_expand_reg":
            expanded.clear()
        if memory is None:
            skip = (
                expanded
                if (coarse is None and expanded and self.config.model.encoding.mask_type == "chunk_independent")
                else ()
            )
            memory = self.prefill_memory(
                sample["chunks"], sample.get("system_ids", ()), coarse, skip_chunks=skip,
            )
        else:
            memory = replace(memory, expanded_kv=OrderedDict(memory.expanded_kv))
        return self._answer(
            memory, expanded, self._question(sample["question_ids"]), sample["answer_ids"]
        )

    def _candidate_pool(self, scores, available, remaining, label_free):
        limit = self.config.training.objective.candidate_pool_size
        ranked = [
            j
            for j in scores.detach().argsort(descending=True, stable=True).tolist()
            if j in available
        ]
        if label_free:
            return ranked[:limit]
        positives = remaining[: min(2, limit)]
        negatives = [j for j in ranked if j not in remaining]
        return (positives + negatives)[:limit]

    def _collaborate(
        self, sample, coarse=None, stage_c=False, metrics=None, memory=None,
        probe_writer=False, split_writer_loss=False,
    ):
        if not self._has_latent_controller:
            raise RuntimeError("_collaborate requires a latent controller")
        objective = self.config.training.objective
        expansion = self.config.model.expansion
        control = objective.attribution_control if stage_c else None
        if probe_writer:
            # 探针保留当前作答视图，在同一条轨迹上拆分完整梯度与直接阅读梯度。
            control = "full"
            edges = {}
        label_free_gate = control == "c4_soft_gate_only"
        supervised_halt = "evidence" in sample or not label_free_gate
        evidence = list(sample["evidence"]) if supervised_halt else []
        n = len(sample["chunks"])
        if len(set(evidence)) != len(evidence) or any(j < 0 or j >= n for j in evidence):
            raise ValueError("evidence must contain distinct zero-based chunk indices")
        system = sample.get("system_ids", ())
        if coarse is None:
            coarse = self.encode_chunks(sample["chunks"]) if memory is None else memory.coarse
        # C-2 只在决策图的写入边界停止梯度，M5/M8 仍可由路由和软门控训练。
        stop_route = (
            control == "c2_no_route_grad" and coarse is not None
            and coarse.requires_grad and torch.is_grad_enabled()
        )
        replay = stop_route and self.training and self.config.model.lora.decoder.dropout > 0
        before_prefill = capture_rng(self.device) if replay else None
        if memory is None or stop_route:
            decision = self.prefill_memory(
                sample["chunks"], system, coarse.detach() if stop_route else coarse
            )
        else:
            decision = replace(memory, expanded_kv=OrderedDict(memory.expanded_kv))
        single = control == "c3_single_step_q"
        route_only = control == "c4_route_only"
        use_pool = stage_c and objective.use_soft_gate
        self_expand = label_free_gate or (stage_c and sample.get("self_expand", False))
        p_self = 0.0 if stage_c else sample.get("self_probability", 0.0)
        prefix, z = self._question(sample["question_ids"]), None
        expanded, routes, halts, targets = set(), [], [], []
        gates = None
        for r in range(expansion.max_rounds):
            remaining = [j for j in evidence if j not in expanded]
            last = r + 1 == expansion.max_rounds
            # 收齐证据或到达决策上限时，Stage C 只读停机头，省去路由注意力切片。
            halt_only = stage_c and not single and (last or (not remaining and not label_free_gate))
            prefix, z, scores, halt = self._decision(
                decision, expanded, prefix, z, use_latent=not single, halt_only=halt_only
            )
            if remaining and not label_free_gate and not halt_only:
                routes.append(
                    routing_kl(
                        scores, remaining, sample.get("loo_scores"), objective.loo_temperature
                    )
                )
            if single:
                route = routes[0] if routes else scores.new_zeros(())
                if metrics is not None:
                    metrics["route_loss"] = route.detach()
                return objective.route_weight * route
            halts.append(halt)
            targets.append(not remaining)
            terminal = (
                (not remaining)
                if not label_free_gate
                else bool(halt.detach().sigmoid() >= expansion.halt_threshold)
            )
            if last or terminal:
                break
            if self_expand or (p_self and random.random() < p_self):
                added = self._select(decision, expanded, scores)
            else:
                added = [j for j in remaining if self._permitted(decision, expanded, j)][:1]
            if not added:
                break
            if use_pool and (
                r + 2 == expansion.max_rounds or (not label_free_gate and len(remaining) == 1)
            ):
                # 软池只影响本轮答案。下一硬态只监督停机，不能把候选池当成已读证据。
                pool = self._candidate_pool(scores, set(range(n)) - expanded, remaining, label_free_gate)
                log_g = ((scores[pool] / self.gate_temperature).softmax(0) + 1e-8).log()
                if probe_writer:
                    edges["gate"] = (log_g, log_g.detach().requires_grad_())
                    log_g = edges["gate"][1]
                gates = dict(zip(pool, log_g, strict=True))
                if supervised_halt:
                    hard = expanded.union(added)
                    _, _, _, next_halt = self._decision(decision, hard, prefix, z, halt_only=True)
                    halts.append(next_halt)
                    targets.append(hard.issuperset(evidence))
                break
            # 硬展开只读实际选中的块。漏选时继续决策，末轮用更新后的前缀作答。
            expanded.update(added)
        answer_blocks = expanded.union(gates) if gates else expanded
        answer_memory = decision
        if stop_route and len(answer_blocks) < n:
            # 重用同一份 M5 dropout，使 C-2 与 full 的前向值及后续随机流一致。
            after_decision = capture_rng(self.device) if replay else None
            try:
                if replay:
                    restore_rng(before_prefill, self.device)
                answer_memory = self.prefill_memory(sample["chunks"], system, coarse)
            finally:
                if replay:
                    restore_rng(after_decision, self.device)
            answer_memory.expanded_kv = decision.expanded_kv
        if probe_writer:
            # 只拆开进入答案的边，保留先前轮次经 latent 到门控/路由/停机的原图。
            edges["latent"] = (prefix, prefix.detach().requires_grad_())
            prefix = edges["latent"][1]
        answer = self._answer(answer_memory, answer_blocks, prefix, sample["answer_ids"], gates)
        if stage_c:
            answer = answer / len(sample["answer_ids"])
        route = torch.stack(routes).mean() if routes else answer.new_zeros(())
        halt = (
            halting_loss(torch.stack(halts), targets, objective.halt_pos_weight)
            if supervised_halt
            else answer.new_zeros(())
        )
        if probe_writer:
            return answer, route, halt, edges
        if metrics is not None:
            metrics["ans_loss"] = answer.detach()
            if routes:
                metrics["route_loss"] = route.detach()
            if supervised_halt:
                metrics["halt_loss"] = halt.detach()
        if not stage_c:
            return stage_b_loss(answer, route, halt, objective)
        loss = stage_c_loss("qa_collab", answer, route, halt, objective)
        if split_writer_loss:
            # GradCache 用完整损失选块，另算答案与停机的联合梯度，避免 BF16 分项相减。
            return loss, (answer + objective.halt_weight * halt if routes else None)
        no_route_kl = control == "no_route_kl" and bool(routes)
        if (route_only or (label_free_gate and supervised_halt) or no_route_kl) and (
            coarse is not None and torch.is_grad_enabled() and coarse.requires_grad
        ):
            # 直接反传时保留读端的完整监督，仅消除指定损失项在粗表示边界处的梯度。
            if no_route_kl:
                excluded = objective.route_weight * route
            else:
                excluded = objective.halt_weight * halt + (answer if route_only else 0)
            (grad,) = torch.autograd.grad(excluded, coarse, retain_graph=True, allow_unused=True)
            if grad is not None:
                loss = loss - ((coarse - coarse.detach()) * grad.detach()).sum()
        return loss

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
        if self.config.training.online_gain:
            return online_qa_loss(self, sample, coarse, memory, metrics)
        return self._collaborate(sample, coarse, metrics=metrics, memory=memory)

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
                if self.config.training.online_gain:
                    return online_qa_loss(self, sample, coarse, memory, metrics)
                return self._collaborate(sample, coarse, True, metrics, memory)
            if kind != "zero_expand_reg":
                raise ValueError(f"unexpected Stage C microbatch {kind!r}")
            if memory is None:
                memory = self.prefill_memory(sample["chunks"], sample.get("system_ids", ()), coarse)
            else:
                memory = replace(memory, expanded_kv=OrderedDict(memory.expanded_kv))
            answer = self._answer(
                memory, set(), self._question(sample["question_ids"]), sample["answer_ids"]
            )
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
        if memory is None:
            memory = self.prefill_memory(
                sample["chunks"], sample.get("system_ids", ()), coarse, explicit=True
            )
        else:
            memory = replace(memory, expanded_kv=OrderedDict(memory.expanded_kv))
        prefix = self._question(sample["question_ids"])
        expanded, logits, labels = set(), [], []
        scripted = sample.get("actions")
        max_rounds = self.config.model.expansion.max_rounds
        if scripted is not None and (not scripted or len(scripted) > max_rounds):
            raise ValueError("explicit trajectory must fit the round budget")
        for r in range(max_rounds):
            remaining = [
                j for j in sample.get("evidence", ()) if self._permitted(memory, expanded, j)
            ]
            if scripted is not None:
                text = scripted[r]
            elif remaining and r + 1 < max_rounds:
                text = f"<expand>{remaining[0] + 1}</expand>"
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
