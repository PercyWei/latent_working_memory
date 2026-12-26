"""共享 Qwen3 上的分块写入、记忆预填、紧凑读取和逐轮决策。"""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from itertools import chain
import math

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from transformers import Qwen3ForCausalLM

from latent_working_memory.runtime import initialize_device

from .adapters import AdapterBackbone
from .attention import (
    UnitKV,
    contextualized_encode,
    forward_decoder_layers,
    prefill_units,
    prefill_units_with_context,
    prepare_context_kv,
    suffix_forward,
)
from .chunking import Chunk
from .config import ExperimentConfig
from .generation import GenerationMixin
from .memory import BLOCK_PREFILL_STAGE_ERROR, ActivationBudget, ContextMemory, MemoryView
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
from .training import objectives, schedule
from .training.samples import ntp_layout


def _attention_implementation(compute, device):
    if device.type == "cuda" and compute.dtype != "bfloat16":
        raise ValueError("CUDA execution requires compute.dtype=bfloat16")
    if device.type != "cuda" and compute.attention_implementation == "flash_attention_2":
        return "sdpa"
    return compute.attention_implementation


class MemoryCoupledLatentLoopModel(AdapterBackbone, GenerationMixin):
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
                    self.router_layers, base.num_attention_heads, expansion.latent_readout,
                    aggregation=expansion.router_aggregation,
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
                stage0_phase = schedule.stage0_phase(training, 0)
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
        if not self.training or not torch.is_grad_enabled():
            return None
        if self.config.stage == "stage_a":
            # 单次阅读共享预算，粗块和原文预填各取至多一半剩余量，给作答留出空间。
            limit = 112_000
        elif self.config.training.continuous_gain:
            limit = 40_000 if self.config.stage == "stage_c" else 80_000
        else:
            return None
        return ActivationBudget(len(self.decoder.layers), limit)

    @staticmethod
    def _checkpoint_keep_layers(total_tokens: int, budget, units=(), reserve_half=False) -> int:
        if budget is None or not torch.is_grad_enabled():
            return 0
        return budget.take(total_tokens, units, reserve_half)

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
            raise ValueError(BLOCK_PREFILL_STAGE_ERROR)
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

    def _loop_prefill_mode(self) -> str:
        return self.config.model.fine_prefill_loop or "independent"

    def _answer_prefill_mode(self) -> str:
        return self.config.model.fine_prefill_answer or "independent"

    def _chunk_view_positions(self, memory, expanded_set) -> dict[int, int]:
        """原文块占据最终视图中的位置，未展开的粗块只贡献位置间隔。"""
        pos = sum(u[0][0].size(2) for u in memory.system_kv)
        starts = {}
        for j, tokens in enumerate(memory.token_ids):
            if j in expanded_set:
                starts[j] = pos
                pos += len(tokens) + 2 * int(self.m4.wrap_fine)
            else:
                pos += memory.coarse_kv[j][0][0].size(2)
        return starts

    @staticmethod
    def _s_chain_lcp(memory, target: tuple[int, ...], require_grad: bool) -> int:
        if memory.expanded_mode != "s_chain" or (require_grad and not memory.expanded_with_grad):
            return 0
        k = 0
        for old, new in zip(memory.expanded_chain, target):
            if old != new or new not in memory.expanded_kv:
                break
            k += 1
        return k

    def _plan_expanded(self, memory, indices, mode, need_grad):
        """保留可复用的 KV，返回本次必须计算的块。链中任一块改变都会使右侧失效。"""
        if any(j < 0 or j >= len(memory.token_ids) for j in indices):
            raise ValueError("expanded chunk index out of range")
        if mode == "s_chain":
            target = tuple(sorted(set(indices)))
            k = self._s_chain_lcp(memory, target, need_grad)
            memory.expanded_chain = target[:k]
            for j in memory.expanded_kv.keys() - memory.expanded_chain:
                del memory.expanded_kv[j]
            missing = target[k:]
        else:
            if memory.expanded_mode not in (None, mode) or (need_grad and not memory.expanded_with_grad):
                memory.clear_expanded()
            missing = [j for j in indices if j not in memory.expanded_kv]
        memory.expanded_mode = mode
        return missing

    def _prefill_fine_batch(self, batch, mode, budget=None):
        """单条训练和批量推理共用分段布局。batch 的每项包含一条记忆及其待预填块。"""
        raw = self._fine_units([m.token_ids[j] for m, indices in batch for j in indices])
        drop = self.m4.fine_drop_prefix
        use_ckpt = self.config.compute.checkpoint_decoder and torch.is_grad_enabled()
        if mode == "independent":
            caches = prefill_units(
                self.decoder, raw, [drop] * len(raw),
                use_checkpoint=use_ckpt,
                step_context=partial(self._adapter_scope, "decoder"),
                checkpoint_keep_layers=(
                    self._checkpoint_keep_layers(len(raw) * max(map(len, raw)), budget, reserve_half=True)
                    if use_ckpt else 0
                ),
            )
        else:
            caches = self._prefill_contextual_fine(batch, raw, mode, use_ckpt, budget)
        results = iter(caches)
        for memory, indices in batch:
            memory.expanded_kv.update((j, next(results)) for j in indices)
            if mode == "s_chain":
                memory.expanded_chain += indices
            # 需要梯度时，规划阶段已经丢弃了所有无梯度缓存。
            memory.expanded_with_grad = torch.is_grad_enabled()

    def _prefill_contextual_fine(self, batch, raw, mode, use_ckpt, budget):
        fixed, fixed_positions, systems = [], [], {}

        def append_fixed(unit, pos):
            start = len(fixed_positions)
            fixed.append(unit)
            fixed_positions.extend(range(pos, pos + unit[0][0].size(2)))
            return torch.arange(start, len(fixed_positions))

        # 固定列排在整批新 token 之前。共享文档的系统提示仅存一次。
        contexts = []
        for memory, indices in batch:
            history, sys_len = [], 0
            for unit in memory.system_kv:
                if id(unit) not in systems:
                    systems[id(unit)] = append_fixed(unit, sys_len)
                history.append(systems[id(unit)])
                sys_len += unit[0][0].size(2)
            if mode == "s_chain":
                prefix = memory.expanded_chain
                starts = self._chunk_view_positions(memory, set(prefix + indices))
                for j in prefix:
                    history.append(append_fixed(memory.expanded_kv[j], starts[j]))
            else:
                starts = dict.fromkeys(indices, sys_len)
            contexts.append((history, starts))

        positions, q_lengths, key_rows = [], [], []
        drop = self.m4.fine_drop_prefix
        inputs = iter(raw)
        for (_, indices), (history, starts) in zip(batch, contexts, strict=True):
            for j in indices:
                length = len(next(inputs))
                start = len(fixed_positions) + len(positions)
                row = torch.arange(start, start + length)
                positions.extend(range(starts[j] - drop, starts[j] + length - drop))
                if drop:
                    # 临时 sink 仅在本块可见，既不读前文，也不进入后续块的历史。
                    q_lengths.append(drop)
                    key_rows.append(row[:drop])
                q_lengths.append(length - drop)
                key_rows.append(torch.cat([*history, row]) if history else row)
                if mode == "s_chain":
                    history.append(row[drop:])
        return prefill_units_with_context(
            self.decoder, raw, positions, key_rows, q_lengths, [drop] * len(raw),
            fixed_units=fixed, fixed_positions=fixed_positions,
            use_checkpoint=use_ckpt, step_context=partial(self._adapter_scope, "decoder"),
            checkpoint_keep_layers=(
                self._checkpoint_keep_layers(len(positions), budget, fixed, reserve_half=True) if use_ckpt else 0
            ),
        )

    def _prefill_expanded(self, memory, indices, mode=None, *, detach_fine=False):
        self._activate("decoder")
        mode = mode or self._answer_prefill_mode()
        need_grad = torch.is_grad_enabled() and not detach_fine
        missing = self._plan_expanded(memory, indices, mode, need_grad)
        if not missing:
            return
        with torch.no_grad() if detach_fine and torch.is_grad_enabled() else nullcontext():
            self._prefill_fine_batch([(memory, missing)], mode, memory.activation_budget)

    def _view(self, memory, expanded, gates=None, mode=None, *, detach_fine=False):
        """图内 KV 仅在当前样本复用；推理按访问顺序保留展开块。"""
        mode = mode or self._answer_prefill_mode()
        self._prefill_expanded(memory, sorted(expanded), mode=mode, detach_fine=detach_fine)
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
        cap = self.config.compute.max_cached_expanded
        if mode == "s_chain":
            for j in memory.expanded_chain[cap:]:
                del memory.expanded_kv[j]
            memory.expanded_chain = memory.expanded_chain[:cap]
        else:
            while len(memory.expanded_kv) > cap:
                memory.expanded_kv.popitem(last=False)
        return MemoryView(units, remaining, columns, torch.cat(biases) if gates else None)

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

    def _decision(
        self, memory, expanded, prefix, previous, use_latent=True, halt_only=False, mode=None, *, detach_fine=False,
    ):
        if not self._has_latent_controller:
            raise RuntimeError("_decision requires a latent controller")
        if use_latent:
            prefix = self._latent_prefix(prefix, previous)
        z, scores, _ = self._decision_states(
            memory, expanded, prefix, len(prefix), use_latent, halt_only, mode=mode, detach_fine=detach_fine,
        )
        return prefix, z, scores, self.m9(z)[0]

    def _decision_states(self, memory, expanded, suffix, end, use_latent, halt_only, mode=None, *, detach_fine=False):
        """end 是决策前缀长度。在线训练后接答案时，路由行和跨轮状态仍在此前缀内。"""
        expansion = self.config.model.expansion
        k = expansion.num_latent_tokens
        view = self._view(memory, expanded, mode=mode or self._loop_prefill_mode(), detach_fine=detach_fine)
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
            router_logits=isinstance(self.m8, InnerAttentionRouter) and self.m8.aggregation == "logsumexp",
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

    def _teacher_step(self, memory, expanded, candidates, scores=None):
        """每轮只选一个合法证据块，Oracle-Greedy 同分时沿用证据顺序。"""
        permitted = [j for j in candidates if self._permitted(memory, expanded, j)]
        if not permitted:
            return ()
        if getattr(self.config.training.objective, "router_teacher_order", "evidence") == "oracle_greedy":
            if scores is None:
                raise ValueError("oracle_greedy requires router scores")
            score_values = scores.detach().float()
            best = max(permitted, key=lambda j: score_values[j].item())
            return (best,)
        return (permitted[0],)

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
        if expansion.router_rel_threshold is not None:
            selected = set()
            top1_prob = None
            for j, prob in zip(order.tolist(), probs.tolist(), strict=True):
                if not self._permitted(memory, expanded | selected, j):
                    continue
                if top1_prob is None:
                    top1_prob = prob
                elif prob < expansion.router_rel_threshold * top1_prob:
                    break
                selected.add(j)
                if len(selected) >= round_cap:
                    break
            return tuple(sorted(selected))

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

    def _answer_predictions(self, memory, expanded, prefix, targets, gates=None, mode=None, *, detach_fine=False):
        view = self._view(memory, expanded, gates, mode=mode, detach_fine=detach_fine)
        logits = self._predict(view, prefix, targets, memory.activation_budget)
        return logits, self._ids(targets)

    def _native_hidden(self, sample, use_ckpt):
        self._activate("decoder")
        targets = sample["answer_ids"]
        prompt = (*sample.get("system_ids", ()), *sample["question_ids"])
        if not prompt or not len(targets):
            raise ValueError("native supervision requires nonempty prompt and answer")
        ids = self._ids((*prompt, *targets[:-1]))
        if use_ckpt and len(ids) > 512:
            h = forward_decoder_layers(
                self.decoder, self._embed(ids)[None], use_checkpoint=True,
                step_context=partial(self._adapter_scope, "decoder"),
                checkpoint_keep_layers=self._checkpoint_keep_layers(len(ids), self._activation_budget()),
            )
        else:
            h = self.decoder(input_ids=ids[None], use_cache=False).last_hidden_state
        return h[0, -len(targets) :], self._ids(targets)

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

    def _stage0_hidden(self, sample, coarse):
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
        return h, target

    def _training_memory(self, sample, coarse, memory, explicit=False, skip_chunks=()):
        """复用预填结果时仅复制展开缓存，避免不同监督轨迹互相改写 LRU 顺序。"""
        if memory is not None:
            return replace(memory, expanded_kv=memory.expanded_kv.copy())
        return self.prefill_memory(
            sample["chunks"], sample.get("system_ids", ()), coarse,
            explicit=explicit, skip_chunks=skip_chunks,
        )

    # 直接绑定阶段目标，训练引擎和梯度诊断沿用同一组前向入口。
    forward_stage0 = objectives.stage0_loss
    forward_stage_a = objectives.stage_a_loss
    forward_stage_b = objectives.stage_b_loss
    forward_stage_c = objectives.stage_c_loss
    forward_stage_b_explicit = objectives.stage_b_explicit_loss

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
