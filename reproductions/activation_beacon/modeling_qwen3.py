"""Qwen3 的原生投影与归一化，配合 Activation Beacon 的分窗和旋转前 KV。"""

import torch
from torch import nn
import torch.nn.functional as F
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    eager_attention_forward,
    rotate_half,
)

from .source.activation_beacon.src.modeling_beacon import Memory, cat_tensor, slice_tensor
from .source.activation_beacon.src.modeling_utils import ModelOutput, get_shifted_labels


class BeaconQwen3Config(Qwen3Config):
    model_type = "qwen3"

    def __init__(
        self,
        beacon_window=2048,
        beacon_stride=2048,
        beacon_attn="full-coverage",
        beacon_ratio=(2, 4, 8, 16, 32),
        beacon_ratio_mix="step-random",
        beacon_param=("q", "k", "v"),
        beacon_embed_init="eos",
        beacon_sink_size=0,
        beacon_attend_prev=True,
        beacon_pos="interleave",
        beacon_parallel_window=1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.beacon_window = beacon_window
        self.beacon_stride = beacon_stride
        self.beacon_attn = beacon_attn
        self.beacon_ratio = list(beacon_ratio)
        self.beacon_ratio_mix = beacon_ratio_mix
        self.beacon_param = list(beacon_param)
        self.beacon_embed_init = beacon_embed_init
        self.beacon_sink_size = beacon_sink_size
        self.beacon_attend_prev = beacon_attend_prev
        self.beacon_pos = beacon_pos
        self.beacon_parallel_window = beacon_parallel_window


class Qwen3Memory(Memory):
    """沿用上游分窗协议，训练按窗保存可求导的 KV，评估沿用单张量缓存。"""

    def reset(self):
        super().reset()
        self.beacon_token_id = int(self.config.vocab_size)
        self._beacon_key_chunks = [[] for _ in range(self.config.num_hidden_layers)]
        self._beacon_value_chunks = [[] for _ in range(self.config.num_hidden_layers)]
        self._all_mask_ones = True
        self._window_has_pad = None
        self._step_beacon_positions = None
        self._window_beacon_positions = []
        self._window_raw_len = 0
        self._full_window_extract_indices = None
        self._step_kv_extract_indices = None

    def __copy__(self):
        # _fork_memory 负责复制上游容器。分支间只共享已写入的只读张量。
        state = type(self).__new__(type(self))
        state.__dict__ = self.__dict__.copy()
        state._beacon_key_chunks = [list(chunks) for chunks in self._beacon_key_chunks]
        state._beacon_value_chunks = [list(chunks) for chunks in self._beacon_value_chunks]
        state._window_beacon_positions = self._window_beacon_positions.copy()
        if self._window_has_pad is not None:
            state._window_has_pad = self._window_has_pad.copy()
        return state

    def get_memory_size(self):
        sink, beacon, raw = super().get_memory_size()
        if self._beacon_key_chunks[0]:
            beacon = sum(t.shape[self.k_seq_dim] for t in self._beacon_key_chunks[0])
        return sink, beacon, raw

    def prepare(self, input_ids, attention_mask, labels, skip_first=None, skip_last=None):
        self._device = input_ids.device
        self.all_input_ids = cat_tensor([self.all_input_ids, input_ids], dim=1)
        window = self.config.beacon_window
        self._window_has_pad = None
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        else:
            attention_mask = attention_mask.to(self._device)
            if (
                self.all_attention_mask is None
                and self.config._attn_implementation == "flash_attention_2"
                and window == self.config.beacon_stride
            ):
                # 一次取回每窗的 padding 标记，避免 FA2 逐窗同步。
                pad = -attention_mask.shape[1] % window
                padded = F.pad(attention_mask, (0, pad), value=1) if pad else attention_mask
                padded = padded.view(input_ids.shape[0], -1, window)
                self._window_has_pad = (padded == 0).any(dim=(0, 2)).tolist()
                self._all_mask_ones = not any(self._window_has_pad)
            else:
                self._all_mask_ones = False
        self.all_attention_mask = cat_tensor([self.all_attention_mask, attention_mask], dim=1)
        if labels is not None:
            labels = labels.to(self._device)
            labels = torch.cat([labels[:, 1:], labels.new_full((labels.shape[0], 1), -100)], dim=1)
            self.all_labels = cat_tensor([self.all_labels, labels], dim=1)
            assert self.all_input_ids.shape[1] == self.all_labels.shape[1]

        if skip_first is not None:
            assert self.config.beacon_parallel_window == 1
            assert window == self.config.beacon_stride
            assert self.config.beacon_sink_size == 0
        if skip_last is not None:
            skip_first = skip_first if skip_first is not None else 0
            assert (skip_last - skip_first) % window == 0
            assert self.config.beacon_sink_size == 0
        self.beacon_skip_first = skip_first
        self.beacon_skip_last = skip_last

    def _insert_beacons(self, input_ids, attention_mask, labels, beacon_size, compression_ratio):
        batch_size, input_len = input_ids.shape
        device = input_ids.device
        positions = None
        if self.config.beacon_pos == "interleave":
            if self._is_full_window:
                self._window_beacon_positions = []
                self._window_raw_len = 0
            rem = self._interleave_remainder
            if beacon_size > 0:
                total_len = input_len + beacon_size
                raw_pos = torch.arange(input_len, device=device)
                raw_idx = raw_pos + (raw_pos + rem) // compression_ratio
                positions = torch.arange(
                    compression_ratio - rem, total_len, compression_ratio + 1, device=device,
                )
                shape = (batch_size, total_len)
                ids_with_beacons = input_ids.new_full(shape, self.beacon_token_id)
                input_ids = ids_with_beacons.index_copy_(1, raw_idx, input_ids)
                attention_mask = attention_mask.new_ones(shape).index_copy_(
                    1, raw_idx, attention_mask,
                )
                if labels is not None:
                    labels = labels.new_full(shape, -100).index_copy_(1, raw_idx, labels)
                self._window_beacon_positions.append(
                    positions + self._window_raw_len if self._window_raw_len else positions
                )
            # 流式输入中即使本段没有 Beacon，也占用当前窗口的 KV 位置。
            self._window_raw_len += input_ids.shape[1]
            if compression_ratio > 0:
                self._interleave_remainder = (input_len + rem) % compression_ratio
        elif beacon_size > 0:
            positions = torch.arange(input_len, input_len + beacon_size, device=device)
            shape = (batch_size, beacon_size)
            beacons = input_ids.new_full(shape, self.beacon_token_id)
            input_ids = torch.cat((input_ids, beacons), dim=1)
            attention_mask = torch.cat((attention_mask, attention_mask.new_ones(shape)), dim=1)
            if labels is not None:
                labels = torch.cat((labels, labels.new_full(shape, -100)), dim=1)

        self._step_beacon_positions = positions
        indices = torch.zeros(input_ids.shape[1], dtype=torch.long, device=device)
        if positions is not None:
            indices.index_fill_(0, positions, 1)
        if not self._is_full_window:
            indices = torch.cat((self._beacon_indices, indices))
        self._beacon_indices = indices
        return input_ids, attention_mask, labels

    def _past_key_values(self, beacon_size, ignore_memory):
        if ignore_memory:
            return [(None, None, beacon_size, self._beacon_indices)] * self.config.num_hidden_layers

        past = []
        for i in range(self.config.num_hidden_layers):
            sink_k, sink_v = self.sink_activations[i]
            raw_k, raw_v = self.raw_activations[i]
            if self.training:
                # checkpoint 重算时必须看到前向当时的历史，不能引用继续追加的列表。
                keys = (sink_k, *self._beacon_key_chunks[i], raw_k)
                values = (sink_v, *self._beacon_value_chunks[i], raw_v)
            else:
                beacon_k, beacon_v = self.beacon_activations[i]
                keys = (sink_k, beacon_k, raw_k)
                values = (sink_v, beacon_v, raw_v)
            if self.training and self.config.beacon_parallel_window == 1:
                key = tuple(t for t in keys if t is not None) or None
                value = tuple(t for t in values if t is not None) or None
            else:
                # 上游并窗逻辑直接读取历史张量的 shape。
                key = cat_tensor(keys, dim=self.k_seq_dim)
                value = cat_tensor(values, dim=self.v_seq_dim)
            past.append((key, value, beacon_size, self._beacon_indices))
        return past

    def _step(self, ignore_memory=False):
        config = self.config
        window, stride = config.beacon_window, config.beacon_stride
        start_idx = self._start_idx
        end_idx = min(start_idx + window, self.all_sequence_length)
        is_full_window = end_idx == start_idx + window
        skip_prefix = self._step_idx == 0 and self.beacon_skip_first is not None
        next_start_idx = start_idx
        raw_size_to_cache = -1
        beacon_size = 0
        compression_ratio = -1
        if self.training and end_idx == self.all_sequence_length:
            # 训练末窗即使恰好填满，也不再插入 Beacon。
            is_full_window = False
        elif skip_prefix:
            end_idx = start_idx + self.beacon_skip_first
            assert end_idx < self.all_sequence_length
            next_start_idx = end_idx
            is_full_window = True
        elif self.beacon_skip_last is not None and start_idx >= self.beacon_skip_last:
            next_start_idx = end_idx
            is_full_window = False
        else:
            if config.beacon_pos == "interleave":
                # _is_full_window 表示上一步是否填满，本窗各段共用同一倍率。
                if self._is_full_window:
                    self._interleave_compression_ratio = self.set_compression_ratio(
                        start_idx, end_idx,
                    )
                compression_ratio = self._interleave_compression_ratio
                size = end_idx - self._end_idx + self._interleave_remainder
                beacon_size = size // compression_ratio if compression_ratio > 0 else -1
            elif is_full_window:
                compression_ratio = self.set_compression_ratio(start_idx, end_idx)
                beacon_size = stride // compression_ratio if compression_ratio > 0 else -1
            else:
                compression_ratio = 0
            if is_full_window:
                next_start_idx = start_idx + stride
                raw_size_to_cache = end_idx - next_start_idx

        span = slice(self._end_idx, end_idx)
        input_ids, attention_mask, labels = self._insert_beacons(
            self.all_input_ids[:, span], self.all_attention_mask[:, span],
            self.all_labels[:, span] if self.all_labels is not None else None,
            beacon_size, compression_ratio,
        )
        if self.training and self._step_idx == 0 and labels is not None and not (
            config.beacon_pos == "interleave" and config.beacon_attn == "full-coverage"
        ):
            labels[:] = -100

        self._full_window_extract_indices = None
        if is_full_window and beacon_size == -1:
            self._beacon_indices[:stride] = -1
            self._full_window_extract_indices = torch.arange(stride, device=self._device)
        elif is_full_window and beacon_size > 0:
            if config.beacon_pos == "append":
                self._full_window_extract_indices = self._step_beacon_positions
            else:
                parts = self._window_beacon_positions
                self._full_window_extract_indices = torch.cat(parts) if len(parts) > 1 else parts[0]
        if ignore_memory:
            # Memory.step 合并并行子窗及其副本后，局部下标不再适用。
            self._step_beacon_positions = self._full_window_extract_indices = None

        self._step_kv_extract_indices = None
        if (
            is_full_window and beacon_size != 0 and raw_size_to_cache == 0
            and self.beacon_skip_first is None and config.beacon_parallel_window == 1
            and self.raw_activations[0][0] is None
            and not (config.beacon_sink_size > 0 and self.sink_activations[0][0] is None)
        ):
            self._step_kv_extract_indices = (
                self._step_beacon_positions if beacon_size > 0 else self._full_window_extract_indices
            )

        past = self._past_key_values(beacon_size, ignore_memory)
        first_key = past[0][0]
        if isinstance(first_key, tuple):
            mem_size = sum(t.shape[self.k_seq_dim] for t in first_key)
        else:
            mem_size = first_key.shape[self.k_seq_dim] if first_key is not None else 0
        batch_size, input_length = input_ids.shape
        position_ids = torch.arange(mem_size + input_length, device=self._device)
        position_ids = position_ids.repeat(batch_size, 1)
        if config._attn_implementation == "flash_attention_2":
            assert config.beacon_attn == "full-coverage"
            if self._all_mask_ones:
                attention_mask = None
            elif (
                self._window_has_pad is not None and not skip_prefix
                and self._end_idx == start_idx and start_idx % window == 0
            ):
                if not self._window_has_pad[start_idx // window]:
                    attention_mask = None
            elif not (attention_mask == 0).any():
                attention_mask = None
        elif (
            config._attn_implementation == "sdpa" and config.beacon_pos == "append"
            and beacon_size <= 0 and (input_length == 1 or mem_size == 0)
        ):
            attention_mask = None
        if attention_mask is not None:
            if mem_size:
                prefix = attention_mask.new_ones(batch_size, mem_size)
                attention_mask = torch.cat((prefix, attention_mask), dim=1)
            if config._attn_implementation != "flash_attention_2":
                attention_mask, position_ids = self._make_4d_attention_mask_and_position_ids(
                    attention_mask, position_ids, mem_size, beacon_size, compression_ratio,
                )

        self._is_full_window = is_full_window
        self._raw_size_to_cache = raw_size_to_cache
        self._all_beacon_sizes.append(beacon_size)
        self._start_idx = next_start_idx
        self._end_idx = end_idx
        self._step_idx += 1
        return input_ids, attention_mask, position_ids, past, labels

    def update_memory(self, past_key_values, *, pre_extracted=False):
        if self.beacon_skip_first is not None and self.sink_activations[0][0] is None:
            for i, (key, value, _, _) in enumerate(past_key_values):
                assert key.shape[self.k_seq_dim] == self.beacon_skip_first
                assert value.shape[self.v_seq_dim] == self.beacon_skip_first
                self.sink_activations[i] = (key, value)
            return

        extract_indices = self._full_window_extract_indices
        if self._is_full_window and not pre_extracted:
            _, _, beacon_size, indices = past_key_values[0]
            if extract_indices is None:
                extract_indices = ((indices == 1) | (indices == -1)).nonzero(as_tuple=True)[0]
            elif self.config.beacon_pos == "append" and beacon_size > 0:
                # 追加位置相对本步输入，拼回流式前缀或重叠区后要加上旧 KV 长度。
                previous = self.raw_activations[0][0]
                if previous is not None:
                    extract_indices = extract_indices + previous.shape[self.k_seq_dim]

        for i, (key, value, _, _) in enumerate(past_key_values):
            raw_k = raw_v = None
            if not pre_extracted:
                sink = self.config.beacon_sink_size
                if (
                    sink > 0 and self.beacon_activations[i][0] is None
                    and not self._beacon_key_chunks[i]
                ):
                    self.sink_activations[i] = (
                        slice_tensor(key, end=sink, dim=self.k_seq_dim).clone(),
                        slice_tensor(value, end=sink, dim=self.v_seq_dim).clone(),
                    )

                previous_k, previous_v = self.raw_activations[i]
                if previous_k is not None:
                    key = torch.cat((previous_k, key), dim=self.k_seq_dim)
                    value = torch.cat((previous_v, value), dim=self.v_seq_dim)
                if not self._is_full_window:
                    assert self._raw_size_to_cache == -1
                    self.raw_activations[i] = (key, value)
                    continue
                if self._raw_size_to_cache > 0:
                    # 仅 append 允许重叠，原始 token 连续排列在 Beacon 之前。
                    start = self.config.beacon_stride
                    raw_k = key.narrow(self.k_seq_dim, start, self._raw_size_to_cache).clone()
                    raw_v = value.narrow(self.v_seq_dim, start, self._raw_size_to_cache).clone()
                key = key.index_select(self.k_seq_dim, extract_indices)
                value = value.index_select(self.v_seq_dim, extract_indices)

            self.raw_activations[i] = (raw_k, raw_v)
            if self.training:
                self._beacon_key_chunks[i].append(key)
                self._beacon_value_chunks[i].append(value)
            else:
                beacon_k, beacon_v = self.beacon_activations[i]
                self.beacon_activations[i] = (
                    cat_tensor([beacon_k, key], dim=self.k_seq_dim),
                    cat_tensor([beacon_v, value], dim=self.v_seq_dim),
                )


class Qwen3BeaconRotaryEmbedding(Qwen3RotaryEmbedding):
    """HF 按当前 KV 的位置以 FP32 计算角度，每窗所有层共用，Q 只取末段。"""

    def forward(self, hidden_states, position_ids):
        cos, sin = super().forward(hidden_states, position_ids)
        k_cos, k_sin = cos.unsqueeze(1), sin.unsqueeze(1)
        q_len = hidden_states.shape[1]
        return k_cos[:, :, -q_len:], k_sin[:, :, -q_len:], k_cos, k_sin


class BeaconQwen3Attention(Qwen3Attention):
    def __init__(self, config, layer_idx):
        # Qwen3Attention 按 config.head_dim 构造 Q/K/V/O 和逐头的 q_norm、k_norm。
        super().__init__(config, layer_idx)
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        for name in config.beacon_param:
            proj = getattr(self, f"{name}_proj")
            beacon = nn.Linear(proj.in_features, proj.out_features, bias=config.attention_bias)
            setattr(self, f"beacon_{name}_proj", beacon)

    @torch.no_grad()
    def _init_beacon_proj(self, missing_keys):
        for name in self.config.beacon_param:
            proj = getattr(self, f"{name}_proj")
            beacon = getattr(self, f"beacon_{name}_proj")
            for field, param in beacon.named_parameters():
                key = f"model.layers.{self.layer_idx}.self_attn.beacon_{name}_proj.{field}"
                if key in missing_keys:
                    param.copy_(getattr(proj, field))

    def qkv_proj_with_beacon(self, hidden_states, positions, replicas):
        qkv = (self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states))
        if positions is not None:
            selected = hidden_states.index_select(1, positions)
            for name, states in zip("qkv", qkv, strict=True):
                if name in self.config.beacon_param:
                    projected = getattr(self, f"beacon_{name}_proj")(selected)
                    states.index_copy_(1, positions, projected)
                    if replicas is not None:
                        states.index_copy_(1, replicas, projected[:, : replicas.numel()])
        return qkv

    def o_proj_with_beacon(self, output, positions, replicas):
        projected = self.o_proj(output)
        if positions is not None and "o" in self.config.beacon_param:
            if replicas is not None:
                positions = torch.cat((positions, replicas))
            selected = self.beacon_o_proj(output.index_select(1, positions))
            projected.index_copy_(1, positions, selected)
        return projected

    def forward(
        self, hidden_states, attention_mask, q_cos, q_sin, k_cos, k_sin,
        past_key, past_value, positions, replicas, return_kv=True, kv_extract_indices=None,
    ):
        bsz, q_len, _ = hidden_states.shape
        q, k, v = self.qkv_proj_with_beacon(hidden_states, positions, replicas)
        q = self.q_norm(q.view(bsz, q_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(bsz, q_len, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        v = v.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        # 在 checkpoint 内提取旋转前的 KV，只让下一窗实际需要的部分离开本层。
        if not return_kv:
            ret_k = ret_v = None
        elif kv_extract_indices is not None:
            ret_k = k.index_select(2, kv_extract_indices)
            ret_v = v.index_select(2, kv_extract_indices)
        else:
            ret_k, ret_v = k, v
        if isinstance(past_key, tuple):
            k = torch.cat((*past_key, k), dim=2)
            v = torch.cat((*past_value, v), dim=2)
        elif past_key is not None:
            k = torch.cat((past_key, k), dim=2)
            v = torch.cat((past_value, v), dim=2)
        q = q * q_cos + rotate_half(q) * q_sin
        k = k * k_cos + rotate_half(k) * k_sin

        # HF 4.57 的 FA2 接口支持 2.8.3 的五项 unpad_input 和右下对齐因果掩码。
        attention = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        output, _ = attention(
            self, q, k, v, attention_mask,
            scaling=self.scaling, dropout=self.attention_dropout if self.training else 0.0,
        )
        output = output.reshape(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj_with_beacon(output, positions, replicas), ret_k, ret_v


class BeaconQwen3DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = BeaconQwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, *attention_args):
        output, key, value = self.self_attn(self.input_layernorm(hidden_states), *attention_args)
        hidden_states = hidden_states + output
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states)), key, value


class BeaconQwen3Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.beacon_embed_tokens = nn.Embedding(1, config.hidden_size)
        self.layers = nn.ModuleList(
            BeaconQwen3DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3BeaconRotaryEmbedding(config)
        self.gradient_checkpointing = False

    def forward(
        self, input_ids, attention_mask=None, position_ids=None, past_key_values=None,
        return_kv=True, beacon_positions=None, kv_extract_indices=None,
    ):
        positions = replicas = None
        if past_key_values is None:
            # 不启用 Beacon 时，按 HF 的普通 Qwen3 前向构造因果掩码。
            hidden = self.embed_tokens(input_ids)
            cache_position = torch.arange(input_ids.shape[1], device=input_ids.device)
            if position_ids is None:
                position_ids = cache_position[None]
            attention_mask = create_causal_mask(
                config=self.config, input_embeds=hidden, attention_mask=attention_mask,
                cache_position=cache_position, past_key_values=None, position_ids=position_ids,
            )
            past_key_values = [(None, None, 0, None)] * len(self.layers)
        else:
            _, _, size, indices = past_key_values[0]
            if size > 0:
                current = indices[-input_ids.shape[1]:]
                positions = beacon_positions
                if positions is None:
                    positions = (current == 1).nonzero().flatten()
                if self.config.beacon_parallel_window > 1:
                    replicas = (current == 2).nonzero().flatten()
                mask = current > 0
                hidden = self.embed_tokens(input_ids.masked_fill(mask, 0))
                hidden = torch.where(mask[:, None], self.beacon_embed_tokens.weight, hidden)
            else:
                hidden = self.embed_tokens(input_ids)

        angles = self.rotary_emb(hidden, position_ids)
        cache = []
        for layer, past in zip(self.layers, past_key_values, strict=True):
            past_k, past_v, size, indices = past
            # 末窗没有新 Beacon，冻结的普通 embedding 不带梯度。显式传入历史 K/V
            # 让非重入 checkpoint 保留从末窗目标回到前面各窗 Beacon 的梯度路径。
            args = (
                hidden, attention_mask, *angles, past_k, past_v, positions, replicas,
                return_kv, kv_extract_indices,
            )
            if self.gradient_checkpointing and self.training:
                hidden, key, value = self._gradient_checkpointing_func(layer, *args)
            else:
                hidden, key, value = layer(*args)
            cache.append((key, value, size, indices))
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), past_key_values=cache)


class BeaconQwen3ForCausalLM(PreTrainedModel, GenerationMixin):
    _CE_CHUNK_SIZE = 1024
    config_class = BeaconQwen3Config
    base_model_prefix = "model"
    _tied_weights_keys = ["lm_head.weight"]
    _no_split_modules = ["BeaconQwen3DecoderLayer"]
    _is_stateful = True
    _supports_flash_attn = True
    _supports_sdpa = True
    supports_gradient_checkpointing = True

    def __init__(self, config):
        super().__init__(config)
        self.model = BeaconQwen3Model(config)
        self.memory = Qwen3Memory(config)
        self._enable_beacon = True
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return_info = kwargs.pop("output_loading_info", False)
        network, info = super().from_pretrained(*args, output_loading_info=True, **kwargs)
        missing = set(info["missing_keys"])
        model = network.model
        if "model.beacon_embed_tokens.weight" in missing:
            config = network.config
            if config.beacon_embed_init not in ("eos", "bos"):
                raise ValueError("beacon_embed_init must be eos or bos")
            token = getattr(config, f"{config.beacon_embed_init}_token_id")
            if isinstance(token, list):
                token = token[0]
            if token is None:
                raise ValueError(f"missing {config.beacon_embed_init}_token_id")
            with torch.no_grad():
                model.beacon_embed_tokens.weight[0].copy_(model.embed_tokens.weight[token])
        for layer in model.layers:
            layer.self_attn._init_beacon_proj(missing)
        return (network, info) if return_info else network

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        options = {"use_reentrant": False, **(gradient_checkpointing_kwargs or {})}
        super().gradient_checkpointing_enable(options)

    def _token_losses(self, hidden, labels):
        return F.cross_entropy(self.lm_head(hidden).float(), labels, reduction="none")

    def _native_forward(
        self, input_ids, attention_mask=None, position_ids=None, past_key_values=None,
        labels=None, logits_to_keep=0, return_kv=True,
        beacon_positions=None, kv_extract_indices=None,
    ):
        """单窗前向。Memory 在分窗、插入 Beacon 之前已将标签左移一位。"""
        outputs = self.model(
            input_ids, attention_mask, position_ids, past_key_values,
            return_kv=return_kv, beacon_positions=beacon_positions,
            kv_extract_indices=kv_extract_indices,
        )
        hidden = outputs.last_hidden_state
        if labels is None:
            if logits_to_keep:
                _, _, size, indices = outputs.past_key_values[0]
                if size > 0:
                    hidden = hidden[:, indices[-hidden.shape[1]:] == 0]
                hidden = hidden[:, -logits_to_keep:]
            return ModelOutput(
                logits=self.lm_head(hidden).float(), past_key_values=outputs.past_key_values,
            )

        valid = labels != -100
        valid_pos = valid.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        selected = hidden.reshape(-1, hidden.shape[-1]).index_select(0, valid_pos)
        valid_labels = labels.reshape(-1).index_select(0, valid_pos)
        if not valid_pos.numel():
            losses = selected.float().sum(-1)
        elif self.model.gradient_checkpointing and self.training:
            # 每块独立重算，将前向和反向的词表 logits 峰值限制在一块内。
            losses = torch.cat([
                self.model._gradient_checkpointing_func(self._token_losses, h_chunk, y_chunk)
                for h_chunk, y_chunk in zip(
                    selected.split(self._CE_CHUNK_SIZE), valid_labels.split(self._CE_CHUNK_SIZE),
                    strict=True,
                )
            ])
        else:
            losses = self._token_losses(selected, valid_labels)
        token_loss = losses.new_zeros(labels.numel()).scatter(0, valid_pos, losses).view_as(labels)
        counts = valid.sum(-1)
        return ModelOutput(
            loss=token_loss.sum() / counts.sum().clamp_min(1),
            batch_loss=token_loss.sum(-1) / counts.clamp_min(1),
            token_loss=token_loss, past_key_values=outputs.past_key_values,
        )

    def _beacon_forward(self, input_ids, attention_mask, labels, logits_to_keep, use_cache=None):
        self.memory.prepare(input_ids, attention_mask, labels)
        total = count = 0
        while not self.memory.finish:
            ids, mask, positions, past, targets = self.memory.step()
            need_kv = not (
                self.training and labels is not None
                and self.memory.finish and use_cache is not True
            )
            extract_idx = self.memory._step_kv_extract_indices if need_kv else None
            outputs = self._native_forward(
                ids, mask, positions, past, targets, logits_to_keep, return_kv=need_kv,
                beacon_positions=self.memory._step_beacon_positions, kv_extract_indices=extract_idx,
            )
            del past
            if need_kv:
                self.memory.update_memory(
                    outputs.past_key_values, pre_extracted=extract_idx is not None,
                )
                if labels is not None and not self.memory.finish:
                    outputs["past_key_values"] = None
            if targets is not None:
                total = total + outputs.token_loss.sum(-1)
                count = count + (targets != -100).sum(-1)

        if labels is not None:
            # 按有效目标数聚合，整批或个别样本没有目标时保持可求导的零损失。
            outputs["loss"] = total.sum() / count.sum().clamp_min(1)
            outputs["batch_loss"] = total / count.clamp_min(1)
        elif not logits_to_keep:
            outputs = self.memory.output(outputs)
        return outputs

    def forward(
        self, input_ids, attention_mask=None, position_ids=None, past_key_values=None,
        labels=None, logits_to_keep=0, use_cache=None, return_dict=True,
    ):
        if self._enable_beacon:
            outputs = self._beacon_forward(
                input_ids, attention_mask, labels, logits_to_keep, use_cache=use_cache,
            )
        else:
            outputs = self._native_forward(
                input_ids, attention_mask, position_ids, past_key_values,
                get_shifted_labels(labels) if labels is not None else None, logits_to_keep,
            )
        if use_cache is False:
            outputs["past_key_values"] = None
        if not return_dict:
            values = (outputs.loss, outputs.logits, outputs.past_key_values)
            return tuple(value for value in values if value is not None)
        return outputs

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, **kwargs,
    ):
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]
            if attention_mask is not None:
                attention_mask = attention_mask[:, -1:]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "logits_to_keep": 1}
