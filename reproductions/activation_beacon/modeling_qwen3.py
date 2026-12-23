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

from .source.activation_beacon.src.modeling_beacon import Memory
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
        past_key, past_value, positions, replicas,
    ):
        bsz, q_len, _ = hidden_states.shape
        q, k, v = self.qkv_proj_with_beacon(hidden_states, positions, replicas)
        q = self.q_norm(q.view(bsz, q_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(bsz, q_len, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        v = v.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        # 只交还新 KV。下个窗口回收普通 token 后，历史 K 需要按新的位置旋转。
        new_k, new_v = k, v
        if past_key is not None:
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
        return self.o_proj_with_beacon(output, positions, replicas), new_k, new_v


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

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None):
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
            args = (hidden, attention_mask, *angles, past_k, past_v, positions, replicas)
            if self.gradient_checkpointing and self.training:
                hidden, key, value = self._gradient_checkpointing_func(layer, *args)
            else:
                hidden, key, value = layer(*args)
            cache.append((key, value, size, indices))
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), past_key_values=cache)


class BeaconQwen3ForCausalLM(PreTrainedModel, GenerationMixin):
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
        self.memory = Memory(config)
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
        labels=None, logits_to_keep=0,
    ):
        """单窗前向。Memory 在分窗、插入 Beacon 之前已将标签左移一位。"""
        outputs = self.model(input_ids, attention_mask, position_ids, past_key_values)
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
        selected = hidden[valid]
        if not selected.shape[0]:
            losses = selected.float().sum(-1)
        elif self.model.gradient_checkpointing and self.training:
            # 预训练时几乎所有位置都有监督，反向重算可避免同时保留所有窗口的大词表 logits。
            losses = self.model._gradient_checkpointing_func(
                self._token_losses, selected, labels[valid],
            )
        else:
            losses = self._token_losses(selected, labels[valid])
        token_loss = losses.new_zeros(labels.shape).masked_scatter(valid, losses)
        counts = valid.sum(-1)
        return ModelOutput(
            loss=token_loss.sum() / counts.sum().clamp_min(1),
            batch_loss=token_loss.sum(-1) / counts.clamp_min(1),
            token_loss=token_loss, past_key_values=outputs.past_key_values,
        )

    def _beacon_forward(self, input_ids, attention_mask, labels, logits_to_keep):
        self.memory.prepare(input_ids, attention_mask, labels)
        total = count = 0
        while not self.memory.finish:
            ids, mask, positions, past, targets = self.memory.step()
            outputs = self._native_forward(ids, mask, positions, past, targets, logits_to_keep)
            self.memory.update_memory(outputs.past_key_values)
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
            outputs = self._beacon_forward(input_ids, attention_mask, labels, logits_to_keep)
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
