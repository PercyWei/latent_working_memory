"""Qwen3 的原生投影和 RoPE，配合 SSA 的分块掩码、选择与解码。"""

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import DynamicCache
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3MLP,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
)
from transformers.utils.generic import can_return_tuple, check_model_inputs

from .source.ssa.attn_candidate import attn_dispatcher
from .source.ssa.generation_utils import GistGenerationMixin
from .source.ssa.gist_utils import Global_data


GIST_TOKENS = ["<gist>", "<Gist>", "<MGist>"]


def add_gist_tokens(tokenizer):
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_special_tokens(
        {"additional_special_tokens": GIST_TOKENS}, replace_additional_special_tokens=False,
    )
    return tokenizer.convert_tokens_to_ids(GIST_TOKENS)


@torch.no_grad()
def ensure_gist_tokens(model, tokenizer):
    """只初始化新加入的 gist 行。再次加载 PT/FT 权重时保留已训练的行。"""
    previous = set(tokenizer.additional_special_tokens)
    ids = add_gist_tokens(tokenizer)
    rows = model.get_input_embeddings().weight.size(0)
    if len(tokenizer) > rows:
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    new_ids = [i for token, i in zip(GIST_TOKENS, ids, strict=True)
               if token not in previous or i >= rows]
    embedding = model.get_input_embeddings().weight
    if new_ids and not embedding.is_meta:
        # Qwen3 为词表预留了空位。用总和扣除三个实际 ID，避免复制整张词表。
        head = model.get_output_embeddings().weight
        for weight in ([embedding] if head is embedding else [embedding, head]):
            total = weight.sum(0, dtype=torch.float32) - weight[ids].sum(0, dtype=torch.float32)
            weight[new_ids] = (total / (weight.size(0) - len(ids))).to(weight.dtype)
    return ids


class GistQwen3Attention(Qwen3Attention):
    def select_forward(
        self, hidden_states, position_embeddings, attention_mask, past_key_values=None,
        cache_position=None, decode=False, checkpoint_groups=False, **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        shape = (*input_shape, -1, self.head_dim)
        query = self.q_norm(self.q_proj(hidden_states).view(shape)).transpose(1, 2)
        key = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
        value = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        cos, sin = position_embeddings
        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        if past_key_values is not None:
            cache_kwargs = {"cos": cos, "sin": sin, "cache_position": cache_position}
            key, value = past_key_values.update(key, value, self.layer_idx, cache_kwargs)

        def attend(q, k, v):
            return attn_dispatcher(
                self, q, k, v, attention_mask, scaling=self.scaling, decode=decode,
                dropout=self.attention_dropout if self.training else 0.0, **kwargs,
            )

        if checkpoint_groups:
            # 组内选择互相独立。按 KV 头重算，避免在单层反向时同时保存
            # 所有查询头的 [后缀长, KV 长] SDPA 掩码。
            groups = zip(
                query.split(self.num_key_value_groups, dim=1), key.split(1, dim=1),
                value.split(1, dim=1), strict=True,
            )
            outputs = [checkpoint(attend, q, k, v, use_reentrant=False)[0] for q, k, v in groups]
            output, weights = torch.cat(outputs, dim=2), None
        else:
            output, weights = attend(query, key, value)
        return self.o_proj(output.reshape(*input_shape, -1).contiguous()), weights


class GistQwen3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = GistQwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, selective=0, **kwargs):
        if self.layer_idx == 0:
            selective = 0
        normalized = self.input_layernorm(hidden_states)
        if selective:
            output, _ = self.self_attn.select_forward(
                normalized, decode=selective == 2,
                checkpoint_groups=self.training and self.gradient_checkpointing, **kwargs,
            )
        else:
            output, _ = self.self_attn(normalized, **kwargs)
        hidden_states = hidden_states + output
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class GistQwen3Model(Qwen3PreTrainedModel):
    _can_record_outputs = {"hidden_states": GistQwen3DecoderLayer, "attentions": GistQwen3Attention}

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            GistQwen3DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    @check_model_inputs()
    def forward(
        self, input_ids=None, attention_mask=None, attention_mask_gist=None, position_ids=None,
        past_key_values=None, inputs_embeds=None, use_cache=None, cache_position=None,
        selective=0, **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch, length, _ = hidden.shape
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        past = past_key_values.get_seq_length() if past_key_values is not None else 0
        if cache_position is None:
            cache_position = torch.arange(past, past + length, device=hidden.device)
        if position_ids is None:
            position_ids = cache_position[None]

        # KV 使用包含 gist 的物理位置。RoPE 只累计原文位置。
        rope_pos = position_ids
        if Global_data.gist_token_id and input_ids is not None:
            if past and length == 1:
                rope_pos = Global_data.last_pos + 1
            else:
                gist_mask = torch.isin(input_ids, input_ids.new_tensor(Global_data.gist_token_id))
                rope_pos = position_ids - gist_mask.cumsum(1)
            Global_data.last_pos = rope_pos[:, -1:]
        positions = self.rotary_emb(hidden, rope_pos)

        # 上游选择分支分别使用因果掩码和叠加 gist 约束的四维加性掩码。
        minimum = torch.finfo(hidden.dtype).min
        keys = torch.arange(past + length, device=hidden.device)
        causal = hidden.new_zeros((batch, 1, length, past + length))
        causal.masked_fill_(keys > cache_position[:, None], minimum)
        if attention_mask is not None:
            causal.masked_fill_(~attention_mask[:, None, None, :].bool(), minimum)
        if selective:
            kwargs["causal_mask"] = causal
        if attention_mask_gist is not None:
            if attention_mask_gist.ndim != 4:
                raise ValueError("attention_mask_gist must be four-dimensional")
            if selective:
                causal = causal.clone()
            causal.masked_fill_(~attention_mask_gist.bool(), minimum)
        for layer in self.layers:
            hidden = layer(
                hidden, attention_mask=causal, position_embeddings=positions,
                past_key_values=past_key_values, cache_position=cache_position,
                selective=selective, **kwargs,
            )
        return BaseModelOutputWithPast(
            last_hidden_state=self.norm(hidden),
            past_key_values=past_key_values if use_cache else None,
        )


class GistQwen3ForCausalLM(Qwen3PreTrainedModel, GistGenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _no_split_modules = ["GistQwen3DecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.model = GistQwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.selective = getattr(config, "selective", False)
        self.tmp_ids = None
        self.post_init()

    def _suffix_loss(self, hidden, labels):
        targets = labels[:, 1:]
        valid = targets != -100
        states, targets = hidden[:, :-1][valid], targets[valid]

        def loss_sum(chunk, target):
            return F.cross_entropy(self.lm_head(chunk).float(), target, reduction="sum")

        # 各块采用相同的全局分母。反向时只重算当前块的词表投影和交叉熵。
        losses = [
            checkpoint(loss_sum, chunk, target, use_reentrant=False)
            for chunk, target in zip(states.split(1024), targets.split(1024), strict=True)
        ]
        return torch.stack(losses).sum() / targets.numel()

    @can_return_tuple
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
        inputs_embeds=None, labels=None, use_cache=None, cache_position=None, logits_to_keep=0,
        attention_mask_gist=None, selective_inference=True, **kwargs,
    ):
        if past_key_values is not None and past_key_values.get_seq_length():
            self.tmp_ids = torch.cat((self.tmp_ids, input_ids), dim=1)
        else:
            self.tmp_ids = input_ids
        selective = 0
        if self.selective and (self.training or selective_inference):
            selective = 2 if not self.training and input_ids.size(1) == 1 else 1
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            attention_mask_gist=attention_mask_gist, past_key_values=past_key_values,
            inputs_embeds=inputs_embeds, use_cache=use_cache, cache_position=cache_position,
            tmp_ids=self.tmp_ids, selective=selective, return_dict=True, **kwargs,
        )
        hidden = outputs.last_hidden_state
        logits = loss = None
        if labels is not None:
            loss = self._suffix_loss(hidden, labels)
        else:
            indices = (slice(-logits_to_keep, None) if isinstance(logits_to_keep, int)
                       else logits_to_keep)
            logits = self.lm_head(hidden[:, indices, :])
        return CausalLMOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions,
        )
