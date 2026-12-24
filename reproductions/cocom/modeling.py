"""COCOM 共享 LoRA 的因果分窗压缩，以及本地与发布权重的严格读写。"""

import json
from math import ceil
from pathlib import Path

from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast

from benchmarks.io import write_json


EMBED_KEY = "base_model.model.model.embed_tokens.weight"
HEAD_KEY = "base_model.model.lm_head.weight"


def _use_fa2_packing(config, device):
    return device.type == "cuda" and getattr(config, "_attn_implementation", None) == "flash_attention_2"


def _pack_varlen(attention_mask):
    mask = attention_mask.bool()
    lengths = mask.sum(dim=1, dtype=torch.int32)
    if (lengths <= 0).any():
        raise ValueError("packed sequence contains an empty row")
    cu_seq_lens = lengths.new_empty(len(lengths) + 1)
    cu_seq_lens[0] = 0
    torch.cumsum(lengths, dim=0, dtype=torch.int32, out=cu_seq_lens[1:])
    max_length = int(lengths.max().item())
    total = int(cu_seq_lens[-1].item())
    seq_offsets = torch.repeat_interleave(cu_seq_lens[:-1], lengths.long())
    position_ids = (
        torch.arange(total, device=attention_mask.device, dtype=torch.long) - seq_offsets.long()
    ).unsqueeze(0)
    return mask, position_ids, cu_seq_lens, max_length


def _sparse_causal_lm_loss(hidden_states, labels, lm_head, cu_seq_lens=None):
    if cu_seq_lens is None:
        shift_labels = labels[:, 1:]
        predictors = hidden_states[:, :-1]
    else:
        if labels.numel() <= 1:
            return hidden_states.sum() * 0.0
        shift_labels = labels[1:].clone()
        if cu_seq_lens.numel() > 2:
            # 屏蔽序列首位，避免前一条序列的末位跨样本预测。
            shift_labels[cu_seq_lens[1:-1].long() - 1] = -100
        predictors = hidden_states[:-1]
    valid = shift_labels != -100
    if not valid.any():
        return hidden_states.sum() * 0.0
    logits = lm_head(predictors[valid])
    return F.cross_entropy(logits.float(), shift_labels[valid])


def _positive_int(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validate_window(enc_window, compr_rate):
    _positive_int("compr_rate", compr_rate)
    if type(enc_window) is not int or enc_window <= 0 or enc_window % compr_rate:
        raise ValueError("--enc-window must be a positive multiple of compr_rate")


def read_checkpoint_config(checkpoint):
    config = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("model_type") != "COCOM":
        raise ValueError("config.json requires model_type=COCOM")
    if "compr_model_name" not in config or config["compr_model_name"] is not None:
        raise ValueError("COCOM requires compr_model_name=null")
    if config.get("lora") is not True:
        raise ValueError("COCOM requires lora=true")
    if config.get("training_form") != "both":
        raise ValueError("COCOM requires training_form=both")
    for key in ("compr_rate", "lora_r"):
        _positive_int(key, config.get(key))
    if not isinstance(config.get("sep"), bool):
        raise ValueError("sep must be a boolean")
    if "epl" in config and not isinstance(config["epl"], bool):
        raise ValueError("epl must be a boolean")
    return config


def checkpoint_files(checkpoint):
    root = Path(checkpoint)
    config, weights = root / "config.json", root / "model.safetensors"
    index = root / "model.safetensors.index.json"
    if weights.is_file() == index.is_file():
        raise ValueError(f"{root}: expected either {weights.name} or {index.name}")
    if weights.is_file():
        return config, weights
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    return config, index, *(root / name for name in sorted(set(weight_map.values())))


def cocom_special_tokens(tokenizer, ckpt_vocab_size=None):
    """保持上游四个标记的 ID 顺序，第五行仅由 checkpoint 的嵌入行数决定。"""
    base_size = len(tokenizer)
    tokens = ["<MEM>", "<AE>", "<ENC>", "<SEP>"]
    if ckpt_vocab_size == base_size + 5 and tokenizer.bos_token is not None:
        tokens.append("<EPL>")
    tokenizer.add_special_tokens({"additional_special_tokens": tokens},
                                 replace_additional_special_tokens=False)
    if ckpt_vocab_size == base_size + 5 and tokenizer.bos_token is None:
        tokenizer.add_special_tokens({"bos_token": "<BOS>"})
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.bos_token_id
    expected = base_size + 4 if ckpt_vocab_size is None else ckpt_vocab_size
    if len(tokenizer) != expected:
        raise ValueError(f"COCOM vocabulary mismatch: tokenizer={len(tokenizer)}, expected={expected}")


def chunk_session_slot_spans(body_spans, length, enc_window, compr_rate, sep=False):
    """每场会话覆盖所有相交窗口，独立的分隔位置归前一场，允许边界共窗。"""
    validate_window(enc_window, compr_rate)
    chunks = []
    offset = 0
    for start in range(0, length, enc_window):
        count = ceil(min(enc_window, length - start) / compr_rate)
        chunks.append((offset, offset + count))
        offset += count + int(sep)

    spans = []
    for a, b in body_spans:
        if not 0 <= a < b <= length:
            raise ValueError("expected 0 <= start < end <= length")
        start = chunks[a // enc_window][0]
        end = chunks[(b - 1) // enc_window][1]
        if spans and spans[-1][1] < start:
            spans[-1] = (spans[-1][0], start)
        spans.append((start if spans else 0, end))
    if spans:
        spans[-1] = (spans[-1][0], chunks[-1][1])
    return spans


class COCOMModel(nn.Module):
    def __init__(self, model_path, device, compr_rate=4, lora_r=16, lora_dropout=0.1,
                 sep=False, ckpt_vocab_size=None):
        super().__init__()
        _positive_int("compr_rate", compr_rate)
        _positive_int("lora_r", lora_r)
        self.model_path = str(model_path)
        self.compr_rate = compr_rate
        self.lora_r = lora_r
        self.sep = sep
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.base_vocab_size = len(self.tokenizer)
        # Qwen3 没有原生 BOS。为匹配权重而补的 <BOS> 不参与编码。
        self.has_bos = self.tokenizer.bos_token_id is not None
        if self.tokenizer.eos_token_id is None:
            raise ValueError("COCOM requires a tokenizer EOS token")
        cocom_special_tokens(self.tokenizer, ckpt_vocab_size)
        self.mem_id, self.enc_id, self.sep_id = self.tokenizer.convert_tokens_to_ids(
            ["<MEM>", "<ENC>", "<SEP>"]
        )

        decoder = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="flash_attention_2" if device.type == "cuda" else "eager",
            device_map={"": device},
        )
        decoder.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
        if ckpt_vocab_size is None:
            # 沿用 Qwen3 第一行预留嵌入初始化全部标记，PEFT 冻结词嵌入。
            extra = decoder.get_input_embeddings().weight[self.base_vocab_size:]
            with torch.no_grad():
                extra[1:].copy_(extra[0])
        lora = LoraConfig(task_type="CAUSAL_LM", r=lora_r, lora_alpha=2 * lora_r,
                          target_modules="all-linear", lora_dropout=lora_dropout)
        self.decoder = get_peft_model(decoder, lora, autocast_adapter_dtype=False)

    def _encode_chunks(self, chunks):
        batch, width = chunks.shape
        count = ceil(width / self.compr_rate)
        prefix = [self.enc_id]
        if self.has_bos:
            prefix.append(self.tokenizer.bos_token_id)
        # 因果注意力下，每个 <MEM> 都必须能看到整窗正文和 EOS。
        ids = torch.cat((
            chunks.new_tensor(prefix).expand(batch, -1), chunks,
            chunks.new_full((batch, 1), self.tokenizer.eos_token_id),
            chunks.new_full((batch, count), self.mem_id),
        ), dim=1)
        if ids.size(1) > self.decoder.config.max_position_embeddings:
            raise ValueError("COCOM encoder window with special tokens exceeds max_position_embeddings")
        positions = torch.arange(ids.size(1), device=ids.device).expand(batch, -1)
        hidden = self.decoder.get_base_model().model(
            input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=positions,
            use_cache=False, return_dict=True,
        ).last_hidden_state
        return hidden[:, -count:]

    @torch.autocast("cuda", enabled=False)
    def encode_windowed(self, input_ids, enc_window=128, max_encode_batch_size=32):
        validate_window(enc_window, self.compr_rate)
        if type(max_encode_batch_size) is not int or max_encode_batch_size < 0:
            raise ValueError("max_encode_batch_size must be a nonnegative integer")
        if input_ids.ndim != 2 or input_ids.size(0) != 1 or not input_ids.size(1):
            raise ValueError("encode_windowed requires a nonempty input of shape (1, N)")
        length = input_ids.size(1)
        if length <= enc_window:
            return self._encode_chunks(input_ids)
        end = length - length % enc_window
        windows = input_ids[:, :end].reshape(-1, enc_window)
        if self.sep:
            separator = self.decoder.get_input_embeddings()(input_ids.new_tensor([self.sep_id]))
        parts = []
        for batch in windows.split(max_encode_batch_size or len(windows)):
            slots = self._encode_chunks(batch)
            if self.sep:
                slots = torch.cat((slots, separator.expand(len(batch), 1, -1)), dim=1)
            parts.append(slots.flatten(0, 1))
        if end < length:
            parts.append(self._encode_chunks(input_ids[:, end:])[0])
        elif self.sep:
            parts[-1] = parts[-1][:-1]
        return torch.cat(parts).unsqueeze(0)

    def _encode_padded(self, input_ids, attention_mask, mem_mask, max_encode_batch_size=0):
        """各行独立编码，按窗口和槽位顺序提取右补齐批次中的记忆。"""
        if type(max_encode_batch_size) is not int or max_encode_batch_size < 0:
            raise ValueError("max_encode_batch_size must be a nonnegative integer")
        if input_ids.size(1) > self.decoder.config.max_position_embeddings:
            raise ValueError("COCOM encoder window with special tokens exceeds max_position_embeddings")
        backbone = self.decoder.get_base_model().model
        use_packed = _use_fa2_packing(backbone.config, input_ids.device)
        batch_size = max_encode_batch_size or len(input_ids)
        parts = []
        for start in range(0, len(input_ids), batch_size):
            batch = slice(start, start + batch_size)
            batch_ids = input_ids[batch]
            if use_packed:
                mask, position_ids, cu, max_len = _pack_varlen(attention_mask[batch])
                hidden = backbone(
                    input_ids=batch_ids[mask].unsqueeze(0), attention_mask=None, position_ids=position_ids,
                    cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=max_len, max_length_k=max_len,
                    use_cache=False, return_dict=True,
                ).last_hidden_state
                parts.append(hidden[0, mem_mask[batch][mask]])
                continue
            positions = torch.arange(batch_ids.size(1), device=batch_ids.device).expand_as(batch_ids)
            hidden = backbone(
                input_ids=batch_ids, attention_mask=attention_mask[batch], position_ids=positions,
                use_cache=False, return_dict=True,
            ).last_hidden_state
            parts.append(hidden[mem_mask[batch]])
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    @torch.autocast("cuda", enabled=False)
    def forward(self, encoder_input_ids, encoder_attention_mask, encoder_mem_mask,
                decoder_input_ids, decoder_attention_mask, decoder_mem_mask, labels,
                max_encode_batch_size=0, return_logits=True):
        if decoder_input_ids.size(1) > self.decoder.config.max_position_embeddings:
            raise ValueError("COCOM training sequence exceeds decoder max_position_embeddings")
        slots = self._encode_padded(
            encoder_input_ids, encoder_attention_mask, encoder_mem_mask, max_encode_batch_size,
        )
        placeholders = int(decoder_mem_mask.sum().item())
        if placeholders != slots.size(0):
            raise ValueError(
                f"COCOM memory mismatch: {placeholders} placeholders for {slots.size(0)} slots"
            )
        backbone = self.decoder.get_base_model().model
        embed = self.decoder.get_input_embeddings()
        if not return_logits and _use_fa2_packing(backbone.config, decoder_input_ids.device):
            mask, position_ids, cu, max_len = _pack_varlen(decoder_attention_mask)
            d_ids = decoder_input_ids[mask].unsqueeze(0)
            d_mem = decoder_mem_mask[mask]
            d_labels = labels[mask]
            inputs = embed(d_ids).clone()
            inputs[0, d_mem] = slots.to(inputs.dtype)
            hidden = backbone(
                inputs_embeds=inputs, attention_mask=None, position_ids=position_ids,
                cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=max_len, max_length_k=max_len,
                use_cache=False, return_dict=True,
            ).last_hidden_state[0]
        else:
            inputs = embed(decoder_input_ids).clone()
            inputs[decoder_mem_mask] = slots.to(inputs.dtype)
            if return_logits:
                return self.decoder(inputs_embeds=inputs, attention_mask=decoder_attention_mask,
                                    labels=labels, use_cache=False)
            hidden = backbone(
                inputs_embeds=inputs, attention_mask=decoder_attention_mask,
                use_cache=False, return_dict=True,
            ).last_hidden_state
            d_labels, cu = labels, None
        lm_head = self.decoder.get_output_embeddings()
        loss = _sparse_causal_lm_loss(hidden, d_labels, lm_head, cu_seq_lens=cu)
        return CausalLMOutputWithPast(loss=loss, logits=None)

    def enable_gradient_checkpointing(self):
        self.decoder.enable_input_require_grads()
        self.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def compile_submodules(self):
        backbone = self.decoder.get_base_model().model
        for layer in backbone.layers:
            layer.mlp.compile(dynamic=True)
            layer.input_layernorm.compile(dynamic=True)
            layer.post_attention_layernorm.compile(dynamic=True)
        backbone.norm.compile(dynamic=True)

    def save_checkpoint(self, output_dir):
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        state = self.state_dict()
        if self.decoder.get_output_embeddings().weight is self.decoder.get_input_embeddings().weight:
            del state["decoder." + HEAD_KEY]
        save_file(state, root / "model.safetensors", metadata={"format": "pt"})
        write_json(root / "config.json", {
            "model_type": "COCOM", "decoder_model_name": self.model_path, "compr_model_name": None,
            "compr_rate": self.compr_rate, "lora": True, "lora_r": self.lora_r, "training_form": "both",
            "sep": self.sep, "epl": False, "dtype": "bfloat16", "max_new_tokens": 128,
            "generation_top_k": 1, "quantization": "no", "compr_linear_type": "concat",
        })


def load_cocom_checkpoint(model_path, checkpoint, device, lora_dropout=0.1):
    config = read_checkpoint_config(checkpoint)
    state = {}
    for path in checkpoint_files(checkpoint):
        if path.suffix != ".safetensors":
            continue
        for key, tensor in load_file(path).items():
            if not key.startswith("decoder."):
                raise RuntimeError(f"Unexpected key in COCOM checkpoint: {key}")
            name = key.removeprefix("decoder.")
            if name in state:
                raise RuntimeError(f"Duplicate key in COCOM checkpoint: {key}")
            state[name] = tensor
    if EMBED_KEY not in state:
        raise RuntimeError(f"Missing key in COCOM checkpoint: decoder.{EMBED_KEY}")
    model = COCOMModel(
        model_path, device, config["compr_rate"], config["lora_r"], lora_dropout,
        config["sep"], ckpt_vocab_size=state[EMBED_KEY].size(0),
    )
    decoder = model.decoder
    if decoder.get_output_embeddings().weight is decoder.get_input_embeddings().weight:
        if HEAD_KEY in state and not torch.equal(state[HEAD_KEY], state[EMBED_KEY]):
            raise ValueError("tied lm_head.weight differs from embed_tokens.weight")
        state[HEAD_KEY] = state[EMBED_KEY]
    expected = decoder.state_dict().keys()
    if expected != state.keys():
        raise RuntimeError(
            f"COCOM checkpoint mismatch. Missing keys {sorted(expected - state.keys())}. "
            f"Unexpected keys {sorted(state.keys() - expected)}"
        )
    decoder.load_state_dict(state, strict=True)
    decoder.get_base_model().tie_weights()
    return model.eval()
