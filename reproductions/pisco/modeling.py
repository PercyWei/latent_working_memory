"""PISCO 的因果分窗压缩、记忆替换与本地 safetensors 读写。"""

import json
from pathlib import Path

from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast

from benchmarks.io import write_json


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
    if type(enc_window) is not int or enc_window < compr_rate:
        raise ValueError("--enc-window must be an integer >= compr_rate")


def n_mem(length, compr_rate):
    # 整除时也保留最后一个槽，和上游 add_memory_tokens_to_inputs 一致。
    return length // compr_rate + 1


def chunk_session_slot_spans(body_spans, length, enc_window, compr_rate):
    """会话覆盖相交窗口的全部槽。只含分隔符的整窗归前一场，边界窗允许共享。"""
    validate_window(enc_window, compr_rate)
    offsets = [0]
    for start in range(0, length, enc_window):
        offsets.append(offsets[-1] + n_mem(min(enc_window, length - start), compr_rate))
    spans = []
    for a, b in body_spans:
        if not 0 <= a < b <= length:
            raise ValueError("expected 0 <= start < end <= length")
        start = offsets[a // enc_window]
        end = offsets[(b - 1) // enc_window + 1]
        if spans and spans[-1][1] < start:
            spans[-1] = (spans[-1][0], start)
        spans.append((start if spans else 0, end))
    if spans:
        spans[-1] = (spans[-1][0], offsets[-1])
    return spans


def _validate_config(config):
    if not isinstance(config, dict) or config.get("method") != "pisco":
        raise ValueError("config.json requires method=pisco")
    if config.get("lora_decoder") is not True:
        raise ValueError("PISCO requires lora_decoder=true")
    if config.get("stage") not in ("pretrain", "finetune"):
        raise ValueError("stage must be pretrain or finetune")
    for name in ("compr_rate", "compressor_mlp_hidden_dim", "lora_r_decoder",
                 "compressor_hidden_size", "decoder_hidden_size",
                 "compressor_vocab_size", "decoder_vocab_size"):
        _positive_int(name, config.get(name))


def read_checkpoint_config(checkpoint):
    config = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    _validate_config(config)
    return config


def _tokenizer(path, tokens):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    base_size = len(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.bos_token_id
    if tokens:
        tokenizer.add_special_tokens(
            {"additional_special_tokens": tokens}, replace_additional_special_tokens=False,
        )
        if len(tokenizer) != base_size + len(tokens):
            raise ValueError(f"{path}: expected a base tokenizer without {tokens}")
    return tokenizer, base_size


class PISCOModel(nn.Module):
    def __init__(self, compressor_path, decoder_model_path, device, compr_rate=16,
                 mlp_hidden_dim=4096, lora_r_decoder=64, dtype=torch.bfloat16,
                 attn_implementation=None, checkpoint_config=None):
        super().__init__()
        _positive_int("compr_rate", compr_rate)
        _positive_int("compressor_mlp_hidden_dim", mlp_hidden_dim)
        _positive_int("lora_r_decoder", lora_r_decoder)
        self.compr_rate = compr_rate
        self.lora_r_decoder = lora_r_decoder
        device = torch.device(device)
        if attn_implementation is None:
            attn_implementation = "flash_attention_2" if device.type == "cuda" else "eager"
        options = dict(local_files_only=True, dtype=dtype, device_map={"": device},
                       attn_implementation=attn_implementation)

        self.compressor_tokenizer, _ = _tokenizer(
            compressor_path, ["<MEM>"] if checkpoint_config is None else [],
        )
        self.compressor_mem_token_id = self.compressor_tokenizer.convert_tokens_to_ids("<MEM>")
        self.compressor, info = AutoModelForCausalLM.from_pretrained(
            compressor_path, **options, output_loading_info=True,
            use_safetensors=True if checkpoint_config is not None else None,
        )
        if checkpoint_config is None:
            self.compressor.resize_token_embeddings(len(self.compressor_tokenizer), mean_resizing=False)
        else:
            if info["missing_keys"] or info["unexpected_keys"]:
                raise RuntimeError(f"PISCO compressor state mismatch: {info}")
            if ("<MEM>" not in self.compressor_tokenizer.all_special_tokens
                    or self.compressor_mem_token_id != len(self.compressor_tokenizer) - 1
                    or self.compressor.config.vocab_size != len(self.compressor_tokenizer)):
                raise ValueError("compressor_vocab_size or <MEM> token mismatch")

        self.decoder_tokenizer, self.base_vocab_size = _tokenizer(decoder_model_path, ["<MEM>", "<AE>"])
        self.decoder_mem_token_id, self.ae_token_id = self.decoder_tokenizer.convert_tokens_to_ids(
            ["<MEM>", "<AE>"]
        )
        if self.decoder_tokenizer.eos_token_id is None:
            raise ValueError("PISCO requires a decoder EOS token")
        decoder = AutoModelForCausalLM.from_pretrained(decoder_model_path, **options)
        decoder.resize_token_embeddings(len(self.decoder_tokenizer), mean_resizing=False)
        if checkpoint_config is not None:
            for name, config in (("compressor", self.compressor.config), ("decoder", decoder.config)):
                for attr in ("hidden_size", "vocab_size"):
                    key = f"{name}_{attr}"
                    if getattr(config, attr) != checkpoint_config[key]:
                        raise ValueError(f"PISCO checkpoint {key} mismatch")

        self.connector = nn.Sequential(
            nn.Linear(self.compressor.config.hidden_size, mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(mlp_hidden_dim, decoder.config.hidden_size),
        ).to(device=device, dtype=dtype)
        lora = LoraConfig(
            task_type="CAUSAL_LM", r=lora_r_decoder, lora_alpha=2 * lora_r_decoder,
            target_modules="all-linear", lora_dropout=0.1, modules_to_save=["embed_tokens", "lm_head"],
        )
        self.decoder = get_peft_model(decoder, lora, autocast_adapter_dtype=False)

    def _compress(self, ids, mask, slot_count=None):
        if ids.size(1) > self.compressor.config.max_position_embeddings:
            raise ValueError("PISCO window with <MEM> exceeds compressor max_position_embeddings")
        if slot_count is None and _use_fa2_packing(self.compressor.config, ids.device):
            pack_mask, position_ids, cu, max_len = _pack_varlen(mask)
            packed_ids = ids[pack_mask].unsqueeze(0)
            hidden = self.compressor.model(
                input_ids=packed_ids, attention_mask=None, position_ids=position_ids,
                cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=max_len, max_length_k=max_len,
                use_cache=False, return_dict=True,
            ).last_hidden_state
            slots = hidden[0, packed_ids[0] == self.compressor_mem_token_id]
        else:
            positions = torch.arange(ids.size(1), device=ids.device).expand_as(ids)
            hidden = self.compressor.model(
                input_ids=ids, attention_mask=mask, position_ids=positions,
                use_cache=False, return_dict=True,
            ).last_hidden_state
            if slot_count is None:  # 训练批次右补齐，各行槽数不同。
                slots = hidden[ids == self.compressor_mem_token_id]
            else:
                slots = hidden[:, -slot_count:].flatten(0, 1)
        return self.connector(slots).to(self.decoder.dtype)

    @torch.autocast("cuda", enabled=False)
    def compress_chunks(self, chunks):
        """等长正文无需补齐，输出按窗口、槽位置排列的二维记忆。"""
        if chunks.ndim != 2 or not chunks.numel():
            raise ValueError("compress_chunks requires nonempty [batch, length] token IDs")
        count = n_mem(chunks.size(1), self.compr_rate)
        memory = chunks.new_full((len(chunks), count), self.compressor_mem_token_id)
        ids = torch.cat((chunks, memory), dim=1)
        return self._compress(ids, torch.ones_like(ids), count)

    @torch.autocast("cuda", enabled=False)
    def encode_windowed(self, input_ids, enc_window=128, max_encode_batch_size=32):
        validate_window(enc_window, self.compr_rate)
        if type(max_encode_batch_size) is not int or max_encode_batch_size < 0:
            raise ValueError("max_encode_batch_size must be a nonnegative integer")
        if input_ids.ndim != 1 or not input_ids.numel():
            raise ValueError("encode_windowed requires a nonempty sequence of token IDs")
        if len(input_ids) <= enc_window:
            return self.compress_chunks(input_ids[None])
        end = len(input_ids) // enc_window * enc_window
        windows = input_ids[:end].reshape(-1, enc_window)
        parts = [self.compress_chunks(batch)
                 for batch in windows.split(max_encode_batch_size or len(windows))]
        if end < len(input_ids):
            parts.append(self.compress_chunks(input_ids[None, end:]))
        return torch.cat(parts)

    @torch.autocast("cuda", enabled=False)
    def forward(self, compressor_input_ids, compressor_attention_mask, decoder_input_ids,
                decoder_attention_mask, labels, return_logits=True):
        if decoder_input_ids.size(1) > self.decoder.config.max_position_embeddings:
            raise ValueError("PISCO training sequence exceeds decoder max_position_embeddings")
        slots = self._compress(compressor_input_ids, compressor_attention_mask)
        decoder_mem_mask = decoder_input_ids == self.decoder_mem_token_id
        placeholders = int(decoder_mem_mask.sum().item())
        if placeholders != slots.size(0):
            raise ValueError(
                f"PISCO memory mismatch: {placeholders} placeholders for {slots.size(0)} slots"
            )
        backbone = self.decoder.get_base_model().model
        embed = self.decoder.get_input_embeddings()
        if not return_logits and _use_fa2_packing(backbone.config, decoder_input_ids.device):
            mask, position_ids, cu, max_len = _pack_varlen(decoder_attention_mask)
            d_ids = decoder_input_ids[mask].unsqueeze(0)
            d_labels = labels[mask]
            inputs = embed(d_ids).clone()
            inputs[0, d_ids[0] == self.decoder_mem_token_id] = slots.to(inputs.dtype)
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
        self.compressor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.decoder.enable_input_require_grads()
        self.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def compile_submodules(self):
        for backbone in (self.compressor.model, self.decoder.get_base_model().model):
            for layer in backbone.layers:
                layer.mlp.compile(dynamic=True)
                layer.input_layernorm.compile(dynamic=True)
                layer.post_attention_layernorm.compile(dynamic=True)
            backbone.norm.compile(dynamic=True)


def _decoder_parameters(model):
    return {k: p for k, p in model.decoder.named_parameters() if p.requires_grad}


def save_pisco_checkpoint(model, checkpoint_dir, stage, **metadata):
    root = Path(checkpoint_dir)
    config = {
        **metadata, "method": "pisco", "stage": stage, "compr_rate": model.compr_rate,
        "compressor_mlp_hidden_dim": model.connector[0].out_features,
        "lora_decoder": True, "lora_r_decoder": model.lora_r_decoder,
        "compressor_hidden_size": model.compressor.config.hidden_size,
        "decoder_hidden_size": model.decoder.config.hidden_size,
        "compressor_vocab_size": len(model.compressor_tokenizer),
        "decoder_vocab_size": len(model.decoder_tokenizer),
    }
    _validate_config(config)
    root.mkdir(parents=True, exist_ok=True)
    model.compressor.save_pretrained(root / "compressor", safe_serialization=True)
    model.compressor_tokenizer.save_pretrained(root / "compressor")
    save_file(model.connector.state_dict(), root / "connector.safetensors")
    # 在 CPU 上单独复制，避免 safetensors 共享存储，也不在显存中复制整个词表。
    decoder = {k: p.detach().to("cpu", copy=True).contiguous()
               for k, p in _decoder_parameters(model).items()}
    save_file(decoder, root / "decoder_adapter.safetensors")
    write_json(root / "config.json", config)


def _load_tensors(path, expected):
    state = load_file(path)
    if state.keys() != expected.keys():
        raise RuntimeError(
            f"{path.name}: Missing keys {sorted(expected.keys() - state.keys())}. "
            f"Unexpected keys {sorted(state.keys() - expected.keys())}"
        )
    for key, tensor in state.items():
        param = expected[key]
        if tensor.shape != param.shape or tensor.dtype != param.dtype:
            raise RuntimeError(
                f"{path.name}: {key} shape/dtype mismatch: expected {param.shape} {param.dtype}, "
                f"got {tensor.shape} {tensor.dtype}"
            )
    return state


@torch.no_grad()
def load_pisco_checkpoint(checkpoint_dir, decoder_model_path, device, dtype=torch.bfloat16,
                          attn_implementation=None):
    root = Path(checkpoint_dir)
    config = read_checkpoint_config(root)
    compressor = root / "compressor"
    if not (compressor / "model.safetensors").is_file():
        raise FileNotFoundError(compressor / "model.safetensors")
    model = PISCOModel(
        compressor, decoder_model_path, device, config["compr_rate"],
        config["compressor_mlp_hidden_dim"], config["lora_r_decoder"], dtype,
        attn_implementation, checkpoint_config=config,
    )
    connector = _load_tensors(root / "connector.safetensors", model.connector.state_dict())
    model.connector.load_state_dict(connector, strict=True)
    params = _decoder_parameters(model)
    for key, tensor in _load_tensors(root / "decoder_adapter.safetensors", params).items():
        params[key].copy_(tensor)
    return model.eval()
