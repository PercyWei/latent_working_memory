"""LatentPress 的均匀压缩器，训练、公共评估与诊断共用同一组冻结层。"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask

from benchmarks.io import write_json


def load_decoder(model_path, device):
    return AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2" if device.type == "cuda" else "eager",
        device_map={"": device},
    ).requires_grad_(False).eval()


def validate_window(window, factor):
    if type(window) is not int or window < 0 or window % factor:
        raise ValueError("--enc-window must be 0 or a positive multiple of factor")


def read_checkpoint_config(checkpoint_dir):
    path = Path(checkpoint_dir) / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain an object")
    for key, value in (("method", "latentpress"), ("mode", "simple"), ("pool_mode", "mean")):
        if config.get(key) != value:
            raise ValueError(f"{path} requires {key}={value}")
    if config.get("train_encoder") is not False:
        raise ValueError(f"{path} requires train_encoder=false")
    for key in ("factor", "enc_layers", "base_hidden_size"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{path}: {key} must be a positive integer")
    return config


def _avg_pool_tokens(x, factor):
    """末组补零，分母始终是 factor。"""
    batch, length, dim = x.shape
    padding = -length % factor
    if padding:
        x = F.pad(x, (0, 0, 0, padding))
    return x.reshape(batch, -1, factor, dim).mean(dim=2)


class LatentPressCompressor(nn.Module):
    def __init__(self, decoder, factor=8, enc_layers=2):
        super().__init__()
        if type(factor) is not int or factor < 1:
            raise ValueError("factor must be a positive integer")
        if type(enc_layers) is not int or not 1 <= enc_layers <= len(decoder.model.layers):
            raise ValueError("enc_layers must be between 1 and the decoder depth")
        self.factor = factor
        self.enc_layers = enc_layers
        self.decoder = decoder.requires_grad_(False).eval()
        self.embed_tokens = decoder.model.embed_tokens
        self.rotary_emb = decoder.model.rotary_emb
        self.layers = decoder.model.layers[:enc_layers]

        dim = decoder.config.hidden_size
        device = self.embed_tokens.weight.device
        self.adapter = nn.Linear(dim, dim, bias=False, dtype=torch.float32, device=device)
        self.gate = nn.Linear(dim, 1, dtype=torch.float32, device=device)
        nn.init.eye_(self.adapter.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def train(self, mode=True):
        super().train(mode)
        self.decoder.eval()
        return self

    def encode(self, input_ids, attention_mask=None):
        emb = self.embed_tokens(input_ids)
        if not input_ids.size(1):
            return emb
        hidden = emb
        cache_position = torch.arange(input_ids.size(1), device=input_ids.device)
        position_ids = cache_position.unsqueeze(0).expand(input_ids.size(0), -1)
        position_embeddings = self.rotary_emb(hidden, position_ids)
        if attention_mask is not None and attention_mask.all():
            attention_mask = None
        # FA2 用内置因果约束，仅在有 padding 时接收二维掩码。
        causal_mask = create_causal_mask(
            config=self.decoder.config,
            input_embeds=hidden,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=position_ids,
        )
        if attention_mask is not None and causal_mask.ndim == 4:
            # 仅修正 eager / SDPA 的填充列。上游在未来且被填充的位置叠加两次
            # 最小值，得到 -inf。差异会影响左 padding 的全遮挡行及其池化结果。
            minimum = hidden.new_tensor(torch.finfo(hidden.dtype).min)
            if causal_mask.dtype == torch.bool:
                causal_mask = torch.where(causal_mask, 0.0, minimum)
            batch, key = torch.where(attention_mask == 0)
            causal_mask[batch, 0, :, key] = torch.where(cache_position < key[:, None], -torch.inf, minimum)
        for layer in self.layers:
            hidden = layer(
                hidden,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
        h = hidden.float()
        alpha = torch.sigmoid(self.gate(h))
        fused = alpha * self.adapter(h) + (1 - alpha) * emb.float()
        return _avg_pool_tokens(fused.to(emb.dtype), self.factor)

    def encode_windowed(self, input_ids, window=512, max_encode_batch_size=32):
        """单篇正文的整窗批量编码，尾窗独立处理，窗口内位置从零开始。"""
        validate_window(window, self.factor)
        if max_encode_batch_size < 0:
            raise ValueError("max_encode_batch_size must be nonnegative")
        if input_ids.ndim != 2 or input_ids.size(0) != 1:
            raise ValueError("encode_windowed requires input_ids of shape (1, N)")
        length = input_ids.size(1)
        if window == 0 or length <= window:
            return self.encode(input_ids)

        end = length - length % window
        windows = input_ids[:, :end].reshape(-1, window)
        parts = [
            self.encode(batch).flatten(0, 1)
            for batch in windows.split(max_encode_batch_size or len(windows))
        ]
        if end < length:
            parts.append(self.encode(input_ids[:, end:])[0])
        return torch.cat(parts).unsqueeze(0)

    def _head_parameters(self):
        return {
            "adapter.weight": self.adapter.weight,
            "gate.weight": self.gate.weight,
            "gate.bias": self.gate.bias,
        }

    def save_checkpoint(self, output_dir, metadata):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        config = {
            **metadata,
            "method": "latentpress",
            "mode": "simple",
            "pool_mode": "mean",
            "train_encoder": False,
            "factor": self.factor,
            "enc_layers": self.enc_layers,
            "base_hidden_size": self.decoder.config.hidden_size,
        }
        params = self._head_parameters()
        if any(p.dtype != torch.float32 for p in params.values()):
            raise ValueError("LatentPress adapter and gate must be float32")
        save_file(params, output_dir / "adapter.safetensors")
        write_json(output_dir / "config.json", config)

    @classmethod
    @torch.no_grad()
    def load_checkpoint(cls, checkpoint_dir, decoder):
        config = read_checkpoint_config(checkpoint_dir)
        if config["base_hidden_size"] != decoder.config.hidden_size:
            raise ValueError("checkpoint base_hidden_size differs from decoder hidden_size")
        compressor = cls(decoder, config["factor"], config["enc_layers"])
        weights = load_file(Path(checkpoint_dir) / "adapter.safetensors")
        params = compressor._head_parameters()
        if weights.keys() != params.keys():
            raise ValueError(f"expected exactly the LatentPress keys {sorted(params)}")
        for name, param in params.items():
            weight = weights[name]
            if weight.shape != param.shape or weight.dtype != torch.float32:
                raise ValueError(f"{name} must be float32 with shape {tuple(param.shape)}")
            param.copy_(weight)
        return compressor
