"""GMSA 的因果编码、分组均值、语义对齐与两种 checkpoint 的严格读写。"""

from copy import deepcopy
import json
import math
from pathlib import Path
import re

from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from benchmarks.io import write_json


DEFAULT_LORA_ALPHA = 32.0
STAGES = ("autoencoding", "finetune")


def validate_lora_alpha(alpha):
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("lora_alpha must be positive and finite")


def _validate_merge_size(merge_size):
    if type(merge_size) is not int or merge_size < 1:
        raise ValueError("merge_size must be a positive integer")


def validate_window(window, merge_size):
    _validate_merge_size(merge_size)
    if type(window) is not int or window < 0 or window % merge_size:
        raise ValueError("--enc-window must be 0 or a positive multiple of merge_size")


def group_mean(hidden_states, merge_size):
    """只接收有效 token。尾组单独取均值，分母为余下的实际长度。"""
    _validate_merge_size(merge_size)
    batch, length, dim = hidden_states.shape
    end = length - length % merge_size
    pooled = hidden_states[:, :end].reshape(batch, -1, merge_size, dim).mean(dim=2)
    if end < length:
        tail = hidden_states[:, end:].mean(dim=1, keepdim=True)
        pooled = torch.cat((pooled, tail), dim=1)
    return pooled


def _validate_config(config):
    if not isinstance(config, dict) or config.get("method") != "gmsa":
        raise ValueError("config.json requires method=gmsa")
    if config.get("stage") not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    for key in ("encoder_layers", "fusion_layers", "lora_r", "base_hidden_size", "vocab_size"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    validate_lora_alpha(config.get("lora_alpha"))
    dropout = config.get("lora_dropout")
    if type(dropout) not in (int, float) or not 0 <= dropout < 1:
        raise ValueError("lora_dropout must be in [0, 1)")
    targets = config.get("lora_target_modules")
    if targets != "all-linear" and not (
        isinstance(targets, list) and targets
        and all(isinstance(t, str) and t.isidentifier() for t in targets)
        and len(set(targets)) == len(targets)
    ):
        raise ValueError("lora_target_modules must be all-linear or a list of unique projection names")
    sizes = config.get("merge_sizes")
    if not isinstance(sizes, list) or not sizes or any(type(s) is not int or s < 1 for s in sizes):
        raise ValueError("merge_sizes must be a nonempty list of positive integers")


def checkpoint_files(checkpoint):
    path = Path(checkpoint)
    if path.is_file() and path.suffix == ".bin":
        return (path,)
    official = path / "pytorch_model.bin"
    config, weights = path / "config.json", path / "model.safetensors"
    if official.is_file() and not config.exists() and not weights.exists():
        return (official,)
    if config.is_file() and weights.is_file() and not official.exists():
        return config, weights
    raise ValueError(f"{path}: expected a .bin file, pytorch_model.bin or config.json + model.safetensors")


def read_checkpoint_config(checkpoint, lora_alpha=None):
    config = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    _validate_config(config)
    if lora_alpha is not None:
        validate_lora_alpha(lora_alpha)
        if config["lora_alpha"] != lora_alpha:
            raise ValueError("explicit lora_alpha differs from checkpoint config.json")
    return config


class GMSAModel(nn.Module):
    def __init__(self, model_path, device, encoder_layers=8, fusion_layers=1, lora_r=128,
                 lora_alpha=DEFAULT_LORA_ALPHA, lora_dropout=0.05, lora_target_modules="all-linear",
                 vocab_size=None):
        super().__init__()
        base = AutoConfig.from_pretrained(model_path, local_files_only=True)
        for name, depth in (("encoder_layers", encoder_layers), ("fusion_layers", fusion_layers)):
            if type(depth) is not int or not 1 <= depth <= base.num_hidden_layers:
                raise ValueError(f"{name} must be between 1 and the decoder depth")
        validate_lora_alpha(lora_alpha)
        self.encoder_layers = encoder_layers
        self.fusion_layers = fusion_layers
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_modules = lora_target_modules
        self.vocab_size = base.vocab_size if vocab_size is None else vocab_size

        def backbone(depth):
            config = deepcopy(base)
            config.num_hidden_layers = depth
            if depth < base.num_hidden_layers:
                # 截断后的模型有意只加载基座前几层。
                config.architectures = None
            if getattr(config, "layer_types", None) is not None:
                config.layer_types = config.layer_types[:depth]
            return AutoModelForCausalLM.from_pretrained(
                model_path, config=config, local_files_only=True, dtype=torch.bfloat16,
                attn_implementation="flash_attention_2" if device.type == "cuda" else "eager",
                device_map={"": device},
            )

        self.alignment = backbone(fusion_layers).model
        self.alignment.embed_tokens = None
        encoder = backbone(encoder_layers)
        if lora_target_modules != "all-linear":
            # PEFT 只要匹配到一个目标就能继续，须检查每个显式指定的投影。
            projections = {name.rsplit(".", 1)[-1] for name, module in encoder.named_modules()
                           if isinstance(module, nn.Linear)}
            unknown = set(lora_target_modules) - projections
            if unknown:
                raise ValueError(f"unknown encoder lora_target_modules: {sorted(unknown)}")
        self.decoder = backbone(base.num_hidden_layers)
        if self.vocab_size != base.vocab_size:
            for module in (encoder, self.decoder):
                module.resize_token_embeddings(self.vocab_size, mean_resizing=False)
        lora = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=lora_target_modules, bias="none", task_type="CAUSAL_LM",
        )
        self.encoder = get_peft_model(encoder, lora, autocast_adapter_dtype=False)

    def set_stage(self, stage):
        if stage not in STAGES:
            raise ValueError(f"unknown stage: {stage}")
        ae = stage == "autoencoding"
        self.train()
        self.encoder.train(ae)
        for name, param in self.encoder.named_parameters():
            param.requires_grad_(ae and "lora_" in name)
        self.alignment.train(ae).requires_grad_(False)
        self.alignment.layers.requires_grad_(ae)
        self.decoder.train(not ae).requires_grad_(not ae)

    def _pool(self, input_ids, merge_size):
        hidden = self.encoder.get_base_model().model(
            input_ids=input_ids, use_cache=False, return_dict=True,
        ).last_hidden_state
        return group_mean(hidden, merge_size)

    @torch.autocast("cuda", enabled=False)
    def encode_windowed(self, input_ids, merge_size, window=0, max_encode_batch_size=32):
        validate_window(window, merge_size)
        if type(max_encode_batch_size) is not int or max_encode_batch_size < 0:
            raise ValueError("max_encode_batch_size must be a nonnegative integer")
        if input_ids.ndim != 2 or input_ids.size(0) != 1 or not input_ids.size(1):
            raise ValueError("encode_windowed requires a nonempty input of shape (1, N)")
        length = input_ids.size(1)
        if window == 0 or length <= window:
            pooled = self._pool(input_ids, merge_size)
        else:
            end = length - length % window
            windows = input_ids[:, :end].reshape(-1, window)
            parts = [
                self._pool(batch, merge_size).flatten(0, 1)
                for batch in windows.split(max_encode_batch_size or len(windows))
            ]
            if end < length:
                parts.append(self._pool(input_ids[:, end:], merge_size)[0])
            pooled = torch.cat(parts).unsqueeze(0)
        # 仅编码器重置窗内位置。对齐层在全部软槽上做一次因果前向。
        limit = self.alignment.config.max_position_embeddings
        if pooled.size(1) > limit:
            raise ValueError(f"{pooled.size(1)} slots exceed alignment max_position_embeddings={limit}")
        return self.alignment(inputs_embeds=pooled, use_cache=False, return_dict=True).last_hidden_state

    @torch.autocast("cuda", enabled=False)
    def forward(self, input_ids, prompt_ids, labels, merge_size, window=0):
        slots = self.encode_windowed(input_ids, merge_size, window)
        text = self.decoder.get_input_embeddings()(torch.cat((prompt_ids, labels), dim=1))
        inputs = torch.cat((slots, text), dim=1)
        if inputs.size(1) > self.decoder.config.max_position_embeddings:
            raise ValueError("memory, prompt and target exceed decoder max_position_embeddings")
        targets = labels.new_full(inputs.shape[:2], -100)
        targets[:, -labels.size(1):] = labels
        return self.decoder(inputs_embeds=inputs, labels=targets, use_cache=False).loss

    def save_checkpoint(self, output_dir, stage, merge_sizes):
        config = {
            "method": "gmsa", "stage": stage, "encoder_layers": self.encoder_layers,
            "fusion_layers": self.fusion_layers, "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha, "lora_dropout": self.lora_dropout,
            "lora_target_modules": self.lora_target_modules, "merge_sizes": merge_sizes,
            "base_hidden_size": self.decoder.config.hidden_size, "vocab_size": self.vocab_size,
        }
        _validate_config(config)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        state = self.state_dict()
        # safetensors 不允许两个键共享同一块存储。保留两份键，以便严格加载。
        seen = set()
        for name, value in state.items():
            if value.data_ptr() in seen:
                state[name] = value.clone()
            seen.add(value.data_ptr())
        save_file(state, output_dir / "model.safetensors")
        write_json(output_dir / "config.json", config)


def _official_checkpoint(path, lora_alpha):
    alpha = DEFAULT_LORA_ALPHA if lora_alpha is None else lora_alpha
    validate_lora_alpha(alpha)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    ignored = {"memory_fusion_layer.model.embed_tokens.weight", "memory_fusion_layer.lm_head.weight"}
    if not ignored.issubset(weights):
        raise ValueError(f"missing official fusion weights: {sorted(ignored - weights.keys())}")
    prefixes = {
        "llm_encoder.": "encoder.", "memory_fusion_layer.model.": "alignment.", "llm.": "decoder.",
    }
    state = {}
    for name, value in weights.items():
        if name in ignored:
            continue
        for source, dest in prefixes.items():
            if name.startswith(source):
                state[dest + name.removeprefix(source)] = value
                break
        else:
            raise ValueError(f"unexpected official GMSA key: {name}")

    def depth(prefix):
        indices = {int(m[1]) for key in state if (m := re.match(re.escape(prefix) + r"(\d+)\.", key))}
        if not indices or indices != set(range(len(indices))):
            raise ValueError(f"missing or non-contiguous layers under {prefix}")
        return len(indices)

    encoder = "encoder.base_model.model.model."
    embedding = encoder + "embed_tokens.weight"
    if embedding not in state:
        raise ValueError(f"missing {embedding}")
    targets, ranks = set(), set()
    for name, tensor in state.items():
        if name.startswith(encoder) and name.endswith(".lora_A.default.weight"):
            targets.add(name.split(".")[-4])
            ranks.add(tensor.shape[0])
    if len(ranks) != 1:
        raise ValueError("expected encoder LoRA projections with a common rank")
    vocab_size, hidden_size = state[embedding].shape
    config = {
        "encoder_layers": depth(encoder + "layers."), "fusion_layers": depth("alignment.layers."),
        "lora_r": ranks.pop(), "lora_alpha": alpha, "lora_dropout": 0.05,
        "lora_target_modules": sorted(targets), "vocab_size": vocab_size, "base_hidden_size": hidden_size,
    }
    return config, state


def load_gmsa_checkpoint(model_path, checkpoint, device, lora_alpha=None):
    paths = checkpoint_files(checkpoint)
    if len(paths) == 1:
        config, state = _official_checkpoint(paths[0], lora_alpha)
    else:
        config = read_checkpoint_config(checkpoint, lora_alpha)
        state = load_file(paths[1])
    model = GMSAModel(
        model_path, device, encoder_layers=config["encoder_layers"], fusion_layers=config["fusion_layers"],
        lora_r=config["lora_r"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
        lora_target_modules=config["lora_target_modules"], vocab_size=config["vocab_size"],
    )
    if model.decoder.config.hidden_size != config["base_hidden_size"]:
        raise ValueError("checkpoint base_hidden_size differs from the decoder hidden size")
    # strict=True 不检查注册为 None 的子模块（如 alignment.embed_tokens）下的多余键。
    expected = model.state_dict().keys()
    if expected != state.keys():
        raise RuntimeError(
            f"GMSA checkpoint mismatch. Missing keys {sorted(expected - state.keys())}. "
            f"Unexpected keys {sorted(state.keys() - expected)}"
        )
    # 基座可能绑定了输入和输出权重，而 checkpoint 独立更新了两者，不能让后加载的键覆盖前者。
    for prefix, lm in (("encoder.base_model.model.", model.encoder.get_base_model()),
                       ("decoder.", model.decoder)):
        head, embed = prefix + "lm_head.weight", prefix + "model.embed_tokens.weight"
        if (lm.lm_head.weight is lm.model.embed_tokens.weight and head in state and embed in state
                and not torch.equal(state[head], state[embed])):
            lm.lm_head.weight = nn.Parameter(torch.empty_like(lm.lm_head.weight))
            lm.config.tie_word_embeddings = False
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval()
