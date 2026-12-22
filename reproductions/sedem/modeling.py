"""用同一份冻结基座构造 SeDeM 的编码器、带 LoRA 的读端及可训练权重。"""

from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace

from peft import LoraConfig, TaskType, get_peft_model
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from transformers import AutoConfig

from latent_working_memory.prompts import qa_input_format
from .source.sedem.sedem.modeling import ModelArguments, SeDeMModel
from .source.sedem.sedem.selector import LateInteractionSelector


def qa_format(tokenizer):
    return qa_input_format(tokenizer, use_chat_template=bool(tokenizer.chat_template))


def _validate_config(config):
    if config["method"] != "sedem" or config["stage"] not in ("stage1", "stage2"):
        raise ValueError("expected a SeDeM stage1 or stage2 checkpoint")
    for key in ("hidden_size", "num_hidden_layers", "vocab_size", "memory_slots",
                "compression_factor", "lora_r", "lora_alpha"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"expected a positive integer for {key}")
    layers = config["num_hidden_layers"]
    for key, limit in (("extraction_layer", layers), ("injection_layer", layers - 1)):
        if type(config[key]) is not int or not 0 <= config[key] <= limit:
            raise ValueError(f"{key} must be in [0, {limit}]")


def make_config(model_path, memory_slots=32, compression_factor=4, extraction_layer=None,
                injection_layer=None, lora_r=64, lora_alpha=128):
    base = AutoConfig.from_pretrained(model_path, local_files_only=True)
    layers = base.num_hidden_layers
    config = {
        "method": "sedem", "stage": "stage1", "hidden_size": base.hidden_size,
        "num_hidden_layers": layers, "vocab_size": base.vocab_size,
        "memory_slots": memory_slots, "compression_factor": compression_factor,
        "extraction_layer": layers // 2 if extraction_layer is None else extraction_layer,
        "injection_layer": layers // 3 if injection_layer is None else injection_layer,
        "lora_r": lora_r, "lora_alpha": lora_alpha,
    }
    _validate_config(config)
    return config


def read_config(checkpoint):
    config = json.loads((Path(checkpoint) / "sedem_config.json").read_text(encoding="utf-8"))
    _validate_config(config)
    return config


class SeDeM(SeDeMModel):
    def __init__(self, model_path, config, device):
        args = ModelArguments(
            model_name_or_path=str(model_path), train=False, inject_decompressed=True,
            extraction_layer=config["extraction_layer"], injection_layer=config["injection_layer"],
            compressor_no_global_context=True, compressor_linear_projection=True,
        )
        # 只传上游模型构造所需的字段，分布式进程由本项目的训练入口管理。
        training = SimpleNamespace(
            bf16=device.type == "cuda", memory_slots_per_segment=config["memory_slots"],
            compression_factor=config["compression_factor"], rec_loss_weight=1.0,
            distill_loss_weight=0.0, distill_temperature=2.0, qa_weight=1.0,
        )
        super().__init__(args, training)
        for key in ("hidden_size", "num_hidden_layers", "vocab_size"):
            if getattr(self.backbone.config, key) != config[key]:
                raise ValueError(f"base model {key} differs from SeDeM checkpoint")
        if self.eos_id is None:
            raise ValueError("SeDeM requires a tokenizer EOS token")
        self.settings = config
        self.segment_length = self.memory_slots * self.compression_factor
        self.input_format = qa_format(self.tokenizer)
        self.to(device)
        # 只转换 SeDeM 新增权重，保留 HF 主干的 FP32 RoPE 频率缓冲区。
        for parameter in self.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.to(self._backbone_dtype)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def encode_document(self, window, queries=()):
        """将各窗与选择器查询作为独立行，一次前向退出。右侧补位不影响有效因果位置。"""
        width = self.segment_length
        count = len(window.lengths)
        ids = torch.tensor(window.ids, device=self.mem_scale.device)
        rows = F.pad(ids, (0, count * width - ids.numel()), value=self.pad_token_id)
        rows = rows.view(count, width)
        if queries:
            if any(not q for q in queries):
                raise ValueError("selector requires nonempty questions")
            size = max(width, max(map(len, queries)))
            query_rows = ids.new_tensor(
                [q + [self.pad_token_id] * (size - len(q)) for q in queries]
            )
            rows = torch.cat([F.pad(rows, (0, size - width), value=self.pad_token_id), query_rows])
        with torch.no_grad():
            if self.extraction_layer == 0:
                states = self.backbone.get_input_embeddings()(rows)
            else:
                states = self.extract_hidden_states_early_exit(rows)
        hidden = states[:count, :width].contiguous()
        hidden[-1, window.lengths[-1]:] = 0
        questions = [states[count + i:count + i + 1, :len(q)] for i, q in enumerate(queries)]
        return self.compressor(hidden), hidden, questions

    def decompress(self, bank, positions):
        # 所选块已按原文排序，只有末块可能不完整。
        hidden = self.decompressor(bank).reshape(1, -1, self.dim)[:, :positions]
        scale = self.mem_scale.clamp(0.01, 25.0 / math.sqrt(self.dim))
        return (self.mem_norm(hidden) * scale).to(self._backbone_dtype)

    def prompt_embeddings(self, ids, token):
        text = self._decoder_embed_tokens(
            torch.tensor([ids], device=self.mem_scale.device, dtype=torch.long)
        )
        special = self.special_token_embed.weight[token].view(1, 1, -1)
        return torch.cat((special.to(text.dtype), text), dim=1)


def add_decoder_lora(model):
    # PEFT 原地替换投影层。只复制模块结构，冻结参数共享存储，编码器始终没有 LoRA。
    shared = {id(p): p for p in model.backbone.parameters()}
    decoder = deepcopy(model.backbone, shared)
    config = model.settings
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=config["lora_r"], lora_alpha=config["lora_alpha"],
        lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model.decoder = get_peft_model(decoder, lora, autocast_adapter_dtype=False)
    config["stage"] = "stage2"


def build_model(model_path, config, device):
    model = SeDeM(model_path, config, device)
    if config["stage"] == "stage2":
        add_decoder_lora(model)
    return model


@torch.no_grad()
def load_model(model_path, checkpoint, device, expected_stage="stage2"):
    config = read_config(checkpoint)
    if config["stage"] != expected_stage:
        raise ValueError(f"expected a {expected_stage} checkpoint")
    model = build_model(model_path, config, device)
    weights = load_file(Path(checkpoint) / "model.safetensors")
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if weights.keys() != trainable.keys():
        raise ValueError(f"SeDeM checkpoint key mismatch: {weights.keys() ^ trainable.keys()}")
    for name, p in trainable.items():
        weight = weights[name]
        if weight.shape != p.shape or weight.dtype != torch.float32:
            raise ValueError(f"SeDeM checkpoint shape/dtype mismatch for {name}")
        p.copy_(weight)
    return model


def load_selector(selector_checkpoint, model):
    path = Path(selector_checkpoint)
    if path.is_dir():
        path = path / "selector.safetensors"
    config = json.loads(path.with_name("selector_config.json").read_text(encoding="utf-8"))
    if config["stage"] != "selector" or config["selector_type"] != "late_interaction":
        raise ValueError("expected a SeDeM LateInteractionSelector checkpoint")
    for key, value in model.settings.items():
        if key != "stage" and config[key] != value:
            raise ValueError(f"selector {key} differs from SeDeM checkpoint")
    selector = LateInteractionSelector(model.dim, num_heads=config["selector_heads"])
    selector.load_state_dict(load_file(path))
    return selector.to(model.mem_scale)
