"""在同一套 ICAE 基座上训练 Writer、投影器和可选的 Reader LoRA。"""

import math
from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path

import torch
from peft import LoraConfig
from peft.tuners.lora import LoraLayer
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .projector import (
    DecoupledAntiBiasProjector,
    ProjectorConfig,
    compute_vocab_direction_stats,
    load_projector,
    save_projector,
)


def _add_reader_adapter(icae, rank, alpha):
    config = LoraConfig(r=rank, lora_alpha=alpha, bias="none", task_type="CAUSAL_LM")
    icae.icae.add_adapter("reader", config)


def _adapter_parameters(icae, adapter_name):
    parameters = {
        name: value
        for name, value in icae.named_parameters()
        if f".lora_A.{adapter_name}." in name or f".lora_B.{adapter_name}." in name
    }
    if adapter_name == "default":
        parameters["memory_token_embed.weight"] = icae.memory_token_embed.weight
    return parameters


def _cast_icae_adapters(icae):
    # 基座已按 BF16 加载，保留 RoPE 等原始 FP32 缓冲区并同步新 adapter 设备。
    device = icae.memory_token_embed.weight.device
    icae.memory_token_embed.bfloat16()
    for layer in icae.icae.modules():
        if isinstance(layer, LoraLayer):
            layer.lora_A.to(device=device, dtype=torch.bfloat16)
            layer.lora_B.to(device=device, dtype=torch.bfloat16)


def load_icae_adapters(icae, directory, reader_lora_r=16, reader_lora_alpha=32):
    """将 Stage 1 的可选适配器加载到已初始化的 ICAE 中。"""
    directory = Path(directory)
    for role, adapter_name in (("writer", "default"), ("reader", "reader")):
        path = directory / f"{role}_adapter.safetensors"
        if not path.is_file():
            continue
        if adapter_name not in icae.icae.peft_config:
            _add_reader_adapter(icae, reader_lora_r, reader_lora_alpha)
        expected = _adapter_parameters(icae, adapter_name).keys()
        weights = load_file(str(path))
        if weights.keys() != expected:
            raise ValueError(
                f"{path}: adapter keys differ: missing={sorted(expected - weights.keys())}, "
                f"unexpected={sorted(weights.keys() - expected)}"
            )
        icae.load_state_dict(weights, strict=False)
    _cast_icae_adapters(icae)


def _load_icae(model_path, base_checkpoint, device):
    # 原生 ICAE 加载器位于带 FlashAttention 2 的独立 GPU 环境。
    native = import_module("reproductions.icae.source.icae.code.icae_v2.modeling_icae_multi_span")
    checkpoint = Path(base_checkpoint).expanduser()
    lora = native.adapter_config()
    model_args = native.ModelArguments(str(Path(model_path).expanduser()), lora_r=lora.r, train=False)
    training_args = native.TrainingArguments(
        output_dir=str(checkpoint.parent), bf16=True, report_to=[]
    )
    icae = native.ICAE(model_args, training_args, lora, mean_resizing=False)
    icae.load_adapter_weights(checkpoint)
    _cast_icae_adapters(icae)
    return icae.to(device)


class AdapterICAE(nn.Module):
    """共享 ICAE Writer 和 Reader 基座，并在重算时恢复各自的 adapter。"""

    def __init__(self, icae, train_mode, reader_lora_r, reader_lora_alpha):
        super().__init__()
        self.icae = icae
        self.train_mode = train_mode
        if train_mode == "joint_unfreeze":
            _add_reader_adapter(icae, reader_lora_r, reader_lora_alpha)
        _cast_icae_adapters(icae)
        icae.requires_grad_(False)
        if train_mode != "projector_only":
            for parameter in _adapter_parameters(icae, "default").values():
                parameter.requires_grad_(True)
        if train_mode == "joint_unfreeze":
            for parameter in _adapter_parameters(icae, "reader").values():
                parameter.requires_grad_(True)

        self._lora_layers = tuple(
            layer for layer in icae.icae.modules() if isinstance(layer, LoraLayer)
        )
        self._active_adapters = ["default"]
        self._base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False,
                "context_fn": self._checkpoint_contexts,
            }
        )

    @property
    def _base(self):
        return self.icae.icae.get_base_model()

    def train(self, mode=True):
        super().train(mode)
        if self.train_mode == "projector_only":
            self.icae.eval()
        return self

    @contextmanager
    def _use_adapters(self, adapter_names):
        previous = self._active_adapters
        if adapter_names == previous:
            yield
            return
        # PEFT 的 set_adapter 会改变 requires_grad，这里保持 DDP 注册的参数状态。
        self._active_adapters = adapter_names
        for layer in self._lora_layers:
            layer._active_adapter = adapter_names
        try:
            yield
        finally:
            self._active_adapters = previous
            for layer in self._lora_layers:
                layer._active_adapter = previous

    def _checkpoint_contexts(self):
        return nullcontext(), self._use_adapters(self._active_adapters)

    def _hidden(self, embeddings, mask):
        return self._base.model(
            inputs_embeds=embeddings,
            attention_mask=mask,
            position_ids=mask.long().cumsum(dim=1).sub_(1).clamp_min_(0),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state

    def encode_segments(self, input_ids, document_lengths):
        """按正文和段顺序返回 Writer 的原始记忆槽。"""
        icae = self.icae
        segments = []
        for document in input_ids.split(document_lengths):
            width = math.ceil(len(document) / icae.compute_num_segments(len(document)))
            segments.extend(document.split(width))
        padded = pad_sequence(
            segments, batch_first=True, padding_value=icae.pad_token_id, padding_side="left"
        )
        writer_ids = torch.cat((padded, icae.append_sequence.expand(len(segments), -1)), dim=1)
        writer_grad = torch.no_grad() if self.train_mode == "projector_only" else nullcontext()
        with writer_grad:
            hidden = self._hidden(
                icae.tokens_to_embeddings(writer_ids), writer_ids.ne(icae.pad_token_id)
            )
        return hidden[:, -icae.mem_size :]

    def _answer_loss(self, hidden, labels, reader_mask):
        targets = labels[:, 1:]
        supervised = targets.ne(-100) & reader_mask[:, 1:]
        rows, positions = supervised.nonzero(as_tuple=True)
        activations, targets = hidden[rows, positions], targets[rows, positions]
        # PAD 是首个扩展 ID，交叉熵归一化只覆盖基座词表。
        head = self._base.lm_head
        vocab_size = self.icae.pad_token_id
        weights = head.weight[:vocab_size]
        bias = head.bias[:vocab_size] if head.bias is not None else None
        if activations.device.type == "cuda":
            cce = import_module("cut_cross_entropy")
            losses = cce.linear_cross_entropy(
                activations, weights, targets, bias=bias, reduction="none", impl="cce_exact"
            )
        else:
            losses = F.cross_entropy(
                F.linear(activations, weights, bias).float(), targets, reduction="none"
            )
        return (losses / supervised.sum(dim=1)[rows]).sum() / labels.size(0)

    def save_checkpoint(self, directory):
        """按训练模式保存 Writer 和 Reader 的适配器参数。"""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for role, adapter_name in self._trained_adapters():
            weights = {
                name: parameter.detach().cpu().contiguous()
                for name, parameter in _adapter_parameters(self.icae, adapter_name).items()
            }
            save_file(weights, str(directory / f"{role}_adapter.safetensors"))

    def _trained_adapters(self):
        if self.train_mode != "projector_only":
            yield "writer", "default"
        if self.train_mode == "joint_unfreeze":
            yield "reader", "reader"


class AntiBiasICAE(AdapterICAE):
    """在 ICAE 的 Writer 槽位与 Reader 输入之间插入防偏投影器。"""

    def __init__(
        self, icae, projector, train_mode="projector_only", reader_lora_r=16, reader_lora_alpha=32
    ):
        if train_mode not in {"projector_only", "encoder_projector", "joint_unfreeze"}:
            raise ValueError(f"unsupported train mode: {train_mode}")
        if (projector.config.hidden_size, projector.config.mem_size) != (icae.dim, icae.mem_size):
            raise ValueError("projector shape must match ICAE writer slots")
        super().__init__(icae, train_mode, reader_lora_r, reader_lora_alpha)
        self.projector = projector.to(device=icae.memory_token_embed.weight.device)
        if self.projector.mlp is not None:
            self.projector.mlp.bfloat16()
        self.train()

    @classmethod
    def from_pretrained(
        cls,
        model_path,
        base_checkpoint,
        device="cuda",
        train_mode="projector_only",
        reader_lora_r=16,
        reader_lora_alpha=32,
        **projector_options,
    ):
        """加载已有 Qwen3-ICAE 微调权重并初始化投影器。"""
        icae = _load_icae(model_path, base_checkpoint, device)
        config = ProjectorConfig(hidden_size=icae.dim, mem_size=icae.mem_size, **projector_options)
        vocab_stats = ()
        if config.proj_mode in {"vocab_align", "whiten_scale", "whiten_iso"}:
            weight = icae.icae.get_base_model().get_input_embeddings().weight[: icae.pad_token_id]
            vocab_stats = compute_vocab_direction_stats(weight, config.proj_eps)
        projector = DecoupledAntiBiasProjector(config, *vocab_stats)
        return cls(icae, projector, train_mode, reader_lora_r, reader_lora_alpha)

    def _read(self, embeddings, mask):
        adapter_names = ["reader"] if self.train_mode == "joint_unfreeze" else []
        with self._use_adapters(adapter_names):
            if self.training and self.train_mode == "projector_only":
                # 仅启用 Reader 层的 checkpoint 包装，保持冻结子模块的 eval 状态。
                layers = self._base.model.layers
                for layer in layers:
                    layer.training = True
                try:
                    return self._hidden(embeddings, mask)
                finally:
                    for layer in layers:
                        layer.training = False
            return self._hidden(embeddings, mask)

    def forward(self, input_ids, document_lengths, segment_doc_ids, prompt_answer_ids, labels):
        """投影 Writer 槽位并计算按答案等权聚合的 Reader 损失。"""
        icae = self.icae
        raw_slots = self.encode_segments(input_ids, document_lengths)
        projected, iso_loss, stats = self.projector(raw_slots, segment_doc_ids)
        embeddings = icae.tokens_to_embeddings(prompt_answer_ids)
        slots = prompt_answer_ids.eq(icae.vocab_size)
        embeddings[slots] = projected.flatten(0, 1).to(embeddings)
        reader_mask = prompt_answer_ids.ne(icae.pad_token_id)
        hidden = self._read(embeddings, reader_mask)

        task_loss = self._answer_loss(hidden, labels, reader_mask)
        loss = task_loss + self.projector.config.proj_iso_weight * iso_loss
        return {"loss": loss, "task_loss": task_loss, "iso_loss": iso_loss, "stats": stats}

    def save_checkpoint(self, directory):
        save_projector(Path(directory), self.projector)
        super().save_checkpoint(directory)

    def load_checkpoint(self, directory):
        """将同一训练范式的 checkpoint 加载至现有模型。"""
        directory = Path(directory)
        expected_roles = {role for role, _ in self._trained_adapters()}
        for role in ("writer", "reader"):
            if (directory / f"{role}_adapter.safetensors").is_file() != (role in expected_roles):
                raise ValueError(
                    f"{directory}: {role} adapter files do not match {self.train_mode}"
                )
        projector = load_projector(directory, device=self.icae.memory_token_embed.weight.device)
        if projector.config != self.projector.config:
            raise ValueError(f"{directory}: projector configuration does not match the model")
        self.projector.load_state_dict(projector.state_dict(), strict=True)
        load_icae_adapters(self.icae, directory)
