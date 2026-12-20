"""共享基座的 PEFT 适配。保持原有 backbone 参数路径，重算时按层恢复 LoRA。"""

from contextlib import contextmanager

from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer
from peft.tuners.lora.variants import LoraVariant
from torch import nn
from torch.nn import functional as F


class _ComputeDtypeLoraVariant(LoraVariant):
    """保持 LoRA 权重为 FP32，前向与反传统一按基座输出精度计算。"""

    @staticmethod
    def merge_safe(module, active_adapter, orig_weight):
        return orig_weight + module.get_delta_weight(active_adapter).to(orig_weight.dtype)

    @staticmethod
    def merge_unsafe(module, active_adapter, orig_weight):
        orig_weight.data += module.get_delta_weight(active_adapter).to(orig_weight.dtype)

    @staticmethod
    def unmerge(module, active_adapter, orig_weight):
        return orig_weight.data - module.get_delta_weight(active_adapter).to(orig_weight.dtype)

    @staticmethod
    def forward(module, active_adapter, x, result, **kwargs):
        lora_A = module.lora_A[active_adapter]
        lora_B = module.lora_B[active_adapter]
        dropout = module.lora_dropout[active_adapter]
        scaling = module.scaling[active_adapter]
        dtype = result.dtype
        bias_a = lora_A.bias.to(dtype) if lora_A.bias is not None else None
        bias_b = lora_B.bias.to(dtype) if lora_B.bias is not None else None
        hidden = F.linear(dropout(x.to(dtype)), lora_A.weight.to(dtype), bias_a)
        delta = F.linear(hidden, lora_B.weight.to(dtype), bias_b)
        return result + delta * scaling


class AdapterBackbone(nn.Module):
    """M1 和 M5 共用基座，参数训练状态由训练阶段决定，独立于当前激活的 adapter。"""

    def __init__(self, backbone, lora):
        super().__init__()

        def adapter_config(adapter):
            return LoraConfig(
                r=adapter.rank,
                lora_alpha=adapter.alpha,
                lora_dropout=adapter.dropout,
                target_modules=list(lora.target_modules),
            )

        self.backbone = get_peft_model(backbone, adapter_config(lora.encoder), adapter_name="encoder")
        self._has_decoder_lora = lora.decoder is not None
        if self._has_decoder_lora:
            self.backbone.add_adapter("decoder", adapter_config(lora.decoder))

        self._lora_layers = [
            layer for layer in self.backbone.modules() if isinstance(layer, LoraLayer)
        ]
        variant = _ComputeDtypeLoraVariant()
        for layer in self._lora_layers:
            layer.cast_input_dtype_enabled = False
            for name in layer.lora_A:
                layer.lora_variant[name] = variant
        self._decoder_layer_loras = tuple(
            tuple(layer for layer in block.modules() if isinstance(layer, LoraLayer))
            for block in self.decoder.layers
        )

    @property
    def decoder(self):
        return self.backbone.get_base_model().model

    @property
    def lm_head(self):
        return self.backbone.get_base_model().lm_head

    @property
    def device(self):
        return self.decoder.embed_tokens.weight.device

    def train(self, mode=True):
        super().train(mode)
        # 冻结的写入端在 A/B 保持确定性。只有确实在训练的 LoRA 才采样 dropout。
        for layer in self._lora_layers:
            for name, dropout in layer.lora_dropout.items():
                dropout.train(mode and self._adapter_grad[name])
        return self

    def _adapter_parameters(self, name):
        return [
            p
            for layer in self._lora_layers
            for p in (layer.lora_A[name].weight, layer.lora_B[name].weight)
        ]

    def _restore_adapter_grads(self):
        for name, trainable in self._adapter_grad.items():
            for p in self._adapter_parameters(name):
                p.requires_grad_(trainable)

    def _activate(self, name):
        if self.backbone.active_adapter != name:
            self.backbone.set_adapter(name)
            # PEFT 会冻结另一套 LoRA；两条已构建的计算图反传时仍须能累加叶子梯度。
            self._restore_adapter_grads()

    @contextmanager
    def without_adapters(self):
        try:
            with self.backbone.disable_adapter():
                yield
        finally:
            self._restore_adapter_grads()

    @contextmanager
    def _adapter_scope(self, name: str | None, layer_index: int | None = None):
        # 检查点重算时恢复该计算图的 LoRA 路由，保留叶子的 requires_grad。
        layers = (
            self._decoder_layer_loras[layer_index]
            if layer_index is not None
            else self._lora_layers
        )
        adapter = [name] if name is not None else None
        disabled = adapter is None
        if not layers or all(
            layer._disable_adapters == disabled and (disabled or layer._active_adapter == adapter)
            for layer in layers
        ):
            yield
            return
        saved = [(layer._active_adapter, layer._disable_adapters) for layer in layers]
        for layer in layers:
            if adapter is not None:
                layer._active_adapter = adapter
            layer._disable_adapters = disabled
        try:
            yield
        finally:
            for layer, (active, was_disabled) in zip(layers, saved, strict=True):
                layer._active_adapter = active
                layer._disable_adapters = was_disabled
