"""仅替换当前 Qwen3 实例的训练算子，保留 PEFT 投影、参数名和原生验证路径。"""

from types import MethodType

from liger_kernel.transformers.functional import liger_rms_norm, liger_swiglu
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3RMSNorm


def _rms_norm(self, hidden_states):
    if not self.training:
        return Qwen3RMSNorm.forward(self, hidden_states)
    # Qwen3 在 FP32 下归一化，转回输入精度再乘权重。反向保留上游梯度。
    return liger_rms_norm(
        hidden_states, self.weight, self.variance_epsilon, casting_mode="llama", in_place=False,
    )


def _swiglu(self, x):
    if not self.training:
        return Qwen3MLP.forward(self, x)
    return self.down_proj(liger_swiglu(self.gate_proj(x), self.up_proj(x)))


def enable_liger(decoder, compute):
    """只替换配置选中的 RMSNorm（含 Q/K）或 MLP 中的 SwiGLU。"""
    if compute.use_liger_swiglu and decoder.config.hidden_act != "silu":
        raise ValueError("Liger SwiGLU requires a SiLU backbone")
    for module in decoder.modules():
        if compute.use_liger_rmsnorm and isinstance(module, Qwen3RMSNorm):
            module.forward = MethodType(_rms_norm, module)
        elif compute.use_liger_swiglu and isinstance(module, Qwen3MLP):
            module.forward = MethodType(_swiglu, module)
