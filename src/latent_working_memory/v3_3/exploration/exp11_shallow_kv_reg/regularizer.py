"""用明文矩和慢更新的 K 主子空间约束 Reader 的有效记忆槽。"""

from collections.abc import Iterable, Sequence

import torch
from torch import Tensor, distributed as dist, nn
from torch.nn import functional as F

from .target_stats import parse_layers

REG_MODES = ("none", "kv_mean_top4", "kv_mean_only", "v_only", "k_only")
LayerValues = Sequence[Tensor]


class ShallowKVRegularizer(nn.Module):
    """逐层、逐 KV 头维护槽位矩，均值损失沿当前批次直通求导。"""

    def __init__(
        self,
        target_stats: dict,
        reg_mode: str = "kv_mean_top4",
        reg_layers: str | Sequence[int] | None = None,
        ema_decay: float = 0.99,
        basis_update_steps: int = 10,
        eps: float = 1e-6,
    ):
        super().__init__()
        if reg_mode not in REG_MODES:
            raise ValueError(f"unsupported reg_mode: {reg_mode}")
        if not 0 <= ema_decay < 1 or basis_update_steps < 1 or eps <= 0:
            raise ValueError("require 0 <= ema_decay < 1, positive basis_update_steps and eps")
        self.reg_mode = reg_mode
        self.model_type = target_stats["model_type"]
        layers = parse_layers(target_stats["layers"])
        self.reg_layers = layers if reg_layers is None else parse_layers(reg_layers)
        if not set(self.reg_layers).issubset(layers):
            raise ValueError("reg_layers must be covered by target_stats")
        indices = [layers.index(layer) for layer in self.reg_layers]
        self.ema_decay = ema_decay
        self.basis_update_steps = basis_update_steps
        self.eps = eps
        self._step = 0

        shape = target_stats["k_mean_target"].shape
        if len(shape) != 3 or shape[0] != len(layers) or shape[2] < 4:
            raise ValueError("expected [layers, KV heads, head_dim >= 4] K targets")
        for name in (
            "k_mean_target", "v_mean_target", "k_rms_target", "v_rms_target", "k_top4_floor"
        ):
            value = target_stats[name]
            expected = shape if "mean" in name else shape[:2]
            if value.shape != expected or value.dtype != torch.float32 or not value.isfinite().all():
                raise ValueError(f"{name}: expected finite FP32 tensor of shape {expected}")
            self.register_buffer(name, value.detach()[indices])
        mean = self.k_mean_target
        self.register_buffer("k_mean_ema", torch.zeros_like(mean))
        self.register_buffer("v_mean_ema", torch.zeros_like(mean))
        self.register_buffer("k_gram_ema", mean.new_zeros(*mean.shape, mean.size(-1)))
        self.register_buffer("k_top4_basis", mean.new_zeros(*mean.shape, 4))
        self.register_buffer("ema_initialized", torch.tensor(False, device=mean.device))

    @torch.no_grad()
    def update_basis(self) -> None:
        """从 FP64 中心协方差提取主方向，保留旧计算图引用的基不变。"""
        mu = self.k_mean_ema.double()
        cov = self.k_gram_ema.double() - mu.unsqueeze(-1) * mu.unsqueeze(-2)
        vectors = torch.linalg.eigh(cov).eigenvectors
        self.k_top4_basis = vectors[..., -4:].flip(-1).float().contiguous()

    @staticmethod
    def _moments(k_pre_list: LayerValues, v_list: LayerValues) -> tuple[Tensor, ...]:
        k = torch.stack(tuple(k_pre_list)).float()
        k_mean = k.mean(dim=1)
        v_mean = torch.stack([v.float().mean(dim=0) for v in v_list])
        with torch.no_grad():
            gram = torch.einsum("lnhd,lnhe->lhde", k, k) / k.size(1)
        return k, k_mean, v_mean, gram

    @torch.no_grad()
    def init_ema(self, batches: Iterable[tuple[LayerValues, LayerValues]]) -> None:
        """按有效槽数合并预热批次，只在结束后分解一次，不跨进程通信。"""
        count = 0
        for keys, values in batches:
            k, mu, nu, gram = self._moments(keys, values)
            count += k.size(1)
            weight = k.size(1) / count
            self.k_mean_ema.lerp_(mu, weight)
            self.v_mean_ema.lerp_(nu, weight)
            self.k_gram_ema.lerp_(gram, weight)
        if not count:
            raise ValueError("EMA warmup requires valid soft slots")
        self.update_basis()
        self.ema_initialized.fill_(True)
        self._step = 0

    def warmup_ema(self, k_pre_list: LayerValues, v_list: LayerValues) -> None:
        """用单批按层排列的 [槽数, KV 头数, 头维度] 张量初始化。"""
        self.init_ema([(k_pre_list, v_list)])

    @torch.no_grad()
    def _update(self, count: int, mu: Tensor, nu: Tensor, gram: Tensor, step: int | None):
        if dist.is_initialized():
            # 各卡的文档段数可能不同。只归约独立的和，保留本地均值的梯度。
            total = mu.new_tensor(count)
            dist.all_reduce(total)
            sums = [value * count for value in (mu, nu, gram)]
            for value in sums:
                dist.all_reduce(value)
            mu, nu, gram = (value / total for value in sums)
        cold = self._step == 0 and not self.ema_initialized
        weight = 1.0 if cold else 1 - self.ema_decay
        self.k_mean_ema.lerp_(mu, weight)
        self.v_mean_ema.lerp_(nu, weight)
        self.k_gram_ema.lerp_(gram, weight)
        step = self._step + 1 if step is None else step
        if cold or (step != self._step and step % self.basis_update_steps == 0):
            self.update_basis()
            self.ema_initialized.fill_(True)
        self._step = step

    @torch.autocast("cuda", enabled=False)
    def forward(
        self,
        k_pre_list: LayerValues,
        v_list: LayerValues,
        update_ema: bool = True,
        step: int | None = None,
    ) -> dict[str, Tensor | float]:
        """只对有效槽求损失，诊断为各层各头的相对平方误差和能量占比均值。"""
        k, mu, nu, gram = self._moments(k_pre_list, v_list)
        if update_ema and self.training:
            self._update(k.size(1), mu, nu, gram, step)

        k_bar = mu + (self.k_mean_ema - mu).detach()
        v_bar = nu + (self.v_mean_ema - nu).detach()
        k_err = (k_bar - self.k_mean_target).square().sum(-1) / (self.k_rms_target.square() + self.eps)
        v_err = (v_bar - self.v_mean_target).square().sum(-1) / (self.v_rms_target.square() + self.eps)
        k_loss, v_loss = k_err.mean(), v_err.mean()
        zero = k.new_zeros(())
        mean_loss = zero
        if self.reg_mode in ("kv_mean_top4", "kv_mean_only", "k_only"):
            mean_loss = k_loss
        if self.reg_mode in ("kv_mean_top4", "kv_mean_only", "v_only"):
            mean_loss = mean_loss + v_loss

        # 消融时也记录占比，但只有启用 K 子空间惩罚时建立投影的反向图。
        penalize = self.reg_mode in ("kv_mean_top4", "k_only")
        centered = (k if penalize else k.detach()) - self.k_mean_ema[:, None].detach()
        proj = torch.einsum("lnhd,lhdr->lnhr", centered, self.k_top4_basis.detach())
        share = proj.square().sum((1, 3)) / (centered.square().sum((1, 3)) + self.eps)
        top4_loss = F.relu(share - self.k_top4_floor).mean() if penalize else zero
        k_rel, v_rel, top4 = torch.stack((k_loss, v_loss, share.mean())).detach().tolist()
        return {
            "kv_mean_loss": mean_loss,
            "k_top4_loss": top4_loss,
            "k_mean_rel_err": k_rel,
            "v_mean_rel_err": v_rel,
            "k_top4_share": top4,
        }
