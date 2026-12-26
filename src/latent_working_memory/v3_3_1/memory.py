"""单个样本的记忆、当前读取视图和选择性梯度检查点预算。"""

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import math

from torch import Tensor

from .attention import UnitKV


BLOCK_PREFILL_STAGE_ERROR = "Block Attention prefill requires stage_a or later; stage0 uses causal generation"


@dataclass
class ActivationBudget:
    """同一样本的编码、预填和多轮读取共享保留激活的 token × 层数。"""

    layers: int
    remaining: int

    def take(self, tokens: int, units=(), reserve_half=False) -> int:
        # 后缀反传还要保留上下文 KV 和路由打分，按每 16 个上下文 token 折算 1 个完整激活。
        context = sum(unit[0][0].size(2) for unit in units)
        cost = tokens + math.ceil(context / 16)
        if not cost:
            return 0
        # 分块编码和预填给后续多轮短前向留出空间。
        available = self.remaining // 2 if reserve_half else self.remaining
        keep = min(self.layers, available // cost)
        self.remaining -= keep * cost
        return keep


@dataclass
class ContextMemory:
    token_ids: tuple[Tensor, ...]
    system_kv: list[UnitKV]
    coarse_kv: Sequence[UnitKV | None]
    coarse: Tensor | None
    id_lengths: tuple[int, ...]
    explicit: bool
    expanded_kv: OrderedDict[int, UnitKV] = field(default_factory=OrderedDict)
    activation_budget: ActivationBudget | None = None
    expanded_mode: str | None = None
    expanded_chain: tuple[int, ...] = ()
    expanded_with_grad: bool = False

    def clear_expanded(self):
        self.expanded_kv.clear()
        self.expanded_mode = None
        self.expanded_chain = ()
        self.expanded_with_grad = False

    def without_expanded(self) -> "ContextMemory":
        return replace(
            self, expanded_kv=OrderedDict(), expanded_mode=None, expanded_chain=(), expanded_with_grad=False,
        )


@dataclass
class MemoryView:
    units: list[UnitKV]
    remaining: list[int]
    columns: list[int]
    bias: Tensor | None
    rotated_kv: tuple[tuple[Tensor, Tensor], ...] | None = None
