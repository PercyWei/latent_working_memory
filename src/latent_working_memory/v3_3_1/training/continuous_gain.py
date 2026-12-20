"""连续收益版的回答质量、证据收齐边界和多成本诊断。"""

import torch
import torch.distributed as dist

from ..config import QA_LENGTHS
from ..losses import expansion_gains


DIAGNOSTIC_COSTS = (0.01, 0.02, 0.03, 0.05, 0.10)


@torch.no_grad()
def saturated_quality(exact, answer_nll, length):
    """完整命中时饱和为 1，否则取标准答案（含 EOS）的逐 token 概率几何平均。"""
    return torch.where(exact, 1.0, (-answer_nll.float() / length).exp())


def can_expand_after_coverage(model, memory, expanded, t):
    if t + 1 >= model.config.model.expansion.max_rounds:
        return False
    return any(model._permitted(memory, expanded, j) for j in range(len(memory.token_ids)))


@torch.no_grad()
def gain_diagnostics(trajectories, capacity, max_rounds, device):
    """各 rank 参与轨迹收集，仅由记录结果的 rank 0 计算多成本统计。"""
    # 每行存放类型、长度、收齐时的停机判断（-1 表示无监督）及实际各轮质量。
    local = torch.full((capacity, 3 + max_rounds), -1.0, device=device)
    for i, (kind, length, quality, covered_stop) in enumerate(trajectories):
        local[i, 0] = int(kind == "singlehop")
        local[i, 1] = QA_LENGTHS.index(length)
        if covered_stop is not None:
            local[i, 2] = covered_stop
        local[i, 3:3 + len(quality)] = quality
    if dist.is_initialized() and dist.get_world_size() > 1:
        gathered = local.new_empty((len(local) * dist.get_world_size(), local.size(1)))
        dist.all_gather_into_tensor(gathered, local)
        if dist.get_rank() != 0:
            return {}
        local = gathered
    rows = local.cpu()
    rows = rows[rows[:, 0] >= 0]
    if not len(rows):
        return {}
    quality = rows[:, 3:]
    covered = rows[:, 2] >= 0
    valid = quality[:, 1:] >= 0
    result = {"samples": len(rows), "covered_count": int(covered.sum())}
    if covered.any():
        result["covered_stop_rate"] = rows[covered, 2].mean().item()
    groups = {"singlehop": rows[:, 0] == 1, "multihop": rows[:, 0] == 0}
    groups.update({length: rows[:, 1] == i for i, length in enumerate(QA_LENGTHS)})
    group_masks = {key: valid & group[:, None] for key, group in groups.items() if group.any()}
    result["decisions_by_round"] = {f"r{t}": int(mask.sum()) for t, mask in enumerate(valid.T)}
    result["decisions_by_group"] = {key: int(mask.sum()) for key, mask in group_masks.items()}
    costs = torch.tensor(DIAGNOSTIC_COSTS)[:, None, None]
    for cost, gains in zip(DIAGNOSTIC_COSTS, expansion_gains(quality, costs), strict=True):
        observed = gains[valid]
        if not len(observed):
            break
        positive = gains > 0
        p10, p50, p90 = torch.quantile(observed, torch.tensor([0.1, 0.5, 0.9])).tolist()
        result[f"{cost:.2f}"] = {
            "decisions": len(observed), "mean": observed.mean().item(),
            "p10": p10, "p50": p50, "p90": p90,
            "positive_rate": positive[valid].float().mean().item(),
            "positive_weight": observed.clamp_min(0).sum().item(),
            "negative_weight": (-observed).clamp_min(0).sum().item(),
            "positive_rate_by_round": {
                f"r{t}": positive[mask, t].float().mean().item()
                for t, mask in enumerate(valid.T) if mask.any()
            },
            "positive_rate_by_group": {
                key: positive[mask].float().mean().item()
                for key, mask in group_masks.items() if mask.any()
            },
        }
    return result
