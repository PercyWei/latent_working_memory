"""投影后槽的几何统计。按槽计算方差和配对量，按块统计块间余弦和查询得分。"""

import torch
import torch.nn.functional as F


def _variance_shares(x):
    # 先平移原点，避免常数矩阵因浮点均值舍入而得到非零秩。
    x = x.float() - x[:1].float()
    energy = torch.linalg.svdvals(x - x.mean(0)).square()
    total = energy.sum()
    return energy / total if total > 0 else energy


def _rank(p):
    if not p.numel() or p[0] == 0:
        return 0.0
    return (-torch.special.xlogy(p, p).sum()).exp().item()


def effective_rank(x: torch.Tensor) -> float:
    """中心化后按奇异值平方占比计算熵有效秩。零方差时记为 0。"""
    return _rank(_variance_shares(x))


def common_mode_energy(x: torch.Tensor, ks=(1, 4)) -> dict[str, float]:
    p = _variance_shares(x)
    return {f"cm_top{k}": p[:k].sum().item() for k in ks}


def inter_block_cosine(blocks: list[torch.Tensor]) -> float:
    n = len(blocks)
    if n < 2:
        return 0.0
    means = F.normalize(torch.stack([b.float().mean(0) for b in blocks]))
    similarity = means @ means.T
    return ((similarity.sum() - similarity.trace()) / (n * (n - 1))).item()


def pair_alignment(
    blocks_a: list[torch.Tensor], blocks_b: list[torch.Tensor], indices: list[int]
) -> dict[str, float]:
    """先逐槽配对再平均。范数比为两端槽范数均值之比。"""
    if (
        not indices
        or len(blocks_a) != len(blocks_b)
        or any(
            i < 0 or i >= len(blocks_a) or blocks_a[i].shape != blocks_b[i].shape for i in indices
        )
    ):
        raise ValueError("expected nonempty, aligned slot blocks")
    a, b = (torch.cat([blocks[i] for i in indices]).float() for blocks in (blocks_a, blocks_b))
    return {
        "cos": F.cosine_similarity(a, b, dim=1).mean().item(),
        "norm_ratio": (a.norm(dim=1).mean() / b.norm(dim=1).mean().clamp_min(1e-12)).item(),
    }


def query_statistics(scores, ev_indices, bg_indices):
    values = torch.as_tensor(scores, dtype=torch.float32)
    return values[ev_indices].max().item(), values[bg_indices].quantile(0.5).item()


def document_telemetry(
    blocks_g, blocks_l, ev_indices, query_scores_g=None, query_scores_l=None
) -> dict[str, float]:
    """证据窗与背景分别配对。提供逐块 MaxSim 时报告查询间隔。"""
    bg = [i for i in range(len(blocks_g)) if i not in ev_indices]
    ev = pair_alignment(blocks_g, blocks_l, ev_indices)
    metrics = {
        "ev_cos_GL": ev["cos"],
        "ev_norm_ratio_GL": ev["norm_ratio"],
        "bg_cos_GL": pair_alignment(blocks_g, blocks_l, bg)["cos"],
    }
    for key, blocks, scores in (("G", blocks_g, query_scores_g), ("L", blocks_l, query_scores_l)):
        # 有效秩和公共分量共享一次 SVD。
        p = _variance_shares(torch.cat(blocks))
        metrics[f"erank_{key}"] = _rank(p)
        for k in (1, 4):
            metrics[f"cm_top{k}_{key}"] = p[:k].sum().item()
        metrics[f"inter_block_cos_{key}"] = inter_block_cosine(blocks)
        if scores is not None:
            if len(scores) != len(blocks):
                raise ValueError("expected one query score per block")
            best, median = query_statistics(scores, ev_indices, bg)
            metrics[f"query_margin_{key}"] = best - median
    return metrics
