"""各阶段监督目标。logits 的每一行已与要预测的词元对齐。"""

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def chunked_cross_entropy(hidden, labels, lm_head, reduction="mean", chunk_size=512):
    """分块投影到词表，反传时重算每块 logits。"""
    count = len(hidden)
    if not count:
        return hidden.new_zeros(())
    if count <= chunk_size:
        return F.cross_entropy(lm_head(hidden).float(), labels, reduction=reduction)

    def loss(h_chunk, l_chunk):
        return F.cross_entropy(lm_head(h_chunk).float(), l_chunk, reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    use_checkpoint = torch.is_grad_enabled()
    for start in range(0, count, chunk_size):
        h_chunk = hidden[start : start + chunk_size]
        l_chunk = labels[start : start + chunk_size]
        part = (
            checkpoint(loss, h_chunk, l_chunk, use_reentrant=False)
            if use_checkpoint
            else loss(h_chunk, l_chunk)
        )
        total = total + part
    return total / count if reduction == "mean" else total


def token_cross_entropy(logits, labels):
    """对齐后的监督 token 取均值，忽略标签为 -100 的位置。"""
    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1))


def answer_nll(logits, labels):
    """答案序列的负对数似然，按目标 token 求和。"""
    return F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum"
    )


@torch.no_grad()
def expansion_gains(quality, cost):
    """最后一维为轮次，计算真实后继中的最大净收益。"""
    rounds = torch.arange(quality.size(-1), device=quality.device)
    utility = quality.float() - cost * rounds
    best_future = utility[..., 1:].flip(-1).cummax(-1).values.flip(-1)
    return best_future - utility[..., :-1]


def routing_kl(scores, remaining, loo_scores=None, temperature=1.0):
    """单轮 KL(q || p)。已展开块在 scores 中为 -inf，remaining 仅含未覆盖正例。"""
    indices = torch.tensor(list(remaining), dtype=torch.long, device=scores.device)
    if not indices.numel():
        raise ValueError("routing KL requires an uncovered positive")
    log_p = scores.float().log_softmax(dim=0)[indices]
    values = torch.zeros_like(log_p)
    if loo_scores is not None:
        values = torch.as_tensor(loo_scores, device=scores.device, dtype=log_p.dtype)[indices]
    log_q = (values / temperature).log_softmax(dim=0)
    return (log_q.exp() * (log_q - log_p)).sum()


def routing_or_nll(scores, remaining):
    """命中任一未覆盖证据块的负对数似然。"""
    indices = torch.tensor(list(remaining), dtype=torch.long, device=scores.device)
    if not indices.numel():
        raise ValueError("routing OR-NLL requires an uncovered positive")
    log_p = scores.float().log_softmax(dim=0)[indices]
    return (-log_p.logsumexp(dim=0)).clamp_min(0.0)


def routing_loss(scores, remaining, loss_type="kl", loo_scores=None, temperature=1.0):
    if loss_type == "kl":
        return routing_kl(scores, remaining, loo_scores, temperature)
    if loss_type == "or_nll":
        return routing_or_nll(scores, remaining)
    raise ValueError(f"unknown router loss: {loss_type}")


def halting_loss(halt_logits, halt_targets, pos_weight=1.0):
    logits = halt_logits.float()
    targets = torch.as_tensor(halt_targets, dtype=logits.dtype, device=logits.device)
    return F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=logits.new_tensor(pos_weight)
    )


def collaborative_qa_loss(answer, route, halt, objective):
    return answer + objective.route_weight * route + objective.halt_weight * halt


@torch.no_grad()
def coarse_effective_rank(coarse):
    """每块 m×d 矩阵的奇异值熵有效秩，在块间取平均。全零块的秩记为零。"""
    singular = torch.linalg.svdvals(coarse.float())
    total = singular.sum(dim=-1, keepdim=True)
    p = singular / total.clamp_min(torch.finfo(singular.dtype).tiny)
    ranks = (-torch.special.xlogy(p, p).sum(dim=-1)).exp()
    return ranks.masked_fill(total.squeeze(-1) == 0, 0).mean()


@torch.no_grad()
def inter_chunk_cosine_similarity(coarse):
    """对不同块的均值嵌入计算两两余弦，再取平均。"""
    n = len(coarse)
    if n < 2:
        raise ValueError("inter-chunk cosine requires at least two chunks")
    vectors = F.normalize(coarse.float().mean(dim=1), dim=-1)
    return (vectors.sum(0).square().sum() - vectors.square().sum()) / (n * (n - 1))


@torch.no_grad()
def coarse_diagnostics(coarse):
    """单个文档内逐块去除 token 均值。秩和 RMS 按块平均，余弦按块对平均。"""
    x = coarse.float()
    mean = x.mean(dim=1, keepdim=True)
    residual = x - mean
    return {
        "effective_rank": coarse_effective_rank(x).item(),
        "centered_effective_rank": coarse_effective_rank(residual).item(),
        "mean_rms": mean.square().mean(dim=(1, 2)).sqrt().mean().item(),
        "residual_rms": residual.square().mean(dim=(1, 2)).sqrt().mean().item(),
        "inter_chunk_cos": inter_chunk_cosine_similarity(x).item() if len(x) > 1 else None,
    }
