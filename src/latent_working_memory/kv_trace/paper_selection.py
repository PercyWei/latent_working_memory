"""QASPER 共享文档的原文选位。评分只接触一篇论文，独立于该文的提问。"""

import torch

from latent_working_memory.v3_3_1.prefill import chunk_view_positions
from .demand import gather_heads
from .replay import chunk_scores


def score_paper(model, tok, memory, full):
    n = full[0][0].size(2)
    device = full[0][0].device
    starts = chunk_view_positions(model, memory, set(range(len(memory.token_ids))))
    wrap = int(model.m4.wrap_fine)
    body = [
        starts[j] + wrap + offset
        for j, block in enumerate(memory.token_ids)
        for offset in range(len(block))
    ]
    text = torch.cat(memory.token_ids).tolist()
    if len(text) != len(body) or body[-1] + 1 + wrap != n:
        raise ValueError("原文块与实际预填位置不一致")
    ids = torch.tensor(body, device=device)
    valid = torch.ones((1, n), device=device, dtype=torch.long)
    head = tok.encode("Repeat the previous context:", add_special_tokens=False)
    more = tok.encode("Repeat the previous context starting with", add_special_tokens=False)
    colon = tok.encode(":", add_special_tokens=False)
    # 非正文位置包括系统提示与块标记，全部保留。原始正文仍用完整语境预填的旋转坐标。
    scores = torch.full((len(full), 1, full[0][0].size(1), n), torch.inf, device=device)
    for start in range(0, len(text), 2048):
        intro = head if start == 0 else more + text[start - 8 : start] + colon
        segment = slice(start, start + 2048)
        prompt = intro + text[segment]
        part = chunk_scores(model.backbone.get_base_model(), full, valid, [prompt], [body[segment]])
        if (
            part.size(0) != len(full)
            or not torch.isfinite(part).all()
            or (part.amax(-1) <= 0).any()
        ):
            raise ValueError("未获得完整的正文复述打分")
        scores[..., ids[segment]] = part
    return ids, scores


def rotation(high, heads, equal, device):
    # 每层按实际长度分组。输入只允许同一组内轮换索引。
    mapping = []
    for active in high:
        order = list(range(heads))
        groups = [order.copy()] if equal else [active, [i for i in order if i not in active]]
        for group in groups:
            for h, donor in zip(group, group[-1:] + group[:-1], strict=True):
                order[h] = donor
        if sorted(order) != list(range(heads)):
            raise ValueError("头分配不是置换")
        mapping.append(order)
    return torch.tensor(mapping, device=device)[:, None, :, None]


def hard_views(model, tok, memory, full, soft_length, high):
    """True/False 对应同一份原文的两种保留长度，问题坐标都接在完整文档之后。"""
    ids, scores = score_paper(model, tok, memory, full)
    layers, _, heads, n = scores.shape
    if 2 * sum(map(len, high)) != layers * heads:
        raise ValueError("需要恰好一半的头读取原文")
    protected = n - len(ids)
    count = soft_length - protected
    if not 0 < count < len(ids):
        raise ValueError("软槽等长的原文预算无效")
    # 与逐题等距选位相同的四舍五入规则。
    rank = torch.arange(len(ids) + 1, device=ids.device)
    keep = (rank * count + len(ids) // 2) // len(ids)
    mask = torch.ones(n, device=ids.device, dtype=torch.bool)
    mask[ids] = keep.diff().bool()
    chosen = mask.nonzero().flatten()
    if len(chosen) != soft_length:
        raise ValueError("等距选位长度有误")
    yield "stride", {True: full, False: gather_heads(full, chosen.expand(layers, 1, heads, -1))}

    # 共享完整排序。相同分数保留靠前的原文词元。
    order = scores.argsort(dim=-1, descending=True, stable=True)
    low = order[..., :soft_length].sort(-1).values
    perm = rotation(high, heads, False, ids.device)
    yield "short_replay", {True: full, False: gather_heads(full, low)}
    yield "short_swap", {True: full, False: gather_heads(full, low.gather(2, perm.expand_as(low)))}

    a, b = (n + soft_length + 1) // 2, (n + soft_length) // 2
    perm = rotation(high, heads, a == b, ids.device)
    for swap in (False, True):
        ranking = order.gather(2, perm.expand_as(order)) if swap else order
        large = gather_heads(full, ranking[..., :a].sort(-1).values)
        small = large if a == b else gather_heads(full, ranking[..., :b].sort(-1).values)
        yield "even_swap" if swap else "even_replay", {True: large, False: small}
        del large, small
