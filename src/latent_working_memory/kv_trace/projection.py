"""固定逐头旧投影保留数或逐位置副本，检验两道题对原拥有者的依赖。"""

from functools import partial

import torch

from .budgets import assignment_solver, crossed
from .candidate import select
from .coverage import coverage_solver, frontier, representatives
from .future import paper_parser, run, selection_stats
from .paper_questions import BUDGET


def ranked_subset(weight, allowed, quota):
    # 排名和配额均按头定义，同分时优先原文中更早的词元。
    order = weight.masked_fill(~allowed, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    return order.argsort(-1) < quota


def restore(pos, base, score, keep, width, solve):
    # 首问的全层分数最多为 8。奖励一份原投影的影响大于总分的 1/16。
    # 候选外的一份 -4096 也足以抵消其余最多 2047 份额外奖励。
    weights = score.new_full((*pos.shape[:-1], width), -4096.0)
    weights.scatter_(-1, pos, base.float() + score / 16)
    native = pos.gather(-1, keep)
    chosen, _ = crossed(native, weights, solve)
    idx = torch.searchsorted(pos.contiguous(), chosen)
    if not torch.equal(pos.gather(-1, idx.clamp_max(pos.size(-1) - 1)), chosen):
        raise ValueError("恢复拥有者用到了不存在的投影")
    if not torch.equal(native.flatten(2).sort(-1).values, chosen.flatten(2).sort(-1).values):
        raise ValueError("恢复拥有者改变了逐层每位置份数")
    if (base.gather(-1, idx).sum((2, 3)) < base.gather(-1, keep).sum((2, 3))).any():
        raise ValueError("相同份数下恢复后的原投影数减少")
    return idx


def normalized(score):
    total = score.sum(-1, keepdim=True)
    return score / total.masked_fill(total == 0, 1)


def choose(score, pos, base, replay, width, solve, transport):
    free = select(score, BUDGET)
    _, keep = frontier(score, pos, base, free, [10, 0], solve)
    loc = pos.long()
    _, old = representatives(score, loc, base, width, BUDGET)
    quota = base.gather(-1, keep).sum(-1, keepdim=True)
    replacement = ranked_subset(score, ~base, BUDGET - quota)
    matched = select((ranked_subset(score, base, quota) | replacement).float(), BUDGET)
    earlier = select((ranked_subset(replay, base, quota) | replacement).float(), BUDGET)
    for v in (matched, earlier):
        if not torch.equal(base.gather(-1, v).sum(-1, keepdim=True), quota):
            raise ValueError("原投影保留数没有逐层逐头匹配")
    home = restore(loc, base, score, keep, width, transport)
    first = score.gather(-1, keep).double().sum((2, 3))
    if (score.gather(-1, matched).double().sum((2, 3)) < first - 1e-7).any():
        raise ValueError("仅固定原投影数时首问最优目标降低")
    if (score.gather(-1, home).double().sum((2, 3)) > first + 1e-7).any():
        raise ValueError("固定副本后首问目标高于保全最优解")
    q, r = normalized(score), normalized(replay)
    views = {
        "static": select(base.float(), BUDGET),
        "drop0": keep,
        "matched": matched,
        "earlier": earlier,
        "home": home,
        "quarter": select(q + 0.25 * r, BUDGET),
        "equal": select(q + r, BUDGET),
    }
    out = selection_stats(views, score, pos, old)
    reference = torch.zeros_like(base).scatter_(-1, keep, True)
    for key, idx in views.items():
        stats = torch.stack(
            (
                base.gather(-1, idx).float().mean((0, 2, 3)),
                (~reference.gather(-1, idx)).float().mean((0, 2, 3)),
                replay.gather(-1, idx).sum((0, 2, 3)) / replay.sum((0, 2, 3)),
            ),
            1,
        ).tolist()
        for d, (own, change, mass) in zip(out[key], stats, strict=True):
            d.update(original=own, changed=change, replay=mass, replay_bytes=replay[:, 0].nbytes)
    return views, out


def main():
    parser = paper_parser()
    parser.add_argument("--transport", required=True)
    args = parser.parse_args()
    run(
        args,
        "projection",
        partial(
            choose, solve=coverage_solver(args.solver), transport=assignment_solver(args.transport)
        ),
        dict(transport=args.transport, limits=[10, 0], mix_weights=[0.25, 1.0]),
    )


if __name__ == "__main__":
    main()
