"""先独立预存，再沿递增的最低覆盖要求求每个问题的最优读出。"""

import ctypes
from functools import partial
import time

import torch

from .candidate import score_candidates, select
from .decoding import greedy
from .demand import gather_heads
from .musique import qa_parser, record, run_qa
from .spare import independent_store


def coverage_solver(path):
    solve = ctypes.CDLL(path).coverage_path
    solve.argtypes = (
        [ctypes.c_void_p] * 4
        + [ctypes.c_int] * 3
        + [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    )
    solve.restype = ctypes.c_int
    return solve


def frontier(score, pos, base, free, limits, solve):
    layers, batch, heads, k = free.shape
    arrays = [x.contiguous().cpu() for x in (score, pos, base, free)]
    pct = torch.tensor(limits, dtype=torch.int32)
    out = torch.empty(layers, batch, len(limits), heads, k, dtype=torch.int64)
    failed = solve(
        *(z.data_ptr() for z in arrays),
        layers * batch,
        heads,
        k,
        pct.data_ptr(),
        len(limits),
        out.data_ptr(),
    )
    if failed:
        raise ValueError(f"覆盖下界、最优性或边际代价核验失败 {failed}")
    return out.to(score.device).unbind(2)


def representatives(score, pos, base, width, k):
    # 每个旧位置保留原拥有者中本题得分最高的一份，同分取较小的头号。
    layers, batch, h, _ = pos.shape
    sites = pos.flatten(2)
    best = score.new_full((layers, batch, width), -1.0)
    best.scatter_reduce_(-1, sites, score.masked_fill(~base, -1).flatten(2), "amax")
    winner = base & (score == best.gather(-1, sites).view_as(pos))
    head = torch.arange(h, device=pos.device).view(1, 1, h, 1)
    owner = pos.new_full(best.shape, h)
    owner.scatter_reduce_(-1, sites, torch.where(winner, head, h).flatten(2), "amin")
    anchor = head == owner.gather(-1, sites).view_as(pos)
    if (anchor & ~base).any() or (anchor.sum(-1) > k).any():
        raise ValueError("原位置代表超过配额")
    return select(score.masked_fill(anchor, torch.inf), k), best >= 0


def evaluate(tokenizer, model, batch, limit, seed, k, probe_batch, limits, solve):
    torch.cuda.synchronize()
    t0 = time.monotonic()
    rows, q, qm, lengths, header, store, positions, code, different = independent_store(
        tokenizer, model, batch, k, probe_batch
    )
    torch.cuda.synchronize()
    t1 = time.monotonic()
    _, score = score_candidates(model, store, positions, q, qm, lengths, header)
    free = select(score, k)
    torch.cuda.synchronize()
    t2 = time.monotonic()
    choices = frontier(score, positions, code, free, limits, solve)
    torch.cuda.synchronize()
    t3 = time.monotonic()
    pos = positions.long()
    anchor, old = representatives(score, pos, code, int(lengths.max()), k)
    torch.cuda.synchronize()
    t4 = time.monotonic()
    n = len(rows)
    total = old.sum(-1)
    footprint = sum(z.nbytes for layer in store for z in layer) // n
    for row, changed, support in zip(
        rows, different.tolist(), total.float().mean(0).tolist(), strict=True
    ):
        row.update(
            store_kv_bytes=footprint,
            index_bytes=(positions.nbytes + code.nbytes + lengths.nbytes) // n,
            changed_store=changed,
            old_union=support,
            store_seconds=(t1 - t0) / n,
            score_seconds=(t2 - t1) / n,
            path_seconds=(t3 - t2) / n,
            anchor_seconds=(t4 - t3) / n,
        )
    slots = header + k
    visible = qm.new_ones((n, slots))
    hidx = torch.arange(header, device=q.device).expand(*free.shape[:-1], -1)
    full = torch.zeros_like(code).scatter_(-1, free, True)
    prior = None
    for name, idx, pct in [
        ("free", free, 100),
        *((f"drop{b}", x, b) for b, x in zip(limits, choices, strict=True)),
        ("anchor", anchor, 0),
    ]:
        chosen = pos.gather(-1, idx)
        if (chosen[..., 1:] <= chosen[..., :-1]).any() or (chosen[..., 0] < header).any():
            raise ValueError(f"候选读出越界或重复 {name}")
        taken = torch.zeros_like(old).scatter_(-1, chosen.flatten(2), True)
        missing = (old & ~taken).sum(-1)
        utility = score.gather(-1, idx).double().sum((2, 3))
        if (100 * missing > pct * total).any():
            raise ValueError(f"超出当层丢失上限 {name}")
        if prior is not None and (utility > prior + 1e-7).any():
            raise ValueError(f"收紧可行集后选位目标上升 {name}")
        prior = utility
        past = gather_heads(store, torch.cat((hidx, header + idx), -1))
        kv = sum(z.nbytes for layer in past for z in layer) // n
        pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
        del past
        record(rows, name, pred, done, [slots] * n)
        values = torch.stack(
            (
                (missing / total).mean(0),
                (missing / total).amax(0),
                (~old & taken).float().sum(-1).mean(0),
                utility.sum(0) / score.double().sum((0, 2, 3)),
                (~full.gather(-1, idx)).float().mean((0, 2, 3)),
            ),
            1,
        )
        for row, (lost, worst, extra, retained, changed) in zip(rows, values.tolist(), strict=True):
            row["results"][name].update(
                loss=lost, worst=worst, extra=extra, retained=retained, changed=changed, kv_bytes=kv
            )
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--solver", required=True)
    args = parser.parse_args()
    if args.prompt != "short" or args.limit != 32:
        parser.error("沿用 32 词元短回答协议")
    if args.split == "train" and (args.count, args.seed) != (192, 82201):
        parser.error("使用同一 192 题训练初筛")
    solve = coverage_solver(args.solver)
    args.limits = [20, 10, 5, 0]
    args.budget = 256
    args.probe_batch = 4
    run_qa(
        args,
        "coverage",
        partial(
            evaluate, k=args.budget, probe_batch=args.probe_batch, limits=args.limits, solve=solve
        ),
    )


if __name__ == "__main__":
    main()
