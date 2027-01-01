"""问题到来前各头独立预存。用现有投影求可达的固定副本分配和固定集合分配。"""

from functools import partial
from pathlib import Path
import time

import torch

from .budgets import assignment_solver, batch_replay, crossed
from .candidate import score_candidates, select
from .decoding import greedy
from .demand import gather_heads, prepare_prefix
from .localize import index_sets, retained
from .musique import qa_parser, record, run_qa
from .statistics import completed


def independent_store(tokenizer, model, batch, k, probe_batch):
    rows, cache, mask, q, qm, lengths, start, eligible = prepare_prefix(model, batch)
    header = start.size(-1)
    if (eligible.sum(-1) < 2 * k).any():
        raise ValueError("正文不足两倍预算")
    replay = batch_replay(
        tokenizer, model, cache, mask, [x for _, x, _ in batch], header, probe_batch
    )
    idx, code, different = store_indices(replay, eligible, k)
    short = gather_heads(cache, torch.cat((start, idx), -1))
    pos = (idx - (mask.size(-1) - lengths)[None, :, None, None]).int()
    return rows, q, qm, lengths, header, short, pos, code, different


def store_indices(replay, eligible, k):
    rr = index_sets(replay, eligible, k)[0]
    direct = index_sets(replay, eligible, 2 * k)[0]
    base = torch.zeros_like(replay, dtype=torch.bool).scatter_(-1, rr, True)
    pool = torch.zeros_like(base).scatter_(-1, direct, True)
    weights = replay.masked_fill(~pool, -torch.inf).masked_fill_(base, torch.inf)
    idx = select(weights, 2 * k)
    different = (idx != direct).any((0, 2, 3))
    code = base.gather(-1, idx)
    if (code.sum(-1) != k).any():
        raise ValueError("原复述选择不完整")
    return idx, code, different


def reversible(held, extra):
    # 边 a -> b 表示有一个 a 已保留的条目可以交给 b，因为 b 另存了该位置。
    reach = (held.float() @ extra.float().transpose(-2, -1)) > 0
    for h in range(reach.size(-1)):
        reach |= reach[..., h, None] & reach[..., None, h, :]
    mutual = reach & reach.transpose(-2, -1)
    # 某个原条目能换走，当且仅当同一强连通分量内有头已保存它的备选投影。
    movable = held & ((mutual.float() @ extra.float()) > 0)
    possible = held & extra.any(2, keepdim=True)
    return possible, movable


def evaluate(tokenizer, model, batch, limit, seed, k, probe_batch, solve, anchors):
    torch.cuda.synchronize()
    t0 = time.monotonic()
    rows, q, qm, lengths, header, store, positions, code, different = independent_store(
        tokenizer, model, batch, k, probe_batch
    )
    b = len(rows)
    torch.cuda.synchronize()
    t1 = time.monotonic()
    raw, score = score_candidates(model, store, positions, q, qm, lengths, header)
    torch.cuda.synchronize()
    t2 = time.monotonic()

    # 下面的全长张量只记标量、计数或布尔值，不含任何已删的状态。
    pos = positions.long()
    width = int(lengths.max())
    native = pos.gather(-1, select(code.float(), k))
    held = torch.zeros((*pos.shape[:-1], width), device=pos.device, dtype=torch.bool).scatter_(
        -1, native, True
    )
    stored = torch.zeros_like(held).scatter_(-1, pos, True)
    extra = stored & ~held
    copies = held.sum(2)
    # 平滑前后的每头注意力和不超过 1，换位目标每项不超过 1/K。
    # 至多 8 个头，任何带 -16 的分配均劣于可行的非负原配。
    weights = score.new_full(held.shape, -16.0)
    weights.scatter_(-1, pos, score)
    fixed, _ = crossed(native, weights, solve)
    torch.cuda.synchronize()
    t3 = time.monotonic()
    same, _ = crossed(native, weights, solve, support=True)
    weights.scatter_(-1, pos, raw)
    unpooled, _ = crossed(native, weights, solve)
    weights.scatter_(-1, pos, (~code).float() / k)
    far, _ = crossed(native, weights, solve)
    del weights
    possible, movable = reversible(held, extra)
    total = held.sum((0, 2, 3))
    measured = torch.stack(
        (
            possible.sum((0, 2, 3)) / total,
            movable.sum((0, 2, 3)) / total,
            (copies > 0).float().sum(-1).mean(0),
        ),
        1,
    )
    nbytes = sum(z.nbytes for layer in store for z in layer) // b
    for row, (available, reachable, union), changed in zip(
        rows, measured.tolist(), different.tolist(), strict=True
    ):
        row.update(
            alternative=available,
            reachable=reachable,
            native_union=union,
            changed_store=changed,
            store_kv_bytes=nbytes,
            positions_bytes=(positions.nbytes + lengths.nbytes) // b,
            membership_bytes=code.nbytes // b,
            store_seconds=(t1 - t0) / b,
            score_seconds=(t2 - t1) / b,
            assign_seconds=(t3 - t2) / b,
        )
    views = dict(
        RR=native,
        fixed=fixed,
        support=same,
        free=pos.gather(-1, select(score, k)),
        raw=unpooled,
        far=far,
    )
    visible = qm.new_ones((b, header + k))
    first = torch.arange(header, device=q.device).expand(*native.shape[:-1], -1)
    for name, chosen in views.items():
        slots = torch.searchsorted(pos, chosen)
        if not torch.equal(pos.gather(-1, slots.clamp_max(2 * k - 1)), chosen):
            raise ValueError("分配请求了已被移除的投影")
        take = torch.zeros_like(held).scatter_(-1, chosen, True)
        counts = take.sum(2)
        moved = held & ~take
        if name == "support":
            if not torch.equal(counts > 0, copies > 0):
                raise ValueError("改变了原位置集合")
        elif name != "free":
            if not torch.equal(counts, copies) or (moved & ~movable).any():
                raise ValueError("改变了位置副本或移动了不可达条目")
        past = gather_heads(store, torch.cat((first, slots + header), -1))
        amount = sum(z.nbytes for layer in past for z in layer) // b
        pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
        del past
        record(rows, name, pred, done, [header + k] * b)
        measures = torch.stack(
            (
                moved.sum((0, 2, 3)) / total,
                (copies - counts).clamp_min(0).sum((0, 2)) / total,
                (counts > 0).float().sum(-1).mean(0),
                retained(score, slots).sum(0),
                retained(raw, slots).sum(0),
            ),
            1,
        )
        for row, (changed, transferred, unique, w, a) in zip(rows, measures.tolist(), strict=True):
            row["results"][name].update(
                changed=changed,
                moved=transferred,
                unique=unique,
                question_fraction=w,
                attention=a,
                kv_bytes=amount,
            )
    for row in rows:
        r = row["results"]
        for name, ref in anchors[row["id"]].items():
            if name == "free" and row["changed_store"]:
                continue
            if any(r[name][key] != ref[key] for key in ("prediction", "done", "slots")):
                raise ValueError(f"{name} 未复现原独立缓存作答 {row['id']}")
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--solver", required=True)
    args = parser.parse_args()
    if (args.prompt, args.limit) != ("short", 32):
        parser.error("沿用原作答设置")
    if args.split == "train" and (args.seed, args.count) != (82201, 192):
        parser.error("沿用 192 道复述校准题")
    if args.split == "dev" and (args.seed != 127613 or args.count is not None):
        parser.error("沿用完整 dev")
    args.budget = 256
    args.probe_batch = 4
    anchors = {
        row["id"]: {"RR": row["results"]["RR"], "free": row["results"]["solo"]}
        for row in completed(args.baseline)
    }
    args.baseline = str(args.baseline)
    run_qa(
        args,
        "spare",
        partial(
            evaluate,
            k=args.budget,
            probe_batch=args.probe_batch,
            solve=assignment_solver(args.solver),
            anchors=anchors,
        ),
    )


if __name__ == "__main__":
    main()
