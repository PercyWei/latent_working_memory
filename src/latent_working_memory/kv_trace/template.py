"""在问题到来前用固定作答模板重新分配复述评分选出的各位置副本。"""

from functools import partial
import time

import torch
import torch.nn.functional as F

from .budgets import assignment_solver, batch_replay, crossed
from .decoding import greedy, padded
from .demand import gather_heads, prepare_prefix, question_scores
from .factors import counts, ordinal_regret, rank_scores
from .localize import index_sets, retained
from .minimax import bound_solver, minimize
from .musique import SHORT, qa_parser, record, run_qa


def empty_template(builder, data):
    text = "Question:" + SHORT + builder.parts().suffix
    ids = builder.tokenizer.encode(text, add_special_tokens=False)
    for row, _, _ in data:
        row["template"] = ids


def schedules(
    tokenizer,
    model,
    contexts,
    cache,
    mask,
    header,
    eligible,
    probe,
    budget,
    probe_batch,
    solve,
    bound,
):
    # 固定模板和正文是全部输入。实际问题长度也不进入选位过程。
    if (eligible.sum(-1) < budget).any():
        raise ValueError("正文短于预算")
    torch.cuda.synchronize()
    t0 = time.monotonic()
    replay = batch_replay(tokenizer, model, cache, mask, contexts, header, probe_batch)
    rr = index_sets(replay, eligible, budget)[0]
    torch.cuda.synchronize()
    t1 = time.monotonic()
    u, t = question_scores(
        model.model, cache, mask, torch.ones_like(probe), eligible, input_ids=probe
    )
    torch.cuda.synchronize()
    t2 = time.monotonic()
    rt, _ = crossed(rr, t, solve)
    torch.cuda.synchronize()
    t3 = time.monotonic()
    tt = index_sets(t, eligible, budget)[0]
    rank = rank_scores(replay, eligible)
    blend = rank / rank.sum(-1, keepdim=True) + t / t.sum(-1, keepdim=True)
    mix = index_sets(blend, eligible, budget)[0]
    del blend, rank
    raw, _ = crossed(rr, u, solve)
    blur = F.avg_pool1d(replay.flatten(0, 1), 5, stride=1, padding=2).view_as(replay)
    smooth, _ = crossed(rr, blur, solve)
    del blur, u
    ranked = rank_scores(t, eligible)
    rtr, _ = crossed(rr, ranked, solve)
    robust, radius, seconds = minimize(rtr, ranked, bound)
    copies = counts(rr, mask.size(-1))
    regret = ordinal_regret(ranked, copies, rtr, robust)
    before, after = torch.tensor(regret, device=mask.device).transpose(0, 1)[..., 1:].unbind(-1)
    if (before < after).any() or not torch.equal(after, radius):
        raise ValueError("排名限制未满足")
    policies = {
        "RR": rr,
        "RT": rt,
        "TT": tt,
        "mix": mix,
        "raw": raw,
        "smooth": smooth,
        "rank": rtr,
        "minimax": robust,
    }
    for name, idx in policies.items():
        if name not in ("TT", "mix") and not torch.equal(counts(idx, mask.size(-1)), copies):
            raise ValueError(f"{name} 改动了复述位置的副本数")
    times = dict(replay=t1 - t0, template=t2 - t1, assignment=t3 - t2, minimax=seconds)
    return policies, replay, t, times


def evaluate(tokenizer, model, batch, limit, seed, budget, probe_batch, solve, bound):
    rows, cache, mask, q, qm, lengths, start, eligible = prepare_prefix(model, batch)
    probe, _ = padded([r.pop("template") for r in rows])
    contexts = [x for _, x, _ in batch]
    plans, replay, t, times = schedules(
        tokenizer,
        model,
        contexts,
        cache,
        mask,
        start.size(-1),
        eligible,
        probe,
        budget,
        probe_batch,
        solve,
        bound,
    )
    slots = start.size(-1) + budget
    visible = mask.new_ones((len(rows), slots))
    base = torch.zeros_like(t, dtype=torch.bool).scatter_(-1, plans["RR"], True)
    for row in rows:
        row["selection_seconds"] = {k: v / len(rows) for k, v in times.items()}
        row["probe_length"] = probe.size(1)
    for name, idx in plans.items():
        keep = torch.cat((start, idx), -1)
        if (keep[..., 1:] <= keep[..., :-1]).any():
            raise ValueError("读取顺序有误")
        past = gather_heads(cache, keep)
        amount = sum(x.nbytes for layer in past for x in layer) // len(rows)
        pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
        del past
        record(rows, name, pred, done, [slots] * len(rows))
        measures = torch.stack(
            (
                retained(replay, idx).sum(0),
                retained(t, idx).sum(0),
                (~base.gather(-1, idx)).float().mean((0, 2, 3)),
            ),
            1,
        )
        for row, (rv, tv, d) in zip(rows, measures.tolist(), strict=True):
            row["results"][name].update(replay=rv, template=tv, changed=d, kv_bytes=amount)
    # P72 只在全部条件均已独立作答后观测真实问题。这个前向不参与分配或解码。
    raw, smoothed = question_scores(model.model, cache, mask, qm, eligible, input_ids=q)
    for name, idx in plans.items():
        a = retained(raw, idx).sum(0)
        s = retained(smoothed, idx).sum(0)
        for row, (mass, score) in zip(rows, torch.stack((a, s), 1).tolist(), strict=True):
            row["results"][name].update(attention=mass, question_fraction=score)
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--solver", required=True)
    args = parser.parse_args()
    if (args.prompt, args.limit) != ("short", 32):
        parser.error("模板选位使用原始简答协议")
    if args.split == "train" and (args.seed, args.count) != (82201, 192):
        parser.error("使用原始复述初筛题")
    if args.split == "dev" and (args.seed != 127613 or args.count is not None):
        parser.error("使用原始完整开发集")
    args.budget = 256
    args.probe_batch = 4
    run_qa(
        args,
        "template",
        partial(
            evaluate,
            budget=args.budget,
            probe_batch=args.probe_batch,
            solve=assignment_solver(args.solver),
            bound=bound_solver(args.solver),
        ),
        prepare_queries=empty_template,
    )


if __name__ == "__main__":
    main()
