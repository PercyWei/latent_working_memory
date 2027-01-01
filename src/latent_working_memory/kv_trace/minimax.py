"""最小化头内任意保序变换的最坏损失，再最大化入选位置的排名分数总和。"""

import ctypes
from functools import partial
from pathlib import Path
import time

import torch

from .budgets import assignment_solver, crossed
from .decoding import greedy_ids
from .demand import gather_heads
from .factors import counts, distractors, ordinal_regret, paired_scores
from .localize import retained
from .musique import qa_parser, record, run_qa


def bound_solver(path):
    bound = ctypes.CDLL(path).minimax_positions
    bound.argtypes = [ctypes.c_void_p, *([ctypes.c_int] * 4), *([ctypes.c_void_p] * 3)]
    bound.restype = ctypes.c_int
    return bound


def minimize(ranked, scores, solve):
    layers, batch, heads, width = scores.shape
    lookup = scores.cpu().contiguous()
    src = ranked.cpu().contiguous()
    dst = torch.empty_like(src)
    radius = torch.empty((layers, batch), dtype=torch.int32)
    start = time.monotonic()
    failed = solve(
        lookup.data_ptr(),
        layers * batch,
        heads,
        width,
        ranked.size(-1),
        src.data_ptr(),
        dst.data_ptr(),
        radius.data_ptr(),
    )
    seconds = time.monotonic() - start
    if failed:
        raise ValueError(f"最小亏空分配或割证明失败 {failed}")
    return dst.to(ranked.device), radius.to(ranked.device), seconds


def evaluate(tokenizer, model, batch, limit, seed, solve, bound, budget):
    rows, cache, mask, q, qm, lengths, start, raw, score_d, score_q, native = paired_scores(
        model, batch, budget, True
    )
    width = mask.size(1)
    slots = start.size(-1) + budget
    visible = mask.new_ones((len(rows), slots))
    for name, target in (("DDQ", score_q), ("QQD", score_d)):
        original = native[name[0]]
        copies = counts(original, width)
        ranked, _ = crossed(original, target, solve)
        limited, radius, seconds = minimize(ranked, target, bound)
        if not torch.equal(counts(ranked, width), copies) or not torch.equal(
            counts(limited, width), copies
        ):
            raise ValueError("逐位置配额不同")
        loss = ordinal_regret(target, copies, ranked, limited)
        prior = torch.tensor(loss, device=mask.device).transpose(0, 1)
        changed = (limited != ranked).any((2, 3))
        if not torch.equal(prior[..., 2], radius) or not torch.equal(
            changed, radius < prior[..., 1]
        ):
            raise ValueError("实际最坏损失与求解器返回值不同，或非必要重排")
        rank_cost = target.gather(-1, ranked).sum((2, 3))
        other_cost = target.gather(-1, limited).sum((2, 3))
        if (other_cost > rank_cost).any():
            raise ValueError("加上约束反而提高排名总分")
        occupied = torch.zeros_like(raw, dtype=torch.bool).scatter_(-1, ranked, True)
        replaced = (~occupied.gather(-1, limited)).float().mean((0, 2, 3))
        for r, costs, swap in zip(rows, loss, replaced.tolist(), strict=True):
            r[name] = dict(regret=costs, changed=swap, solver_seconds=seconds / len(rows))
        for key, idx in (("rank", ranked), ("minimax", limited)):
            keep = torch.cat((start, idx), -1)
            if (keep[..., 1:] <= keep[..., :-1]).any():
                raise ValueError("选位与前缀顺序不符")
            past = gather_heads(cache, keep)
            ids, done = greedy_ids(model, past, visible, q, qm, lengths, limit)
            del past
            results = tokenizer.batch_decode(ids, skip_special_tokens=True)
            tag = key + "_" + name
            record(rows, tag, [s.strip() for s in results], done, [slots] * len(rows))
            mass = retained(raw, idx).sum(0)
            score = retained(target, idx).sum(0)
            for row, a, b in zip(rows, mass.tolist(), score.tolist(), strict=True):
                row["results"][tag].update(attention=a, score=b)
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--donors", required=True)
    parser.add_argument("--solver", required=True)
    args = parser.parse_args()
    if (args.prompt, args.limit, Path(args.donors).name) != (
        "short",
        32,
        "musique_ans_v1.0_train.jsonl",
    ):
        parser.error("固定使用 MuSiQue 训练供体和 32 词元上限")
    if args.split == "train" and (args.seed, args.count) != (82201, 192):
        parser.error("训练题固定为相同的 192 道")
    if args.split == "dev" and args.count is not None:
        parser.error("正式验证只使用完整开发集")
    args.donor_seed = 472901
    args.budget = 64
    run_qa(
        args,
        "minimax",
        partial(
            evaluate,
            solve=assignment_solver(args.solver),
            bound=bound_solver(args.solver),
            budget=args.budget,
        ),
        prepare_queries=partial(distractors, path=args.donors, seed=args.donor_seed),
    )


if __name__ == "__main__":
    main()
