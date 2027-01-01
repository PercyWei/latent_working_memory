"""在同一份预填上交叉问题可见性、预算和层内置换。"""

import ctypes
from functools import partial
import json
from pathlib import Path
import random

import torch

from .decoding import greedy
from .demand import gather_heads, measure_coverage, prepare_prefix, question_scores
from .localize import index_sets, retained
from .musique import qa_parser, record, run_qa
from .replay import replay_scores


def permutations(rows, layers, heads, seed, device):
    # 每一层独立均匀抽取无固定点置换。对同一题，预算和评分来源均共用。
    order = []
    for row in rows:
        rng = random.Random(str(seed) + "/" + row["id"])
        per_layer = []
        for _ in range(layers):
            while True:
                perm = rng.sample(range(heads), heads)
                if all(i != h for i, h in enumerate(perm)):
                    per_layer.append(perm)
                    break
        order.append(per_layer)
    return torch.tensor(order, device=device).transpose(0, 1)[..., None]


def variants(head, shift, order, profile):
    yield "head", head
    yield "swap", shift
    if head.size(-1) <= 256:
        yield "random", head.gather(2, order.expand_as(head))
    if head.size(-1) == 256:
        for name in ("sensitive", "control"):
            idx = head.clone()
            selected = profile[name]
            idx[selected] = shift[selected]
            yield name, idx


def assignment_solver(path):
    solve = ctypes.CDLL(path).assign_positions
    solve.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        *([ctypes.c_int] * 4),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    solve.restype = ctypes.c_int
    return solve


def crossed(native, scores, solve, support=False):
    # 每个位置最多可分给一个头一次。C++ 求解器按列数、行数和对偶势核对最优性。
    layers, batch, h, n = scores.shape
    k = native.size(-1)
    copies = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, native, True)
    counts = copies.sum(2, dtype=torch.int32).cpu().contiguous()
    weight = scores.float().cpu().contiguous()
    result = torch.empty(native.shape, dtype=torch.long, device="cpu")
    failed = solve(
        weight.data_ptr(), counts.data_ptr(), layers * batch, h, n, k, result.data_ptr(), support
    )
    if failed:
        raise ValueError(f"分配的可行性或最优性核对失败 {failed}")
    idx = result.to(native.device)
    if (idx[..., 1:] <= idx[..., :-1]).any():
        raise ValueError("同一头内发生重复或乱序")
    return idx, (~copies.gather(-1, idx)).float().mean((0, 2, 3))


def batch_replay(tokenizer, model, cache, mask, contexts, header, probe_batch):
    # 复述的长后缀单独分批。每条使用自己的正文起点和分块边界。
    by_part = []
    for a in range(0, len(contexts), probe_batch):
        sl = slice(a, a + probe_batch)
        part = [(k[sl], v[sl]) for k, v in cache]
        by_part.append(replay_scores(tokenizer, model, part, mask[sl], contexts[sl], header))
    return torch.cat(by_part, dim=1)


def evaluate(tokenizer, model, batch, limit, seed, budgets, profile, probe_batch, solve):
    rows, cache, mask, q, qm, lengths, start, eligible = prepare_prefix(model, batch)
    if (eligible.sum(-1) < max(budgets)).any():
        raise ValueError("正文短于最大预算")
    contexts = [x for _, x, _ in batch]
    replay = batch_replay(tokenizer, model, cache, mask, contexts, start.size(-1), probe_batch)
    unseen = {k: index_sets(replay, eligible, k)[:2] for k in budgets}
    # 只有在固定了所有问题不可见选位后，才运行真实问题的评分前向。
    raw, question = question_scores(model.model, cache, mask, qm, eligible, input_ids=q)
    order = permutations(rows, len(cache), start.size(2), seed, q.device)
    pred, done = greedy(model, tokenizer, cache, mask, q, qm, lengths, limit)
    record(rows, "full", pred, done, lengths.tolist())
    offsets = mask.size(1) - lengths
    for mode, weights in (("question", question), ("replay", replay)):
        for budget in budgets:
            head, shift = (
                unseen[budget] if mode == "replay" else index_sets(weights, eligible, budget)[:2]
            )
            expected = head.flatten(2).sort(-1).values
            width = start.size(-1) + budget
            visible = mask.new_ones((len(rows), width))
            views = dict(variants(head, shift, order, profile))
            if budget <= 256:
                alternate = replay if mode == "question" else question
                views["cross"], changed = crossed(head, alternate, solve)
            for kind, idx in views.items():
                if not torch.equal(expected, idx.flatten(2).sort(-1).values):
                    raise ValueError("变更了逐层位置副本数")
                name = f"{mode}_{budget}_{kind}"
                past = gather_heads(cache, torch.cat((start, idx), -1))
                pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
                record(rows, name, pred, done, [width] * len(rows))
                del past
                if kind == "cross":
                    for row, value in zip(rows, changed.tolist(), strict=True):
                        row["results"][name]["changed"] = value
                if kind in ("head", "cross") and budget <= 256:
                    for source, w in (("question", question), ("replay", replay)):
                        fraction = retained(w, idx).sum(0)
                        for row, x in zip(rows, fraction.tolist(), strict=True):
                            row["results"][name][source + "_fraction"] = x
                if kind == "head":
                    measure_coverage(rows, name, weights, idx, offsets, {})
                    flat = idx.transpose(0, 1).reshape(len(rows), -1)
                    picked = torch.zeros_like(eligible).scatter_(-1, flat, True).cpu()
                    for row, c, off in zip(rows, picked, offsets.tolist(), strict=True):
                        spans = [row["starts"][d : d + 2] for d in sorted(set(row["support"]))]
                        support = torch.cat([c[off + a : off + b] for a, b in spans])
                        row["results"][name].update(
                            support_union=float(support.float().mean()),
                            all_support=bool(support.all()),
                        )
                for row, attention in zip(rows, retained(raw, idx).sum(0).tolist(), strict=True):
                    row["results"][name]["attention"] = attention
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--probe-batch", type=int, required=True)
    parser.add_argument("--solver", required=True)
    args = parser.parse_args()
    args.profile = json.loads(args.profile.read_text())
    if (args.prompt, args.limit, args.model) != (
        "short",
        32,
        args.profile["model"],
    ):
        raise ValueError("需要固定的短回答设置")
    if args.split == "train" and (args.seed, args.count) != (82201, 192):
        raise ValueError("探索须沿用问题可见性的 192 道训练题")
    args.budgets = [64, 256] if args.split == "train" else [64, 256, 512]
    solve = assignment_solver(args.solver)
    run_qa(
        args,
        "budget-visibility",
        partial(
            evaluate,
            budgets=args.budgets,
            profile=args.profile,
            probe_batch=args.probe_batch,
            solve=solve,
        ),
    )


if __name__ == "__main__":
    main()
