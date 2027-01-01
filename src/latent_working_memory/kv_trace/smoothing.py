"""同一次问题前向，分开测量平滑对选位、各列副本和归属的贡献。"""

from functools import partial

import torch

from . import short_read
from .budgets import assignment_solver, support_coverage
from .decoding import greedy_ids
from .demand import gather_heads, prepare
from .factors import fixed_support_masks
from .localize import index_sets, retained
from .musique import qa_parser, record, run_qa


def propagate(pooled, lengths, gamma):
    # P 在固定提示和左侧 padding 中为零。初始四个非 padding 位置不向后传播。
    n = pooled.size(-1)
    t = torch.arange(n, device=pooled.device)
    allowed = t[None] >= (n - lengths[:, None] + 4)
    decay = gamma ** t.double()
    if decay[-1] < torch.finfo(decay.dtype).tiny:
        raise ValueError("正文过长")
    result = torch.empty_like(pooled)
    for layer, dest in zip(pooled, result, strict=True):
        x = (layer / decay).masked_fill_(~allowed[:, None], 0)
        dest.copy_((x.cummax(-1).values * decay).float().maximum(layer))
    ref = pooled[0, 0, 0].double().tolist()
    for i in range(n - int(lengths[0]) + 5, n):
        ref[i] = max(ref[i], gamma * ref[i - 1])
    if not torch.isfinite(result).all() or not torch.allclose(
        result[0, 0, 0], result.new_tensor(ref), atol=0, rtol=2e-6
    ):
        raise ValueError("AFTERGLOW 前向传播与逐词元递推不符")
    return result


def selections(native, weights, solve, directions):
    seen = set()
    for first, other in directions:
        orig = native[first]
        src = weights[first]
        pairs = fixed_support_masks(src.size(-1), orig, src, weights[other], solve)
        membership = torch.zeros_like(src, dtype=torch.bool).scatter_(-1, orig, True)
        for tag, (left, right, columns, moved) in zip((first, other), pairs, strict=True):
            for end, idx in ((first, left), (other, right)):
                name = first + tag + end
                if name in seen:
                    continue
                seen.add(name)
                displaced = (~membership.gather(-1, idx)).float().mean((0, 2, 3))
                yield (
                    name,
                    idx,
                    torch.stack(
                        [
                            *(retained(score, idx).sum(0) for score in weights.values()),
                            (columns > 0).float().sum(-1).mean(0),
                            displaced,
                            moved if end != tag else torch.zeros_like(moved),
                        ],
                        -1,
                    ),
                )


def readout(tokenizer, model, state, limit, k, masks, fields):
    rows, cache, mask, q, qm, lengths, start, eligible = state
    offsets = mask.size(1) - lengths
    slots = start.size(-1) + k
    visible = mask.new_ones((len(rows), slots))
    verify = not short_read.capture.cache_info().misses
    for name, idx, measures in masks:
        keep = torch.cat((start, idx), -1)
        if (keep[..., 1:] <= keep[..., :-1]).any():
            raise ValueError(f"选位包含指令或重复位置 {name}")
        past = gather_heads(cache, keep)
        ids, done = short_read.greedy_ids(model, past, visible, q, qm, lengths, limit)
        if verify and (ids, done) != greedy_ids(model, past, visible, q, qm, lengths, limit):
            raise ValueError(f"短前缀图与原生读出不同 {name}")
        del past
        texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
        record(rows, name, [s.strip() for s in texts], done, [slots] * len(rows))
        support_coverage(rows, name, idx, eligible, offsets)
        for row, stats in zip(rows, measures.tolist(), strict=True):
            row["results"][name].update(zip(fields, stats, strict=True))
    return rows


def evaluate(tokenizer, model, batch, limit, seed, solve, k, gamma):
    *state, raw, pooled = prepare(model, batch)
    eligible = state[-1]
    lengths = state[5]
    weights = {"A": raw, "P": pooled, "F": propagate(pooled, lengths, gamma)}
    native = {rule: index_sets(x, eligible, k)[0] for rule, x in weights.items()}
    masks = selections(native, weights, solve, ("AP", "PA", "PF", "FP"))
    fields = ("attention", "pooled", "forward", "support", "changed", "swaps")
    return readout(tokenizer, model, state, limit, k, masks, fields)


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--solver", required=True)
    args = parser.parse_args()
    if args.prompt != "short" or args.limit != 32:
        parser.error("使用 MuSiQue 短回答协议")
    if args.split == "train" and (args.count, args.seed) != (192, 82201):
        parser.error("初筛使用相同的 192 道训练题")
    args.budget = 64
    args.gamma = 0.95
    run_qa(
        args,
        "smoothing",
        partial(evaluate, solve=assignment_solver(args.solver), k=args.budget, gamma=args.gamma),
    )


if __name__ == "__main__":
    main()
