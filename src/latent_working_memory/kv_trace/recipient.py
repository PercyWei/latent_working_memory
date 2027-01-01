"""固定移出与移入的位置及供体头，比较两个受试头的局部换位。"""

import argparse
from functools import partial
from itertools import permutations
import json
from pathlib import Path
import random

import torch

from .decoding import greedy
from .short_read import greedy as compact
from .demand import gather_heads, prepare
from .localize import index_sets, retained
from .longbench import run_longbench
from .musique import record, run_qa


def at(tensor, head_ids, slots):
    # 避免按三元组复制整份前缀。只取 [层,题,三元组,候选位置]。
    linear = head_ids[None, None, :, None] * tensor.size(-1) + slots
    return tensor.flatten(2).gather(-1, linear.flatten(2)).view_as(slots)


def switches(rows, full, head, raw, score, profile, seed):
    levels = profile["levels"]
    current = full[levels]
    indices = head[levels]
    layers, batch, heads, n = current.shape
    slots = head.size(-1)
    device = head.device
    beta = torch.tensor(profile["beta"], device=device, dtype=torch.float64)
    if beta.shape != (layers, heads):
        raise ValueError("校准头数不一致")
    triples = torch.tensor(list(permutations(range(heads), 3)), device=device)
    u, v, p = triples.T
    priority = torch.full((layers, batch, n), 2.0, device=device)
    for b, row in enumerate(rows):
        rng = random.Random(str(seed) + "/" + row["id"])
        g = torch.Generator(device=device).manual_seed(rng.getrandbits(62))
        priority[:, b, -row["length"] :] = torch.rand(
            (layers, row["length"]), generator=g, device=device
        )

    def order(idx, valid):
        ranks = priority[:, :, None].expand(-1, -1, len(triples), -1).gather(-1, idx)
        return idx.gather(-1, ranks.masked_fill(~valid, 2.0).argsort(-1))

    x, y = indices.index_select(2, u), indices.index_select(2, p)
    common = at(current, v, x) & ~at(current, p, x)
    donor = ~at(current, u, y) & ~at(current, v, y)
    d = torch.minimum(common.sum(-1), donor.sum(-1))
    x, y = order(x, common), order(y, donor)
    take = torch.arange(slots, device=device) < d[..., None]
    gain = (beta[:, u] - beta[:, v])[:, None] * d
    allowed = gain > 0
    strict = allowed.clone()
    for signal in (raw, score):
        weight = signal[levels]
        du, dv, dp = [
            (at(weight, h, x) - at(weight, h, y)).masked_fill(~take, 0.0).sum(-1) for h in (u, v, p)
        ]
        # p 的变化方向与 u,v 相反。损失以原始未归一化总量比较。
        for a, b in ((du, dv), (du - dp, dv - dp)):
            strict &= (a > 0) & (b >= 1.02 * a + 1e-6)
    for label, valid in (("free", allowed), ("strict", strict)):
        selected = gain.masked_fill(~valid, -torch.inf).argmax(2)
        active = valid.any(2)
        high, low, pivot = triples[selected].unbind(-1)
        count = d.gather(-1, selected[..., None]).squeeze(-1) * active
        used = torch.arange(slots, device=device) < count[..., None]
        which = selected[:, :, None, None].expand(-1, -1, 1, slots)
        a = x.gather(2, which).squeeze(2)
        b = y.gather(2, which).squeeze(2)
        plan = torch.stack([high, low, pivot, count], -1).transpose(0, 1).tolist()
        for row, choices in zip(rows, plan, strict=True):
            row[label] = [item if item[-1] else None for item in choices]
        previous = None
        for role, recipient in [("sensitive", high), ("control", low)]:
            new = current.clone()
            flat = new.flatten(2)
            for target, pos, value in [
                (pivot, a, True),
                (pivot, b, False),
                (recipient, a, False),
                (recipient, b, True),
            ]:
                key = target[..., None] * n + pos
                flat.scatter_(-1, key, flat.gather(-1, key).masked_fill(used, value))
            if not torch.equal(new.sum(-1), current.sum(-1)) or not torch.equal(
                new.sum(2), current.sum(2)
            ):
                raise ValueError("单头配额或同层位置副本数发生改变")
            removed = (current & ~new).sum(2)
            if not torch.equal(removed.sum(-1), 2 * count):
                raise ValueError("实际改动量不一致")
            if previous is not None:
                prior, moved = previous
                if not torch.equal(removed, moved) or not torch.equal(
                    (prior ^ new).sum((2, 3)), 4 * count
                ):
                    raise ValueError("对照没有严格匹配进出词和供体")
            previous = new, removed
            result = head.clone()
            result[levels] = (
                torch.arange(n, device=device)
                .expand_as(new)
                .masked_fill(~new, n)
                .topk(slots, largest=False, sorted=True)
                .values
            )
            yield label + "_" + role, result


def evaluate(tokenizer, model, batch, limit, seed, budget, profile, position_seed):
    rows, cache, mask, q, qm, lengths, start, eligible, raw, score = prepare(model, batch)
    if (eligible.sum(1) < budget).any():
        raise ValueError("正文短于预算")
    head, _, _ = index_sets(score, eligible, budget)
    native = torch.zeros_like(raw, dtype=torch.bool).scatter_(-1, head, True)
    width = budget + start.size(-1)
    visible = mask.new_ones((len(rows), width))
    variants = switches(rows, native, head, raw, score, profile, position_seed)
    for name, indices in [("head", head), *variants]:
        past = gather_heads(cache, torch.cat((start, indices), -1))
        read = compact if budget == 64 else greedy
        pred, done = read(model, tokenizer, past, visible, q, qm, lengths, limit)
        record(rows, name, pred, done, [width] * len(rows))
        mass = retained(raw, indices).sum(0)
        pooled = retained(score, indices).sum(0)
        changed = (~native.gather(-1, indices)).float().mean((0, 2, 3))
        for row, stats in zip(rows, torch.stack((mass, pooled, changed), 1).tolist(), strict=True):
            row["results"][name].update(
                dict(zip(("attention", "score_mass", "changed"), stats, strict=True))
            )
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--subset", choices=("train", "dev", "hotpotqa", "2wikimqa"), required=True)
    parser.add_argument("--batch", required=True, type=int)
    args = parser.parse_args()
    args.profile = json.loads(args.profile.read_text())
    if args.profile["model"] != args.model:
        raise ValueError("需要相同模型的三循环头分解")
    musique = args.subset in ("train", "dev")
    args.budget = 64 if musique else 256
    args.position_seed = 181019
    readout = partial(
        evaluate, profile=args.profile, budget=args.budget, position_seed=args.position_seed
    )
    if musique:
        args.split = args.subset
        args.seed = 100315
        args.count = 256 if args.split == "train" else None
        args.prompt = "short"
        args.limit = 32
        run_qa(args, "recipient", readout)
    else:
        run_longbench(args, "recipient", partial(readout, seed=None))


if __name__ == "__main__":
    main()
