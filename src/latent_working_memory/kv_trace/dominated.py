"""一次换位，要求每个受影响的头在各自的注意力评分上都严格损失。"""

from functools import partial
from itertools import combinations
import random

import torch

from .decoding import greedy_ids
from .demand import gather_heads, prepare, question_mask
from .edits import check_move, kl, move_scores, readout_gradient
from .localize import first_token_reader, index_sets
from .musique import qa_parser, record, run_qa

POLICIES = ("joint", "heads", "rows", "random")
METRICS = ("raw_drop", "pooled_drop", "common_drop", "group_drop", "logit_drop")


def common_scores(state, key, valid, causal):
    """固定改变层的真实查询，用完整前缀与因果后缀归一化，保留各查询头。"""
    scale, q, keys, _ = state
    b, h = key.shape[:2]
    g = q.size(1) // h
    width = valid.size(1)
    full = torch.cat((key, keys[:, :, -width:]), 2)
    x = q.reshape(b, h, g * width, -1)
    z = (x.float() @ full.float().transpose(-1, -2)).mul_(scale)
    z = z.unflatten(2, (g, width))
    z.masked_fill_(~causal[:, :, None], -torch.inf)
    weight = z.softmax(-1).mul_(valid[:, None, None, :, None]).sum(3)
    weight /= valid.sum(-1)[:, None, None, None]
    z.masked_fill_(~valid[:, None, None, :, None].bool(), 0)
    return weight, z


def constraints(state, key, keep, valid, causal, raw, pooled, pairs):
    """两个接收头中较小的损失，形状 [样本, 头对, 左列, 右列, 指标]。"""
    b, h, k = keep.shape
    weight, z = common_scores(state, key, valid, causal)
    g, width = z.shape[2:4]
    slot = keep.flatten(1)[:, None, None, :]

    def gather(value):
        y = value.gather(-1, slot.expand(-1, h, value.size(2), -1))
        return y.transpose(2, 3).reshape(b, h, h, k, -1).contiguous()

    per_head = gather(weight)
    per_row = gather(z.flatten(2, 3))
    del weight, z

    def minimum(block, value, mask_padding=False):
        a, d = block.unbind(1)
        left = value[:, a, a, :, None] - value[:, a, d, None, :]
        right = value[:, d, d, None, :] - value[:, d, a, :, None]
        left = torch.minimum(left, right)
        if mask_padding:
            left.unflatten(-1, (g, width)).masked_fill_(
                ~valid[:, None, None, None, None, :].bool(), torch.inf
            )
        return left.amin(-1)

    logits = torch.cat([minimum(block, per_row, True) for block in pairs.split(2)], 1)
    return torch.stack(
        (
            minimum(pairs, gather(raw[:, :, None])),
            minimum(pairs, gather(pooled[:, :, None])),
            minimum(pairs, per_head.mean(-1, keepdim=True)),
            minimum(pairs, per_head),
            logits,
        ),
        -1,
    )


def select_layer(state, grad, bank, keep, qm, visible, causal, pairs, raw, pooled, uniform):
    costs, legal, _, logits, inner, s, v, mean, start = move_scores(
        state, grad, bank, keep, qm, visible, pairs
    )
    drops = constraints(state, bank[0], keep, qm, causal, raw, pooled, pairs)
    b, _, k = keep.shape
    rows = torch.arange(b, device=keep.device)
    joint = legal & (drops[..., :3].amin(-1) >= 1e-6)
    heads = joint & (drops[..., 3] >= 1e-7)
    strict = heads & (drops[..., 4] >= 1e-4)
    trials = []
    for allow in (joint, heads, strict):
        trials.append(costs.masked_fill(~allow, torch.inf).flatten(1).argmin(1))
    which = trials[1] // (k * k)
    feasible = heads[rows, which].flatten(1)
    count = feasible.sum(1)
    rank = (count * uniform).long()
    rnd = (feasible.cumsum(1) > rank[:, None]).long().argmax(1)
    trials.append(which * (k * k) + rnd)
    idx = torch.stack(trials, 1)
    selected = costs.flatten(1).gather(1, idx)
    losses = drops.flatten(1, 3).gather(1, idx[..., None].expand(-1, -1, len(METRICS)))
    valid = torch.stack([a.flatten(1).any(1) for a in (joint, heads, strict)], 1)
    valid &= selected[:, :3] < 0
    which = idx // (k * k)
    slot = torch.stack(((idx // k) % k, idx % k), -1)
    recv = pairs[which]
    error, scale = check_move(
        logits, inner, s, v, mean, recv[:, 1], slot[:, 1], selected[:, 1], start
    )
    invalid = valid[:, 1] & (error > 1e-6 + 2e-5 * (scale + selected[:, 1].abs()))
    invalid |= ~torch.isfinite(costs).all((1, 2, 3)) | ~torch.isfinite(losses).all((1, 2))
    return selected, valid, recv, slot, losses, count, invalid


def exchange(keep, layer, batch, pair, pos, offset):
    idx = (layer[:, None], batch[:, None], pair, pos)
    alt = keep.clone()
    alt[idx] = keep[idx].flip(1)
    alt = alt.sort(-1).values
    if (
        not torch.equal(alt.flatten(2).sort(-1).values, keep.flatten(2).sort(-1).values)
        or (alt[..., 1:] <= alt[..., :-1]).any()
    ):
        raise ValueError("交换未保存逐位置副本或引入了头内重复")
    moves = torch.cat((batch[:, None], layer[:, None], pair, keep[idx] - offset[batch, None]), 1)
    return alt, moves


def proposals(states, grads, bank, keep, rows, qm, visible, mask, raw, pooled, lengths, seed):
    layers, b, h, _ = keep.shape
    device = keep.device
    pairs = torch.tensor(list(combinations(range(h), 2)), device=device)
    draws = []
    for row in rows:
        rng = random.Random(f"{seed}/{row['id']}")
        draws.append([rng.random() for _ in range(layers)])
    draws = torch.tensor(draws, dtype=torch.float64, device=device)
    dense, short = question_mask(mask, qm), question_mask(visible, qm)
    choices = [
        select_layer(state, grad, past, native, qm, short, dense, pairs, w, u, draws[:, i])
        for i, (state, grad, past, native, w, u) in enumerate(
            zip(states, grads, bank, keep, raw, pooled, strict=True)
        )
    ]
    cost, valid, heads, slots, losses, count, invalid = (
        torch.stack(f) for f in zip(*choices, strict=True)
    )
    if invalid.any():
        raise ValueError("逐头受限交换的打分非有限或与直接替换不符")
    winner = cost[:, :, :3].masked_fill(~valid, torch.inf).argmin(0)
    active = valid.any(0)
    offset = mask.size(1) - lengths
    for i, name in enumerate(POLICIES):
        j = 1 if name == "random" else i
        batch = active[:, j].nonzero(as_tuple=True)[0]
        layer = winner[batch, j]
        pair = heads[layer, batch, i]
        pos = slots[layer, batch, i]
        alt, moves = exchange(keep, layer, batch, pair, pos, offset)
        trace = [None] * b
        for (item, *move), values, score, size in zip(
            moves.tolist(),
            losses[layer, batch, i].tolist(),
            cost[layer, batch, i].tolist(),
            count[layer, batch].tolist(),
            strict=True,
        ):
            if (
                min(values[:3]) < 1e-6
                or (j >= 1 and values[3] < 1e-7)
                or (j == 2 and values[4] < 1e-4)
            ):
                raise ValueError("未满足选定的逐头注意力约束")
            trace[item] = dict(
                move=move, predicted=score, **dict(zip(METRICS, values, strict=True))
            )
            if j == 1:
                trace[item]["candidates"] = size
        yield name, alt, trace


def evaluate(tokenizer, model, batch, limit, seed, move_seed):
    model.requires_grad_(False)
    rows, bank, mask, q, qm, lengths, prefix, eligible, raw, pooled = prepare(model, batch)
    keep = index_sets(pooled, eligible, 64)[0]
    base = gather_heads(bank, torch.cat((prefix, keep), -1))
    width = prefix.size(-1) + 64
    visible = mask.new_ones((len(rows), width))
    target = first_token_reader(model, q, qm, lengths, mask)(bank)
    read = first_token_reader(model, q, qm, lengths, visible)
    initial, states, grads = readout_gradient(
        model, base, visible, q, qm, lengths, partial(kl, target)
    )
    if not torch.equal(initial, read(base)):
        raise ValueError("梯度前向的首词分布与普通读出不符")
    target = target.double().log_softmax(-1)

    def run(name, past, logp, trace):
        ids, done = greedy_ids(model, past, visible, q, qm, lengths, limit)
        if [tokens[0] for tokens in ids] != logp.argmax(-1).tolist():
            raise ValueError("首词与贪心生成不一致")
        out = tokenizer.batch_decode(ids, skip_special_tokens=True)
        record(rows, name, [s.strip() for s in out], done, [width] * len(rows))
        loss = kl(target, logp.double().log_softmax(-1))
        for r, v, move in zip(rows, loss.tolist(), trace, strict=True):
            r["results"][name].update(kl=v, swap=move)

    run("native", base, initial, [None] * len(rows))
    del base
    for name, idx, trace in proposals(
        states, grads, bank, keep, rows, qm, visible, mask, raw, pooled, lengths, move_seed
    ):
        past = gather_heads(bank, torch.cat((prefix, idx), -1))
        run(name, past, read(past), trace)
        del past
    return rows


@torch.no_grad()
def main():
    args = qa_parser().parse_args()
    if (args.prompt, args.limit) != ("short", 32):
        raise ValueError("固定使用 P6 的短答案设置")
    if args.split == "train" and (args.seed, args.count) != (82201, 192):
        raise ValueError("初筛固定使用 192 题")
    args.budget = 64
    args.move_seed = 581921
    run_qa(args, "dominated", partial(evaluate, move_seed=args.move_seed))


if __name__ == "__main__":
    main()
