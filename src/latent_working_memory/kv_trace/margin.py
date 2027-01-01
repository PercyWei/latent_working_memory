"""在同一对 KV 头上比较两次交换，较轻者在每一项注意力上的损失至多为一半。"""

from functools import partial
from itertools import combinations
import random

import torch

from .decoding import greedy_ids
from .demand import gather_heads, prepare, question_mask
from .dominated import common_scores, exchange
from .edits import check_move, move_scores, readout_gradient
from .localize import first_token_reader, index_sets
from .musique import qa_parser, record, run_qa

POLICIES = ("bounded", "heavy", "random", "margin", "mass")


def leaders(logp):
    first = logp.argmax(1, keepdim=True)
    second = logp.scatter(1, first, -torch.inf).argmax(1, keepdim=True)
    return torch.cat((first, second), 1)


def gap(logp, ids):
    top = logp.gather(1, ids)
    return top[:, 0] - top[:, 1]


def select_layer(state, gradient, bank, keep, qm, short, dense, pairs, raw, pooled, uniform):
    costs, legal, _, logits, inner, s, v, mean, start = move_scores(
        state, gradient, bank, keep, qm, short, pairs
    )
    b, h, k = keep.shape
    rows = torch.arange(b, device=keep.device)
    # 每个位置的特征依次为全缓存原始与平滑注意力、共同输入下组内所有查询头的平均注意力。
    common, z = common_scores(state, bank[0], qm, dense)
    del z
    fields = torch.cat((raw[:, :, None], pooled[:, :, None], common[..., : raw.size(-1)]), 2)
    pos = keep.flatten(1)[:, None, None, :]
    at = fields.gather(-1, pos.expand(-1, h, fields.size(2), -1))
    at = at.transpose(2, 3).reshape(b, h, h, k, -1)
    a, d = pairs.unbind(1)
    left = at[:, a, a, :, None] - at[:, a, d, None, :]
    right = at[:, d, d, None, :] - at[:, d, a, :, None]
    loss = torch.cat((left, right), -1)
    del left, right
    value = loss.amin(-1).masked_fill_(~legal, -torch.inf)
    # 每对头先独立选取 H。候选集合必须逐项满足 B <= H / 2。
    threshold, heavy = value.flatten(2).max(2)
    limits = loss.flatten(2, 3).gather(2, heavy[:, :, None, None].expand(-1, -1, -1, loss.size(-1)))
    eligible = legal & (threshold[:, :, None, None] >= 1.0e-6)
    eligible &= (loss <= 0.5 * limits.unsqueeze(3)).all(-1)
    best, index = costs.masked_fill(~eligible, torch.inf).flatten(1).min(1)
    selected = index // (k * k)
    offset = selected * k * k
    allowed = eligible[rows, selected].flatten(1)
    count = allowed.sum(1)
    rank = (uniform * count).long()
    trial = (allowed.cumsum(1) > rank[:, None]).long().argmax(1)
    unrestricted, m = costs.masked_fill(~legal, torch.inf).flatten(1).min(1)
    greatest, g = value.flatten(1).max(1)
    indices = torch.stack((index, offset + heavy[rows, selected], offset + trial, m, g), 1)
    recv = pairs[indices // (k * k)]
    slots = torch.stack(((indices // k) % k, indices % k), -1)
    predicted = costs.flatten(1).gather(1, indices)
    drops = loss.flatten(1, 3).gather(1, indices[..., None].expand(-1, -1, loss.size(-1)))
    error, scale = check_move(
        logits, inner, s, v, mean, recv[:, 0], slots[:, 0], predicted[:, 0], start
    )
    invalid = best.isfinite() & (error > 1.0e-6 + 2.0e-5 * (scale + predicted[:, 0].abs()))
    invalid |= ~torch.isfinite(costs).all((1, 2, 3)) | ~torch.isfinite(drops).all((1, 2))
    objective = torch.stack((best, unrestricted, -greatest), 1)
    return objective, predicted, recv, slots, drops, count, invalid


def proposals(states, grads, bank, keep, rows, qm, visible, mask, raw, pooled, lengths, seed):
    layers, b, h, _ = keep.shape
    device = keep.device
    pairs = torch.tensor(list(combinations(range(h), 2)), device=device)
    draws = []
    for row in rows:
        rng = random.Random(f"{seed}/{row['id']}")
        draws.append([rng.random() for _ in range(layers)])
    draws = torch.tensor(draws, dtype=torch.float64, device=device)
    short, dense = question_mask(visible, qm), question_mask(mask, qm)
    choices = [
        select_layer(state, grad, past, native, qm, short, dense, pairs, w, u, draws[:, i])
        for i, (state, grad, past, native, w, u) in enumerate(
            zip(states, grads, bank, keep, raw, pooled, strict=True)
        )
    ]
    objective, predicted, heads, slots, loss, count, invalid = (
        torch.stack(x) for x in zip(*choices, strict=True)
    )
    if invalid.any():
        raise ValueError("候选打分非有限或与直接替换不符")
    values, winner = objective.min(0)
    offset = mask.size(1) - lengths
    for i, name in enumerate(POLICIES):
        j = max(i - 2, 0)
        batch = values[:, j].isfinite().nonzero(as_tuple=True)[0]
        layer = winner[batch, j]
        alt, moves = exchange(
            keep, layer, batch, heads[layer, batch, i], slots[layer, batch, i], offset
        )
        drop = loss[layer, batch, i].unflatten(-1, (2, -1))
        trace = [None] * b
        for (item, *move), delta, scores, size in zip(
            moves.tolist(),
            predicted[layer, batch, i].tolist(),
            drop.tolist(),
            count[layer, batch].tolist(),
            strict=True,
        ):
            trace[item] = dict(move=move, predicted=delta, loss=scores)
            if i == 0:
                trace[item]["candidates"] = size
        yield name, alt, trace


def evaluate(tokenizer, model, batch, limit, seed, budget, move_seed):
    model.requires_grad_(False)
    rows, bank, mask, q, qm, lengths, prefix, eligible, raw, pooled = prepare(model, batch)
    keep = index_sets(pooled, eligible, budget)[0]
    base = gather_heads(bank, torch.cat((prefix, keep), -1))
    width = prefix.size(-1) + budget
    visible = mask.new_ones((len(rows), width))
    read = first_token_reader(model, q, qm, lengths, visible)
    original = read(base)
    top = leaders(original)
    initial, states, grads = readout_gradient(
        model, base, visible, q, qm, lengths, partial(gap, ids=top)
    )
    if not torch.equal(initial, original):
        raise ValueError("反向和普通前向的首词分布不同")

    def run(name, past, logp, trace):
        ids, done = greedy_ids(model, past, visible, q, qm, lengths, limit)
        first = logp.argmax(-1)
        if [tokens[0] for tokens in ids] != first.tolist():
            raise ValueError("首词与贪心生成不一致")
        out = tokenizer.batch_decode(ids, skip_special_tokens=True)
        record(rows, name, [s.strip() for s in out], done, [width] * len(rows))
        for row, delta, flip, move in zip(
            rows, gap(logp, top).tolist(), (first != top[:, 0]).tolist(), trace, strict=True
        ):
            row["results"][name].update(gap=delta, flip=flip, swap=move)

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
    parser = qa_parser()
    args = parser.parse_args()
    if (args.prompt, args.limit) != ("short", 32):
        parser.error("固定使用主实验的短答案协议")
    if args.split == "train" and (args.seed, args.count) != (82201, 192):
        parser.error("训练题初筛沿用相同样本")
    args.budget = 64
    args.move_seed = 660181
    run_qa(args, "margin", partial(evaluate, budget=args.budget, move_seed=args.move_seed))


if __name__ == "__main__":
    main()
