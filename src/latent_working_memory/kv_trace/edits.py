"""在每头槽数和每位置副本数均不变时，寻找一个最小的两位置交换。"""

from functools import partial
from itertools import combinations
import random

import torch
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .decoding import greedy_ids, position_ids
from .demand import gather_heads, prepare, question_mask
from .localize import first_token_reader, index_sets, js_divergence, retained
from .musique import qa_parser, record, run_qa


def kl(reference, logp):
    return (reference.exp() * (reference - logp)).sum(-1)


@torch.enable_grad()
def readout_gradient(model, base, visible, q, qm, lengths, objective):
    # 仅后缀隐状态需要梯度，前缀与权重保持冻结。
    backend = "flash_attention_2"
    attention = ALL_ATTENTION_FUNCTIONS[backend]
    states = []
    outputs = []

    def observe(module, query, key, value, attention_mask, **settings):
        result = attention(module, query, key, value, attention_mask, **settings)
        states.append((module.scaling, query.detach(), key.detach(), value.detach()))
        outputs.append(result[0])
        return result

    ALL_ATTENTION_FUNCTIONS[backend] = observe
    try:
        x = model.model.embed_tokens(q).detach().requires_grad_()
        logits = model(
            inputs_embeds=x,
            attention_mask=torch.cat((visible, qm), 1),
            position_ids=lengths[:, None] + position_ids(qm),
            past_key_values=DynamicCache(base),
            use_cache=True,
            logits_to_keep=1,
        ).logits[:, -1]
        logp = logits.float().log_softmax(-1)
        gradients = torch.autograd.grad(objective(logp).sum(), outputs)
    finally:
        ALL_ATTENTION_FUNCTIONS[backend] = attention
    return logp.detach(), states, gradients


def removal(logits, values, start, k):
    """返回原始行均值、分别删去正文各列后的行均值和 log 归一化常数。

    values 是注意力输出梯度与 V 的内积。最大 logit 单独重算，避免 1-p 消减。
    """
    p = logits.softmax(-1)
    mean = (p * values).sum(-1, keepdim=True)
    peak = logits.argmax(-1, keepdim=True)
    reduced = logits.scatter(-1, peak, -torch.inf)
    mass = 1 - p.scatter(-1, peak, 0.0)
    smaller = (mean - p * values) / mass
    smaller.scatter_(-1, peak, (reduced.softmax(-1) * values).sum(-1, keepdim=True))
    logz = logits.logsumexp(-1, keepdim=True) + mass.log()
    logz.scatter_(-1, peak, reduced.logsumexp(-1, keepdim=True))
    sl = slice(start, start + k)
    return (
        mean,
        smaller[..., sl].transpose(2, 3).contiguous(),
        logz[..., sl].transpose(2, 3).contiguous(),
    )


def swap_scores(z, old, new_s, new_v, mean, pairs):
    # 先移除本头的一个位置，再加入另一个头持有的位置。枚举两侧所有独占列的乘积。
    def side(a, b):
        left = old[:, a, :, None, :]
        w = (new_s[:, a, b, None, :, :] - z[:, a, :, None, :]).sigmoid_()
        after = torch.lerp(left, new_v[:, a, b, None, :, :], w)
        return after.sub_(mean[:, a].transpose(2, 3)[:, :, :, None, :]).sum(-1)

    changes = []
    for chunk in pairs.split(4):
        a, b = chunk.unbind(1)
        changes.append(side(a, b) + side(b, a).transpose(-2, -1))
    return torch.cat(changes, 1)


def check_move(logits, values, new_s, new_v, mean, heads, slots, expected, start):
    # 直接在旧分母上换入另一列，再把所有可见位置共同归一化。
    batch = torch.arange(len(slots), device=slots.device)[:, None]
    idx = (start + slots)[..., None, None].expand(-1, -1, logits.size(2), 1)

    def replaced(original, entry):
        added = entry[batch, heads, heads.flip(1), slots.flip(1)]
        return original[batch, heads].scatter(-1, idx, added.unsqueeze(-1))

    y = (replaced(logits, new_s).softmax(-1) * replaced(values, new_v)).sum(-1)
    diff = (y - mean[batch, heads].squeeze(-1)).sum((1, 2))
    return (diff - expected).abs(), mean[batch, heads].abs().sum((1, 2, 3))


def move_scores(state, grad, cache, idx, qm, allowed, pairs):
    scale, q, keys, values = state
    b, h, k = idx.shape
    t, d = qm.size(1), q.size(-1)
    g = q.size(1) // h
    start = keys.size(2) - t - k
    x = q.reshape(b, h, g * t, d).float()
    y = (grad.float() * qm[:, :, None, None]).transpose(1, 2).reshape_as(x)
    logits = (x @ keys.float().transpose(2, 3)) * scale
    logits.unflatten(2, (g, t)).masked_fill_(~allowed[:, :, None], -torch.inf)
    inner = y @ values.float().transpose(2, 3)
    mean, old, z = removal(logits, inner, start, k)
    targets = idx.flatten(1)[:, None, :].expand(-1, h, -1)

    def score(a, v):
        selected = v.gather(2, targets[..., None].expand(-1, -1, -1, d))
        m = a @ selected.float().transpose(2, 3)
        return m.transpose(2, 3).reshape(b, h, h, k, g * t).contiguous()

    new_s = score(x, cache[0]).mul_(scale)
    new_v = score(y, cache[1])
    costs = swap_scores(z, old, new_s, new_v, mean, pairs)
    present = torch.zeros((b, h, cache[0].size(2)), dtype=torch.bool, device=q.device)
    occupied = present.scatter_(-1, idx, True).gather(-1, targets).view(b, h, h, k)
    a, bh = pairs.unbind(1)
    available = (~occupied[:, bh, a, :, None]) & (~occupied[:, a, bh, None, :])
    return costs, available, occupied, logits, inner, new_s, new_v, mean, start


def layer_moves(state, grad, cache, idx, qm, allowed, pairs, uniform):
    costs, available, occupied, logits, inner, new_s, new_v, mean, start = move_scores(
        state, grad, cache, idx, qm, allowed, pairs
    )
    b, _, k = idx.shape
    rows = torch.arange(b, device=idx.device)
    optimum, loc = costs.masked_fill(~available, torch.inf).flatten(1).min(1)
    # 某层所有头共用同一位置集时，无合法交换。
    which = loc // (k * k)
    trial = loc % (k * k)
    heads = pairs[which]
    worst = costs[rows, which].masked_fill(~available[rows, which], -torch.inf).flatten(1).argmax(1)
    source = ~occupied[rows[:, None], heads.flip(1), heads]
    rank = (uniform * source.sum(-1)).long()
    rnd = (source.cumsum(-1) > rank[..., None]).long().argmax(-1)

    def split(code):
        return torch.stack((code // k, code % k), 1)

    chosen = split(trial)
    error, size = check_move(logits, inner, new_s, new_v, mean, heads, chosen, optimum, start)
    possible = available.flatten(1).any(-1)
    invalid = possible & (error > 1e-6 + 2e-5 * (size + optimum.abs()))
    active = possible & (optimum < 0)
    selection = torch.stack((chosen, split(worst), rnd), 1)
    offsets = selection[:, :, 0] * k + selection[:, :, 1]
    predicted = costs[rows, which].flatten(1).gather(1, offsets)
    invalid |= ~torch.isfinite(costs).all((1, 2, 3))
    return heads, selection, predicted, active, invalid


def proposals(states, gradients, cache, head, rows, qm, visible, offsets, seed):
    layers, _, h, _ = head.shape
    pairs = torch.tensor(list(combinations(range(h), 2)), device=head.device)
    allowed = question_mask(visible, qm)
    draws = []
    for row in rows:
        rng = random.Random(f"{seed}/{row['id']}")
        draws.append([[rng.random(), rng.random()] for _ in range(layers)])
    uniform = torch.tensor(draws, device=head.device, dtype=torch.float64).transpose(0, 1)
    choices = [
        layer_moves(*args, qm, allowed, pairs, u)
        for *args, u in zip(states, gradients, cache, head, uniform, strict=True)
    ]
    heads, positions, scores, active, invalid = (torch.stack(a) for a in zip(*choices, strict=True))
    if invalid.any():
        raise ValueError("交换打分和直接替换重算不一致或得分非有限")
    order = scores[:, :, 0].masked_fill(~active, torch.inf).argsort(dim=0, stable=True)
    rank = order.argsort(0)
    for num, label in [(1, "one"), (4, "four"), (16, "sixteen")]:
        choose = active & (rank < num)
        layer, batch = choose.nonzero(as_tuple=True)
        pair = heads[layer, batch]
        for j, tag in enumerate(("", "_high", "_random") if num < 16 else ("",)):
            loc = positions[layer, batch, j]
            alt = head.clone()
            indices = (layer[:, None], batch[:, None], pair, loc)
            alt[indices] = head[indices].flip(1)
            alt = alt.sort(-1).values
            if (
                not torch.equal(alt.flatten(2).sort(-1).values, head.flatten(2).sort(-1).values)
                or (alt[..., 1:] <= alt[..., :-1]).any()
            ):
                raise ValueError("单次交换改变位置副本数或造成同头重复")
            moves = torch.cat(
                (batch[:, None], layer[:, None], pair, head[indices] - offsets[batch, None]), 1
            )
            trace = [[] for _ in rows]
            for item, *entry in moves.tolist():
                trace[item].append(entry)
            yield label + tag, trace, alt, scores[:, :, j].masked_fill(~choose, 0).sum(0)


def evaluate(tokenizer, model, batch, limit, seed, move_seed):
    model.requires_grad_(False)
    rows, cache, mask, q, qm, lengths, start, eligible, raw, pooled = prepare(model, batch)
    head = index_sets(pooled, eligible, 64)[0]
    del pooled
    base = gather_heads(cache, torch.cat((start, head), -1))
    width = start.size(-1) + 64
    visible = mask.new_ones((len(rows), width))
    read = first_token_reader(model, q, qm, lengths, visible)
    target = first_token_reader(model, q, qm, lengths, mask)(cache)
    baseline, states, gradients = readout_gradient(
        model, base, visible, q, qm, lengths, partial(kl, target)
    )
    if not torch.equal(baseline, read(base)):
        raise ValueError("带梯度和普通读出的首词分布不同")
    # 用已产生的首词分布分解有限改动的误差，不改变 BF16 的前向或反向。
    p = target.double().log_softmax(-1)
    q0 = baseline.double().log_softmax(-1)
    n = mask.size(1)
    native = torch.zeros_like(raw, dtype=torch.bool).scatter_(-1, head, True)

    def generate(name, past, first=None):
        ids, done = greedy_ids(model, past, visible, q, qm, lengths, limit, first)
        answers = tokenizer.batch_decode(ids, skip_special_tokens=True)
        record(rows, name, [a.strip() for a in answers], done, [width] * len(rows))
        return [a[0] for a in ids]

    def evaluate_mask(name, past, logp, idx, trace, expected):
        first = generate(name, past)
        if first != logp.argmax(-1).tolist():
            raise ValueError("评分和完整生成的首词不同")
        changed = (~native.gather(-1, idx)).sum((0, 2, 3))
        r = logp.double().log_softmax(-1)
        tangent = ((q0.exp() - p.exp()) * (r - q0)).sum(-1)
        curvature = kl(q0, r)
        loss = kl(p, r)
        if not torch.allclose(loss - kl(p, q0), tangent + curvature, atol=1e-10, rtol=0):
            raise ValueError("首词 KL 变化的切线与曲率分解有误")
        details = torch.stack(
            (
                loss,
                js_divergence(p, r),
                retained(raw, idx).sum(0),
                (logp.argmax(-1) == target.argmax(-1)).float(),
                (logp.argmax(-1) == baseline.argmax(-1)).float(),
                expected,
                tangent,
                curvature,
            ),
            1,
        )
        if not torch.isfinite(details).all():
            raise ValueError("首词或打分出现非有限数值")
        for row, ids, count, vals in zip(
            rows, trace, changed.tolist(), details.tolist(), strict=True
        ):
            if count != 2 * len(ids):
                raise ValueError("实际更换的 KV 数与记录不符")
            row["results"][name].update(
                moves=ids,
                changed=count,
                kl=vals[0],
                js=vals[1],
                attention=vals[2],
                same_full=bool(vals[3]),
                same_native=bool(vals[4]),
                predicted=vals[5],
                tangent=vals[6],
                curvature=vals[7],
            )

    evaluate_mask("native", base, baseline, head, [[] for _ in rows], target.new_zeros(len(rows)))
    generate("first", base, target.argmax(-1))
    del base
    for name, trace, idx, expected in proposals(
        states, gradients, cache, head, rows, qm, visible, n - lengths, move_seed
    ):
        past = gather_heads(cache, torch.cat((start, idx), -1))
        evaluate_mask(name, past, read(past), idx, trace, expected)
        del past
    for row in rows:
        results = row["results"]
        best = min(("native", "one", "four", "sixteen"), key=lambda key: results[key]["kl"])
        results["selected"] = dict(results[best], policy=best)
    return rows


@torch.no_grad()
def main():
    args = qa_parser().parse_args()
    if (args.prompt, args.limit) != ("short", 32):
        raise ValueError("固定使用主实验短答案设置")
    if args.split == "train" and (args.seed, args.count) != (82201, 192):
        raise ValueError("初筛使用同一份 192 题")
    args.budget = 64
    args.move_seed = 482813
    run_qa(args, "two-position", partial(evaluate, move_seed=args.move_seed))


if __name__ == "__main__":
    main()
