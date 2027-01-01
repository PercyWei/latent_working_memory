"""在逐位置换出数相同的逆置换里，区分注意力损失和局部读出误差。"""

from functools import lru_cache, partial
from itertools import permutations
import json
from pathlib import Path

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .short_read import greedy
from .demand import gather_heads, prepare
from .localize import first_token_reader, index_sets, retained
from .musique import qa_parser, record, run_qa


@lru_cache(maxsize=1)
def permutation_table(heads, device):
    items = list(permutations(range(heads)))
    indices = {p: i for i, p in enumerate(items)}
    backward = [indices[tuple(sorted(range(heads), key=p.__getitem__))] for p in items]
    orders = torch.tensor(items, device=device)
    eye = torch.eye(heads, dtype=torch.float64, device=device)
    return orders, eye[orders].flatten(1), torch.tensor(backward, device=device)


def response_matrix(read, base, cache, head, levels, valid):
    """同层一次只给每头一种分配，H 次注意力得到所有 H×H 个局部代价。"""
    backend = "flash_attention_2"
    attention = ALL_ATTENTION_FUNCTIONS[backend]
    data = {}
    _, batch, heads, budget = head.shape
    order = torch.arange(heads, device=head.device)

    def observe(module, query, key, value, attention_mask, **settings):
        ref = attention(module, query, key, value, attention_mask, **settings)
        i = module.layer_idx
        if i not in levels:
            return ref
        end = key.size(2) - valid.size(1)
        result = key.new_zeros(batch, heads, heads, dtype=torch.float32)
        for shift in range(1, heads):
            donor = (order + shift) % heads
            idx = head[i].index_select(1, donor)
            replaced = []
            for old, raw in zip((key, value), cache[i], strict=True):
                doc = raw.gather(2, idx[..., None].expand(-1, -1, -1, raw.size(-1)))
                replaced.append(torch.cat((old[:, :, : end - budget], doc, old[:, :, end:]), 2))
            alt = attention(module, query, *replaced, attention_mask, **settings)
            error = (alt[0].float() - ref[0].float()).square()
            error = error.reshape(batch, valid.size(1), heads, -1).mean(-1)
            result[:, order, donor] = (error * valid[..., None]).sum(1) / valid.sum(1)[:, None]
        data[i] = result
        return ref

    ALL_ATTENTION_FUNCTIONS[backend] = observe
    try:
        read(base)
    finally:
        ALL_ATTENTION_FUNCTIONS[backend] = attention
    return torch.stack([data[i] for i in levels])


def losses(weights, native):
    # 最后两维为接收头和提供索引的头。与三循环实验相同，约束用本层未归一化差值。
    n = native.size(2)
    chosen = weights.unsqueeze(3).expand(-1, -1, -1, n, -1)
    x = chosen.gather(-1, native.unsqueeze(2).expand(-1, -1, n, -1, -1)).double().sum(-1)
    return x.diagonal(dim1=-2, dim2=-1)[..., None] - x


def orientation(costs, table, backward):
    """最后三维为指标、接收头、提供索引的头。逆向的代价矩阵为转置。"""
    h = costs.size(-1)
    skew = costs - costs.transpose(-2, -1)
    centered = skew - skew.mean(-1, keepdim=True) - skew.mean(-2, keepdim=True)
    flat = centered.flatten(-2)
    covariance = (flat @ flat.transpose(-2, -1)) / (h - 1)
    # 每个问题和每层各自拟合，约束在反对称、双中心的对比空间。
    design = flat[:, :, 1:, :].transpose(-2, -1)
    output = flat[:, :, 0, :, None]
    residual = output - design @ (torch.linalg.pinv(design, rtol=1e-10) @ output)
    rest = residual.square().sum((-1, -2)) / (h - 1)
    direct = costs.flatten(-2) @ table.T
    inverse = direct.index_select(-1, backward)
    diff = direct - inverse
    observed = (diff @ diff.transpose(-2, -1)) / len(table)
    torch.testing.assert_close(observed, covariance, rtol=1e-7, atol=1e-12)
    torch.testing.assert_close(diff, flat @ table.T, rtol=1e-7, atol=1e-12)
    return direct, inverse, covariance[:, :, 0, 0], rest


def choose(high, low, kind):
    # high 是局部均方误差较大的一侧。两个方向都来自同一置换及其逆。
    advantage = high[:, :, 0] - low[:, :, 0]
    valid = advantage > 0
    if kind != "free":
        a, b = high[:, :, 1:], low[:, :, 1:]
        if kind == "strict":
            ok = (a > 0) & (b >= 1.02 * a + 1e-6)
        else:
            smaller = torch.minimum(a, b)
            ok = (smaller > 0) & ((a - b).abs() <= 0.02 * smaller)
        valid = valid & ok.all(2)
    return advantage.masked_fill(~valid, -torch.inf).argmax(-1)


def evaluate(tokenizer, model, batch, limit, seed, levels):
    rows, cache, mask, q, qm, lengths, start, eligible, raw, score = prepare(model, batch)
    head, _, _ = index_sets(score, eligible, 64)
    slots = [start.size(-1) + 64] * len(rows)
    visible = mask.new_ones((len(rows), slots[0]))
    base = gather_heads(cache, torch.cat((start, head), -1))
    read = first_token_reader(model, q, qm, lengths, visible)
    local = response_matrix(read, base, cache, head, levels, qm)
    native = head[levels]
    costs = torch.stack(
        (local.double(), losses(raw[levels], native), losses(score[levels], native)), 2
    )
    orders, table, backward = permutation_table(head.size(2), head.device)
    high, low, variance, rest = orientation(costs, table, backward)
    if not torch.isfinite(costs).all() or (rest > variance + 1e-12).any():
        raise ValueError("局部代价或投影能量异常")
    for row, total, extra in zip(rows, variance.T.tolist(), rest.T.tolist(), strict=True):
        row["variance"] = total
        row["residual"] = extra
    pred, done = greedy(model, tokenizer, base, visible, q, qm, lengths, limit)
    record(rows, "head", pred, done, slots)
    del base
    for row, a, b in zip(
        rows,
        retained(raw, head).sum(0).tolist(),
        retained(score, head).sum(0).tolist(),
        strict=True,
    ):
        row["results"]["head"].update(attention=a, score_mass=b)
    origin = torch.zeros_like(raw[levels], dtype=torch.bool).scatter_(-1, native, True)
    columns = origin.sum(2)
    for kind in ("strict", "tight", "free"):
        choice = choose(high, low, kind)
        assigned = orders[choice]
        for row, idx in zip(rows, choice.T.tolist(), strict=True):
            row[kind] = [j if j else None for j in idx]
        before = None
        for name, perm, totals in (
            ("sensitive", assigned, high),
            ("control", assigned.argsort(-1), low),
        ):
            key = kind + "_" + name
            idx = native.gather(2, perm[..., None].expand_as(native))
            selected = torch.zeros_like(origin).scatter_(-1, idx, True)
            if not torch.equal(selected.sum(2), columns):
                raise ValueError("层内位置副本发生变化")
            removed = origin & ~selected
            intersection = removed.sum(2)
            if before is not None and not torch.equal(before, intersection):
                raise ValueError("两个方向逐位置换出数不相等")
            before = intersection
            indices = head.clone()
            indices[levels] = idx
            past = gather_heads(cache, torch.cat((start, indices), -1))
            pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
            record(rows, key, pred, done, slots)
            local_error = totals[:, :, 0].gather(-1, choice[..., None]).squeeze(-1).sum(0)
            changed = removed.sum((0, 2, 3)) / (head.size(0) * head.size(2) * head.size(3))
            actual = retained(raw, indices).sum(0)
            pooled = retained(score, indices).sum(0)
            for r, d in zip(
                rows, torch.stack((local_error, changed, actual, pooled), -1).tolist(), strict=True
            ):
                r["results"][key].update(local=d[0], changed=d[1], attention=d[2], score_mass=d[3])
            del past
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args()
    args.profile = json.loads(args.profile.read_text())
    if (args.model, args.prompt, args.limit, args.profile["budget"]) != (
        args.profile["model"],
        "short",
        32,
        64,
    ):
        raise ValueError("需要同一模型的 K=64 校准与短回答协议")
    if args.split == "train" and (args.seed, args.count) != (100315, 256):
        raise ValueError("训练题必须和三循环探索一致")
    args.levels = args.profile["shift_js_rank"][:8]
    run_qa(args, "inverse-orientation", partial(evaluate, levels=args.levels))


if __name__ == "__main__":
    main()
