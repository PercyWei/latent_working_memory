"""同层、同头、逐位置等改动的反向三循环。无标签校准与评估严格分开。"""

from functools import partial
from itertools import combinations
import json
from pathlib import Path

import torch

from .short_read import greedy
from .demand import gather_heads, measure_coverage, prepare
from .localize import first_token_reader, index_sets, js_divergence, retained
from .musique import qa_parser, record, run_qa


def cycles(heads, device):
    orders = []
    for a, b, c in combinations(range(heads), 3):
        for other in [(b, c, a), (c, a, b)]:
            view = list(range(heads))
            view[a], view[b], view[c] = other
            orders.append(view)
    return torch.tensor(orders, device=device)


def calibrate(tokenizer, model, batch, limit, seed, budget, levels):
    rows, cache, _, q, qm, lengths, start, eligible, _, score = prepare(model, batch)
    head, _, _ = index_sets(score, eligible, budget)
    base = gather_heads(cache, torch.cat((start, head), -1))
    read = first_token_reader(model, q, qm, lengths, qm.new_ones((len(q), start.size(-1) + budget)))
    ref = read(base)
    orders = cycles(head.size(2), head.device)
    for i in levels:
        measurements = []
        for perm in orders:
            indices = torch.cat((start[i], head[i].index_select(1, perm)), -1)
            candidate = gather_heads(cache[i : i + 1], indices[None])[0]
            alt = read([*base[:i], candidate, *base[i + 1 :]])
            measurements.append(js_divergence(ref, alt))
        js = torch.stack(measurements, 1)
        if not torch.isfinite(js).all():
            raise ValueError("三循环首词分布异常")
        for row, data in zip(rows, js.tolist(), strict=True):
            for j, x in enumerate(data):
                row["results"][f"{i}_{j}"] = {"js": x}
    return rows


def assignment(head, raw, score, levels, means):
    # 每个方向有唯一的逆循环。原分配与这两个方向的交集在每层每位置同样大。
    h = head.size(2)
    perm = cycles(h, head.device)
    native = head[levels]
    candidates = native[:, :, perm]
    identity = torch.arange(h, device=head.device)
    partner = torch.arange(len(perm), device=head.device) ^ 1
    expected = torch.tensor(
        [[means[f"{i}_{j}"]["js"] for j in range(len(perm))] for i in levels], device=head.device
    )
    gap = expected - expected[:, partner]
    eligible = gap[:, None] > 0
    for values in (raw, score):
        # 使用未压缩评分前向的同一套权重，比较同层概率质量及平滑分数。
        weights = values[levels]
        normal = weights.gather(-1, native).sum((2, 3))
        total = (
            weights[:, :, None].expand(-1, -1, len(perm), -1, -1).gather(-1, candidates).sum((3, 4))
        )
        loss = normal[:, :, None] - total
        eligible = eligible & (loss > 0) & (loss[:, :, partner] >= 1.02 * loss + 1e-6)
    rank = gap[:, None].masked_fill(~eligible, -torch.inf)
    choice = rank.argmax(-1)
    active = eligible.any(-1)

    def pick(idx):
        result = head.clone()
        order = torch.where(active[:, :, None], perm[idx], identity)
        result[levels] = native.gather(2, order[:, :, :, None].expand_as(native))
        return result

    high, low = pick(choice), pick(partner[choice])
    source_set = torch.zeros_like(raw, dtype=torch.bool).scatter_(-1, head, True)
    same = None
    for idx in (high, low):
        if not torch.equal(idx.flatten(2).sort(-1).values, head.flatten(2).sort(-1).values):
            raise ValueError("三循环破坏了逐位置副本数")
        picked = torch.zeros_like(source_set).scatter_(-1, idx, True)
        unchanged = (picked & source_set).sum(2)
        if same is not None and not torch.equal(same, unchanged):
            raise ValueError("三循环两个方向的逐位置换位数不一致")
        same = unchanged
    for weights in [raw, score]:
        if (retained(weights, high) + 1e-7 < retained(weights, low)).any():
            raise ValueError("三循环成本方向错误")
    return high, low, choice.masked_fill(~active, -1).T.tolist()


def evaluate(tokenizer, model, batch, limit, seed, budget, levels, means):
    rows, cache, mask, q, qm, lengths, start, eligible, raw, score = prepare(model, batch)
    head, _, _ = index_sets(score, eligible, budget)
    high, low, choices = assignment(head, raw, score, levels, means)
    for row, selected in zip(rows, choices, strict=True):
        row["permutations"] = selected
        row["active"] = sum(x != -1 for x in selected)
    slots = [start.size(-1) + budget] * len(rows)
    visible = mask.new_ones((len(rows), slots[0]))
    counts = {}
    original = retained(raw, head).sum(0)
    native = torch.zeros_like(raw, dtype=torch.bool).scatter_(-1, head, True)
    for name, indices in [("head", head), ("head_sensitive", high), ("head_control", low)]:
        past = gather_heads(cache, torch.cat((start, indices), -1))
        pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
        record(rows, name, pred, done, slots)
        measure_coverage(rows, name, score, indices, mask.size(1) - lengths, counts)
        mass = retained(raw, indices).sum(0)
        loss = original - mass
        changed = (~native.gather(-1, indices)).float().mean((0, 2, 3))
        for row, (value, drop, fraction) in zip(
            rows, torch.stack((mass, loss, changed), 1).tolist(), strict=True
        ):
            row["results"][name].update(attention=value, loss=drop, changed=fraction)
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, help="留空时在训练问题上估计三循环的首词散度")
    args = parser.parse_args()
    args.profile = json.loads(args.profile.read_text())
    if args.profile["model"] != args.model or args.prompt != "short":
        raise ValueError("模型或提示与定位阶段不一致")
    args.levels = args.profile["shift_js_rank"][:8]
    args.budget = args.profile["budget"]
    if args.calibration is None:
        if args.split != "train" or args.limit != 1:
            raise ValueError("只在训练题测量首词分布")
        fun = partial(calibrate, budget=args.budget, levels=args.levels)
        run_qa(args, "cycle-calibration", fun)
    else:
        plan = json.loads((args.calibration / "plan.json").read_text())
        summary = json.loads((args.calibration / "summary.json").read_text())
        if (
            plan["study"] != "cycle-calibration"
            or plan["profile"] != args.profile
            or plan["levels"] != args.levels
            or plan["count"] != summary["pairs"]
        ):
            raise ValueError("校准参数或题数不匹配")
        args.calibration = str(args.calibration.resolve())
        args.calibration_commit = plan["commit"]
        fun = partial(evaluate, budget=args.budget, levels=args.levels, means=summary["means"])
        run_qa(args, "cycle-evaluation", fun)


if __name__ == "__main__":
    main()
