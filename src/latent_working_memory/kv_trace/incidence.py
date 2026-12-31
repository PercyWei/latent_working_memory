"""以逐对交换或层整体轮换及局部误差估计基座对原文的需求。"""

from functools import partial
from itertools import combinations

import torch

from .demand import gather_heads, prepare
from .localize import first_token_reader, index_sets, js_divergence
from .musique import qa_parser, run_qa
from .orientation import losses, response_matrix


def calibrate(tokenizer, model, batch, limit, seed, factor):
    rows, cache, _, q, qm, lengths, start, eligible, raw, score = prepare(model, batch)
    head, shift, _ = index_sets(score, eligible, 64)
    levels, b, h, k = head.shape
    base = gather_heads(cache, torch.cat((start, head), -1))
    read = first_token_reader(model, q, qm, lengths, qm.new_ones((b, start.size(-1) + k)))
    ref = read(base)
    # 同一组接收头与供体，各计一次。矩阵对角线（原配）为零。
    mass = losses(raw, head).sum(-1) / (h - 1)
    local = response_matrix(read, base, cache, head, range(levels), qm).double().sum(-1) / (h - 1)
    if factor:
        rotated = gather_heads(cache, torch.cat((start, shift), -1))
        for i, layer in enumerate(rotated):
            changed = read([*base[:i], layer, *base[i + 1 :]])
            damage = js_divergence(ref, changed)
            stats = torch.stack((local[i], mass[i]), -1)
            if not (torch.isfinite(damage).all() and torch.isfinite(stats).all()):
                raise ValueError("非有限的轮换或局部输出统计")
            for item, js, values in zip(rows, damage.tolist(), stats.tolist(), strict=True):
                item["results"][str(i)] = {"js": js}
                for j, (mse, loss) in enumerate(values):
                    item["results"][f"{i}_{j}"] = {"local": mse, "mass": loss}
        return rows
    pairs = torch.combinations(torch.arange(h, device=q.device))
    incidence = torch.eye(h, device=q.device, dtype=torch.float64)[pairs].sum(1)
    identity = torch.arange(h, device=q.device)
    orders = identity.repeat(len(pairs), 1).scatter_(1, pairs, pairs.flip(1))
    if h != 8 or not torch.equal(orders.gather(1, orders), identity.expand_as(orders)):
        raise ValueError("校准需要八个 KV 头及其所有对换")
    for i in range(levels):
        damage = []
        for order in orders:
            indices = torch.cat((start[i], head[i].index_select(1, order)), -1)
            alt = gather_heads(cache[i : i + 1], indices[None])[0]
            change = read([*base[:i], alt, *base[i + 1 :]])
            damage.append(js_divergence(ref, change))
        y = torch.stack(damage, 1).double()
        coef = (y @ incidence - y.sum(1, keepdim=True) / (h - 1)) / (h - 2)
        residual = y - coef @ incidence.T
        if not torch.isfinite(y).all() or (residual @ incidence).abs().max() > 1e-10:
            raise ValueError("加性投影的正规方程不成立")
        stats = torch.stack((coef, mass[i], local[i]), -1).tolist()
        for item, effects, values in zip(rows, stats, y.tolist(), strict=True):
            for j, (damage, loss, rms2) in enumerate(effects):
                item["results"][f"{i}_{j}"] = dict(damage=damage, mass=loss, local=rms2)
            for (j, a), v in zip(combinations(range(h), 2), values, strict=True):
                item["results"][f"{i}_{j}_{a}"] = {"js": v}
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--factor", action="store_true")
    args = parser.parse_args()
    if (args.split, args.count, args.seed, args.prompt, args.limit) != (
        "train",
        128,
        91301,
        "short",
        1,
    ):
        raise ValueError("使用固定 128 道两跳训练题做首词校准")
    args.budget = 64
    study = "factor-calibration" if args.factor else "pair-calibration"
    run_qa(args, study, partial(calibrate, factor=args.factor))


if __name__ == "__main__":
    main()
