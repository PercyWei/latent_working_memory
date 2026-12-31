"""等预算可见层筛查。记录单跳、显式串联和直接组合，四世界共用同一层序。"""

import argparse
import json
from pathlib import Path
import random
import time

import torch

from .depth import READOUTS, generate
from .runtime import finish, prefill, read, start


def patterns(layers, pairs, seed, extra):
    rng = random.Random(seed)
    designs = ["AABB", "BBAA", "ABAB", "BABA", "ABBA", "BAAB"]
    if layers % 4:
        raise ValueError("等分四区的模型需要层数是四的倍数")
    masks = ["".join(x * (layers // 4) for x in d) for d in designs]
    masks += ["AB" * (layers // 2), "BA" * (layers // 2)]
    for _ in range(pairs):
        use_a = set(rng.sample(range(layers), layers // 2))
        masks.append("".join("A" if i in use_a else "B" for i in range(layers)))
        masks.append(masks[-1].translate(str.maketrans("AB", "BA")))
    for mask in extra:
        if len(mask) != layers or mask.count("A") != layers // 2 or mask.count("B") != layers // 2:
            raise ValueError(f"等预算约束不符 {mask}")
    return list(dict.fromkeys([*masks, *extra]))


def views(cache, tokens, split, prefix, order, anchor, masks):
    # 后表固定使用同一前表状态下生成的 KV。选取的版本后表原文必须相同。
    # 两个 anchor 分开测，允许同一对正常世界互为上下文，排除独立预填的格式变化。
    if anchor != "joint":
        k = int(anchor)
        idx = [2 * k, 2 * k + 1, 2 * k, 2 * k + 1] if order == "ab" else [k, k, 2 + k, 2 + k]
        take = (
            torch.arange(0, len(tokens), 4, device=tokens.device)[:, None]
            + torch.tensor(idx, device=tokens.device)
        ).flatten()
        if not torch.equal(tokens[:, split:], tokens.index_select(0, take)[:, split:]):
            raise ValueError("缓存交叉取样改变了后表 token")
        cache = [
            tuple(
                torch.cat((x[:, :, :split], x[:, :, split:].index_select(0, take)), 2)
                for x in layer
            )
            for layer in cache
        ]
    yield "full", cache
    first = [tuple(x[:, :, :split] for x in layer) for layer in cache]
    second = [
        tuple(torch.cat((x[:, :, :prefix], x[:, :, split:]), 2) for x in layer) for layer in cache
    ]
    a, b = (first, second) if order == "ab" else (second, first)
    yield "only_a", a
    yield "only_b", b
    for mask in masks:
        yield mask, [(a if letter == "A" else b)[i] for i, letter in enumerate(mask)]


def measure(model, batch, order, anchor, masks, target):
    rows, contexts, queries, labels = zip(*batch, strict=True)
    tokens = torch.tensor(contexts, device="cuda").flatten(0, 1)
    prefix, table = rows[0]["prefix"], rows[0]["table_tokens"]
    chain = torch.tensor([q["chain"] for q in queries], device="cuda").repeat_interleave(4, 0)
    first = torch.tensor([q["person"] for q in queries], device="cuda").repeat_interleave(4, 0)
    # 第二跳用当前世界的正确中间答案发问；直接组合问题在四个世界完全一致。
    last = torch.tensor(
        [q[k] for q in queries for k in ("office", "office", "other", "other")], device="cuda"
    )
    palette = torch.tensor([lab[target] for lab in labels], device="cuda")
    place = torch.tensor([lab["office"] for lab in labels], device="cuda")
    ab = torch.tensor([0, 1, 1, 0], device="cuda")
    aa = torch.tensor([0, 0, 1, 1], device="cuda")
    correct = torch.stack((palette[:, ab], place[:, aa], palette[:, ab]), dim=1)
    foil = torch.stack((palette[:, 1 - ab], place[:, 1 - aa], palette[:, 1 - ab]), dim=1)
    for row, label in zip(rows, labels, strict=True):
        row["candidate_ids"] = label
    cache = prefill(model, tokens)
    ids, margins, names = [], [], []
    for name, past in views(cache, tokens, prefix + table, prefix, order, anchor, masks):
        predictions = []
        diffs = []
        for i, q in enumerate([chain, first, last]):
            logits = read(model, past, q, tokens.size(1))
            predictions.append(logits.argmax(-1).view(-1, 4))
            score = logits.gather(1, torch.stack([correct[:, i], foil[:, i]], -1).view(-1, 2))
            diffs.append((score[:, 0] - score[:, 1]).view(-1, 4))
        ids.append(torch.stack(predictions, 1))
        margins.append(torch.stack(diffs, 1))
        names.append(name)
    ids = torch.stack(ids, 1)
    diff = torch.stack(margins, 1)
    hit = ids == correct[:, None, :, :]
    direct, first, last = hit.unbind(2)
    serial = first & last
    rates = torch.stack((direct, first, last, serial), 2)
    summary = torch.cat(
        [rates.float().mean(-1), rates.all(-1).float(), diff.mean(-1), (diff > 0).all(-1).float()],
        2,
    )
    metrics = [
        "chain",
        "first",
        "last",
        "serial",
        "chain_four",
        "first_four",
        "last_four",
        "serial_four",
        "chain_margin",
        "first_margin",
        "last_margin",
        "chain_prefer",
        "first_prefer",
        "last_prefer",
    ]
    if not torch.isfinite(summary).all():
        raise ValueError("非有限读出")
    for row, scores, predictions in zip(rows, summary.tolist(), ids.tolist(), strict=True):
        for name, values, tok in zip(names, scores, predictions, strict=True):
            row["results"][name] = {
                **dict(zip(metrics, values, strict=True)),
                "output_ids": tok,
                "slots": tokens.size(1) if name == "full" else tokens.size(1) - table,
            }
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order", choices=["ab", "ba"], required=True)
    parser.add_argument("--readout", choices=READOUTS, default="sentence")
    parser.add_argument("--target", choices=("color", "mascot"), default="color")
    parser.add_argument(
        "--neighbor-of", help="加入和指定层序恰好交换一个 A 层与一个 B 层的所有方案"
    )
    parser.add_argument("--anchor", choices=["joint", "0", "1"], required=True)
    parser.add_argument("--records", type=int, default=24)
    parser.add_argument("--quartets", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=0, help="随机互补可见层方案对数")
    parser.add_argument("--mask-seed", type=int, default=96601)
    parser.add_argument("--masks", nargs="+", default=[])
    args = parser.parse_args()
    if args.target == "mascot" and args.readout != "label":
        raise ValueError("吉祥物迁移只使用预定的短标签")
    settings = {"study": "scan", **{k: v for k, v in vars(args).items() if k != "output"}}
    t0 = time.monotonic()
    tokenizer, model = start(args.output, settings)
    masks = patterns(model.config.num_hidden_layers, args.pairs, args.mask_seed, args.masks)
    if args.neighbor_of:
        base = args.neighbor_of
        patterns(model.config.num_hidden_layers, 0, args.mask_seed, [base])
        nearby = [base]
        for i, x in enumerate(base):
            for j, y in enumerate(base):
                if x == "A" and y == "B":
                    v = list(base)
                    v[i], v[j] = y, x
                    nearby.append("".join(v))
        masks = list(dict.fromkeys([*masks, *nearby]))
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r["id"] for r in rows] != list(range(len(rows))):
        raise ValueError("已有结果顺序错误")
    with path.open("a") as f:
        for i in range(len(rows), args.quartets, args.batch):
            batch = [
                generate(
                    tokenizer, j, args.seed, args.records, args.order, args.readout, args.target
                )
                for j in range(i, min(i + args.batch, args.quartets))
            ]
            for row in measure(model, batch, args.order, args.anchor, masks, args.target):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
            f.flush()
            if i == 0 or len(rows) % 32 == 0:
                print(
                    f"{len(rows)}/{args.quartets} quartets | {len(masks)} schedules | {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
    finish(args.output, rows, args.quartets, t0)


if __name__ == "__main__":
    main()
