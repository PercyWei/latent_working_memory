"""分开测量问题前向、归一化、局部平滑和头配对范围对分配的影响。"""

from functools import partial
from pathlib import Path

import torch

from .budgets import assignment_solver, batch_replay, crossed
from .candidate import (
    assign,
    joint_positions,
    pair_stats,
    score_candidates,
    select,
    smooth_candidates,
)
from .decoding import greedy
from .demand import gather_heads, prefix_attention, prepare_prefix, question_mask, question_scores
from .localize import index_sets, retained
from .musique import qa_parser, record, run_qa
from .statistics import completed


def stages(model, cache, mask, q, qm, lengths, eligible, start, joint):
    header = start.size(-1)
    keep = torch.cat((start, joint), -1)
    # 仅 S 的所有层都使用小缓存。H 使用完整前向实际投影出的 Q、K，
    # 另算一次只对候选和问题历史归一化的注意力，不影响下一层的查询。
    small, s = score_candidates(model, gather_heads(cache, keep), joint, q, qm, lengths, header)
    restricted = []
    allowed = question_mask(mask.new_ones((len(q), keep.size(-1))), qm)

    def audit(i, module, query, key, value):
        chosen = key.gather(2, keep[i][..., None].expand(-1, -1, -1, key.size(-1)))
        keys = torch.cat((chosen, key[:, :, mask.size(1) :]), 2)
        restricted.append(prefix_attention(module, query, keys, allowed, qm)[..., header:])

    raw, full = question_scores(model.model, cache, mask, qm, eligible, audit=audit, input_ids=q)
    fixed = torch.stack(restricted)
    diff = (fixed - small).abs().sum(-1)
    if not torch.equal(fixed[0], small[0]):
        raise ValueError("首层查询在同样的候选分母下应完全一致")
    h = smooth_candidates(fixed, joint)
    n = smooth_candidates(raw.gather(-1, joint), joint)
    return full, dict(S=s, H=h, N=n, F=full.gather(-1, joint)), diff.mean(2).T


def evaluate(tokenizer, model, batch, limit, seed, k, probe_batch, solve, anchors):
    rows, cache, mask, q, qm, lengths, start, eligible = prepare_prefix(model, batch)
    replay = batch_replay(
        tokenizer, model, cache, mask, [x for _, x, _ in batch], start.size(-1), probe_batch
    )
    solo = index_sets(replay, eligible, 2 * k)[0]
    common, code = joint_positions(replay, eligible, k)
    native = index_sets(replay, eligible, k)[0]
    del replay
    joint = common.repeat_interleave(2, dim=2)
    copies = (code & 1) + (code >> 1)
    full, scores, gap = stages(model, cache, mask, q, qm, lengths, eligible, start, joint)
    for row, vals in zip(rows, gap.tolist(), strict=True):
        row["attention_l1"] = vals

    plans = {"RR": native}
    for name, score in scores.items():
        ix = assign(score, copies, k)
        pos = joint.gather(-1, ix)
        if not torch.equal(
            pos.unflatten(2, (-1, 2)).flatten(-2).sort(-1).values,
            native.unflatten(2, (-1, 2)).flatten(-2).sort(-1).values,
        ):
            raise ValueError("配对副本发生变化")
        plans[name] = pos
    plans["A"], _ = crossed(native, full, solve)
    plans["QQ"] = index_sets(full, eligible, k)[0]
    for name, ids in (("free", joint), ("solo", solo)):
        plans[name] = ids.gather(-1, select(full.gather(-1, ids), k))

    width = start.size(-1) + k
    visible = mask.new_ones((len(rows), width))
    prev = native
    for name, idx in plans.items():
        past = gather_heads(cache, torch.cat((start, idx), -1))
        amount = sum(t.nbytes for layer in past for t in layer) // len(rows)
        pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
        record(rows, name, pred, done, [width] * len(rows))
        del past
        changed, unique, moved = pair_stats(idx, native)
        delta = pair_stats(idx, prev)[0]
        prev = idx
        metrics = torch.stack((retained(full, idx).sum(0), changed, unique, moved, delta), 1)
        for row, (w, c, u, m, d) in zip(rows, metrics.tolist(), strict=True):
            row["results"][name].update(
                kv_bytes=amount, question_fraction=w, changed=c, unique=u, moved=m, step_changed=d
            )
    for row in rows:
        for name, ref in anchors[row["id"]].items():
            if any(row["results"][name][f] != ref[f] for f in ("prediction", "done", "slots")):
                raise ValueError(f"{name} 与原作答不符 {row['id']}")
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--solver", required=True)
    args = parser.parse_args()
    if (args.prompt, args.limit) != ("short", 32):
        parser.error("沿用简答协议")
    if args.split == "train" and (args.seed, args.count) != (82201, 192):
        parser.error("校准使用原 192 题")
    if args.split == "dev" and (args.seed != 127613 or args.count is not None):
        parser.error("使用完整开发集")
    args.budget = 256
    args.probe_batch = 4
    anchors = {}
    for stage, keys in (
        ("candidate", {"RR": "RR", "S": "paired"}),
        ("budgets", {"A": "replay_256_cross", "QQ": "question_256_head"}),
    ):
        for row in completed(args.eval_root / (stage + "-" + args.split) / args.model):
            refs = anchors.setdefault(row["id"], {})
            refs.update({key: row["results"][name] for key, name in keys.items()})
    args.eval_root = str(args.eval_root)
    run_qa(
        args,
        "visibility-path",
        partial(
            evaluate,
            k=args.budget,
            probe_batch=args.probe_batch,
            solve=assignment_solver(args.solver),
            anchors=anchors,
        ),
    )


if __name__ == "__main__":
    main()
