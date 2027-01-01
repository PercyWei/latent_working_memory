"""先丢掉完整 KV，再在固定大小的逐头或成对候选上读题、重选和作答。"""

from functools import partial
from pathlib import Path
import time

import torch

from .budgets import batch_replay, crossed
from .decoding import greedy
from .demand import gather_heads, observed_attention, prepare_prefix
from .localize import index_sets, retained
from .musique import qa_parser, record, run_qa
from .statistics import completed


def select(score, k):
    return score.topk(k, dim=-1).indices.sort(-1).values


def stored_assignment(pos, keep, score, width, solve):
    # 当前至多 8 个头、每头 256 项，单项最高 1 + 1/16，使用任一未存投影都不如可行原配。
    weights = score.new_full((*pos.shape[:-1], width), -4096.0)
    weights.scatter_(-1, pos, score)
    native = pos.gather(-1, keep)
    chosen, _ = crossed(native, weights, solve)
    idx = torch.searchsorted(pos.contiguous(), chosen)
    if not torch.equal(pos.gather(-1, idx.clamp_max(pos.size(-1) - 1)), chosen):
        raise ValueError("重分配用到了不存在的投影")
    if not torch.equal(native.flatten(2).sort(-1).values, chosen.flatten(2).sort(-1).values):
        raise ValueError("重分配改变了逐层每位置份数")
    return idx


def joint_positions(replay, eligible, k):
    rr = index_sets(replay, eligible, k)[0]
    member = torch.zeros_like(replay, dtype=torch.bool).scatter_(-1, rr, True)
    union = member[:, :, ::2] | member[:, :, 1::2]
    score = replay[:, :, ::2] + replay[:, :, 1::2]
    score.masked_fill_(~eligible[None, :, None], -torch.inf).masked_fill_(union, torch.inf)
    common_ids = select(score, 2 * k)
    joint_ids = common_ids.repeat_interleave(2, dim=2)
    inside = member.gather(-1, joint_ids)
    if not torch.equal(joint_ids.gather(-1, select(inside.float(), k)), rr):
        raise ValueError("未能从联合候选取回复述位置")
    # 每个头对只保留一套 int32 坐标和 uint8 归属标记。两头 KV 不共享。
    code = inside[:, :, ::2].byte() + 2 * inside[:, :, 1::2].byte()
    return common_ids, code


def store_candidates(tokenizer, model, batch, k, probe_batch):
    torch.cuda.synchronize()
    t0 = time.monotonic()
    rows, cache, mask, q, qm, lengths, start, eligible = prepare_prefix(model, batch)
    header = start.size(-1)
    if start.size(2) % 2 or (eligible.sum(-1) < 2 * k).any():
        raise ValueError("每层的 KV 头数须为偶数，正文须能填满候选")
    contexts = [x for _, x, _ in batch]
    replay = batch_replay(tokenizer, model, cache, mask, contexts, header, probe_batch)
    torch.cuda.synchronize()
    t1 = time.monotonic()
    offset = (mask.size(1) - lengths)[None, :, None, None]
    solo_ids = index_sets(replay, eligible, 2 * k)[0]
    solo = gather_heads(cache, torch.cat((start, solo_ids), -1))
    solo_pos = (solo_ids - offset).int()
    del solo_ids
    torch.cuda.synchronize()
    t2 = time.monotonic()
    common_ids, code = joint_positions(replay, eligible, k)
    joint = gather_heads(cache, torch.cat((start, common_ids.repeat_interleave(2, dim=2)), -1))
    joint_pos = (common_ids - offset).int()
    torch.cuda.synchronize()
    t3 = time.monotonic()
    times = dict(prefix_replay=t1 - t0, solo_store=t2 - t1, joint_store=t3 - t2)
    return rows, q, qm, lengths, header, solo, solo_pos, joint, joint_pos, code, times


def score_candidates(model, cache, pos, q, qm, lengths, header):
    n = header + pos.size(-1)
    mask = qm.new_ones((len(q), n))
    keep = mask.bool()
    keep[:, :header] = False
    raw = observed_attention(model.model, cache, mask, qm, keep, lengths, input_ids=q)[..., header:]
    return raw, smooth_candidates(raw, pos)


def smooth_candidates(raw, pos):
    # 原文坐标上半径为 2，至多看左右各两个邻居。缺失位置和系统前缀贡献零。
    total = raw.clone()
    for d in (1, 2):
        near = pos[..., d:] - pos[..., :-d] <= 2
        total[..., d:] += near * raw[..., :-d]
        total[..., :-d] += near * raw[..., d:]
    return total / 5


def assign(score, copies, k):
    # 两头共同位置均保留。其余单份位置按分差降序，分差相同取较早位置。
    delta = score[:, :, ::2] - score[:, :, 1::2]
    one = copies == 1
    both = copies == 2
    order = delta.masked_fill(~one, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    left = one & (order.argsort(-1) < k - both.sum(-1, keepdim=True))
    take = torch.stack((both | left, both | (one & ~left)), 3).flatten(2, 3)
    return select(take.float(), k)


def pair_stats(pos, base):
    # 仅事后对照原复述位置。对每个头对使用排序后的 2K 项，避免恢复整段序列。
    ix = torch.searchsorted(base, pos)
    changed = base.gather(-1, ix.clamp_max(base.size(-1) - 1)) != pos
    pairs = pos.unflatten(2, (-1, 2)).flatten(-2).sort(-1).values
    native = base.unflatten(2, (-1, 2)).flatten(-2).sort(-1).values
    unique = torch.ones_like(pairs, dtype=torch.bool)
    unique[..., 1:] = pairs[..., 1:] != pairs[..., :-1]
    start = torch.searchsorted(native, pairs)
    stop = torch.searchsorted(native, pairs, right=True)
    # 同一位置的第一份与原来第一份配对，第二份与第二份配对，剩下的计为改到其他位置的副本。
    moved = (stop - start) < (2 - unique.int())
    return (
        changed.float().mean((0, 2, 3)),
        unique.float().sum(-1).mean((0, 2)),
        moved.float().mean((0, 2, 3)),
    )


def evaluate(tokenizer, model, batch, limit, seed, k, probe_batch, baseline):
    batch_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    rows, q, qm, lengths, header, solo, solo_pos, joint, joint_pos, code, times = store_candidates(
        tokenizer, model, batch, k, probe_batch
    )
    # 完整前缀和复述分数只在 store_candidates 内部存在。两份候选分别服务不同的实验。
    b = len(rows)
    memory = dict(
        store_peak=torch.cuda.max_memory_allocated() - before,
        joint_kv=sum(z.nbytes for layer in joint for z in layer),
        solo_kv=sum(z.nbytes for layer in solo for z in layer),
        joint_index=joint_pos.nbytes,
        joint_mask=code.nbytes,
        solo_index=solo_pos.nbytes,
        lengths=lengths.nbytes,
    )
    for row in rows:
        row["selection_seconds"] = {key: val / b for key, val in times.items()}
        row["candidate_bytes"] = {key: val / b for key, val in memory.items()}

    # 此处还原基准，供两个候选库作答后的结构对照使用。
    torch.cuda.synchronize()
    start_bytes = torch.cuda.memory_allocated()
    start_time = time.monotonic()
    expanded = joint_pos.repeat_interleave(2, dim=2)
    member = torch.stack((code & 1, code >> 1), 3).flatten(2, 3).bool()
    copies = (code & 1) + (code >> 1)
    base = select(member.float(), k)
    native = expanded.gather(-1, base)
    header_ids = torch.arange(header, device=q.device).expand(*base.shape[:-1], -1)
    torch.cuda.synchronize()
    unpack_seconds = time.monotonic() - start_time
    unpack_bytes = torch.cuda.memory_allocated() - start_bytes
    for row in rows:
        row["candidate_bytes"]["joint_unpacked"] = unpack_bytes / b
        row["selection_seconds"]["joint_unpack"] = unpack_seconds / b

    for kind, cache, pos in (("solo", solo, solo_pos), ("joint", joint, expanded)):
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        batch_peak = max(batch_peak, torch.cuda.max_memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        raw, score = score_candidates(model, cache, pos, q, qm, lengths, header)
        torch.cuda.synchronize()
        t1 = time.monotonic()
        peak = torch.cuda.max_memory_allocated() - before
        if kind == "joint":
            idx = assign(score, copies, k)
        else:
            idx = select(score, k)
        torch.cuda.synchronize()
        t2 = time.monotonic()
        for row in rows:
            row["selection_seconds"][kind + "_score"] = (t1 - t0) / b
            row["selection_seconds"][kind + "_pick"] = (t2 - t1) / b
            row["candidate_bytes"][kind + "_score_peak"] = peak / b
            row["candidate_bytes"][kind + "_select_peak"] = (
                torch.cuda.max_memory_allocated() - before
            ) / b

        if kind == "joint":
            plans = dict(
                RR=base,
                paired=idx,
                raw=assign(raw, copies, k),
                free_union=select(
                    score.masked_fill((copies == 0).repeat_interleave(2, dim=2), -torch.inf), k
                ),
                free=select(score, k),
                cover=assign(score, torch.ones_like(copies), k),
            )
            for name, metric in (("paired", score), ("raw", raw)):
                keep = torch.zeros_like(member).scatter_(-1, plans[name], True)
                if not torch.equal(keep[:, :, ::2].byte() + keep[:, :, 1::2].byte(), copies):
                    raise ValueError("配对分配改变了副本数")
                gain = metric.gather(-1, plans[name]).double().sum(-1) - metric.gather(
                    -1, base
                ).double().sum(-1)
                if (gain[:, :, ::2] + gain[:, :, 1::2] < -1e-6).any():
                    raise ValueError("配对分配目标低于原配")
            cover = torch.zeros_like(member).scatter_(-1, plans["cover"], True)
            if not (cover[:, :, ::2] ^ cover[:, :, 1::2]).all():
                raise ValueError("单份分配没有覆盖全部联合候选")
        else:
            plans = {"solo": idx}
        plans[kind + "_all"] = torch.arange(2 * k, device=q.device).expand_as(pos)

        for name, choice in plans.items():
            chosen = pos.gather(-1, choice)
            if (chosen[..., 1:] <= chosen[..., :-1]).any() or (chosen[..., 0] < header).any():
                raise ValueError("候选输出乱序、重复或包含系统前缀")
            width = header + choice.size(-1)
            visible = qm.new_ones((b, width))
            torch.cuda.synchronize()
            t0 = time.monotonic()
            past = (
                cache
                if choice.size(-1) == 2 * k
                else gather_heads(cache, torch.cat((header_ids, choice + header), -1))
            )
            amount = sum(z.nbytes for layer in past for z in layer) // b
            torch.cuda.synchronize()
            t1 = time.monotonic()
            pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
            torch.cuda.synchronize()
            t2 = time.monotonic()
            del past
            record(rows, name, pred, done, [width] * b)
            measures = torch.stack(
                (
                    retained(raw, choice).sum(0),
                    retained(score, choice).sum(0),
                    *pair_stats(chosen, native),
                ),
                1,
            )
            for row, (attn, frac, changed, unique, moved) in zip(
                rows, measures.tolist(), strict=True
            ):
                row["results"][name].update(
                    kv_bytes=amount,
                    attention=attn,
                    question_fraction=frac,
                    changed=changed,
                    unique=unique,
                    moved=moved,
                    gather_seconds=(t1 - t0) / b,
                    answer_seconds=(t2 - t1) / b,
                )
        del raw, score, plans

    batch_peak = max(batch_peak, torch.cuda.max_memory_allocated())
    for row in rows:
        row["batch_peak_bytes"] = batch_peak
        for key, anchor in baseline[row["id"]].items():
            answer = row["results"][key]
            if any(answer[f] != anchor[f] for f in ("prediction", "done", "slots")):
                raise ValueError(f"{key} 与原复述答案不符 {row['id']}")
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    if (args.prompt, args.limit) != ("short", 32):
        parser.error("两阶段选位使用原简答协议")
    if args.split == "train" and (args.seed, args.count) != (82201, 192):
        parser.error("校准使用原 192 题")
    if args.split == "dev" and (args.seed != 127613 or args.count is not None):
        parser.error("使用原完整开发集")
    args.budget = 256
    args.probe_batch = 4
    anchors = {"RR": "replay_256_head"}
    if args.split == "dev":
        anchors["solo_all"] = "replay_512_head"
    baseline = {
        row["id"]: {key: row["results"][name] for key, name in anchors.items()}
        for row in completed(args.baseline)
    }
    args.baseline = str(args.baseline)
    run_qa(
        args,
        "candidate",
        partial(evaluate, k=args.budget, probe_batch=args.probe_batch, baseline=baseline),
    )


if __name__ == "__main__":
    main()
