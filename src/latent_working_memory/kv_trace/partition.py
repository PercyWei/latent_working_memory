"""每层每个正文位置恰好分配给一个 KV 头。各头长度相差至多一。"""

from functools import partial
from pathlib import Path
import random

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .budgets import assignment_solver, batch_replay, crossed, support_coverage
from .decoding import greedy_ids, padded
from .demand import gather_heads, prepare_prefix, question_scores
from .factors import counts, distractors
from .localize import index_sets, retained
from .musique import qa_parser, record, run_qa


def partition_masks(rows, lengths, width, scores, solve, seed):
    layers, batch, h, _ = scores["Q"].shape
    device = lengths.device
    heads = torch.arange(h, device=device)
    quota = (lengths[:, None] + h - 1 - heads) // h
    k = int(quota.max())
    slot = torch.arange(k, device=device)
    live = slot < quota[:, :, None]
    offset = (width - lengths)[:, None, None]
    index = (quota.cumsum(1) - quota)[:, :, None] + slot
    dummy = width + (slot - quota[:, :, None]).clamp_min(0)
    block = torch.where(live, offset + index, dummy).expand(layers, -1, -1, -1)
    stripe = torch.where(live, offset + slot * h + heads[:, None], dummy)
    yield "block", block, live
    yield "stripe", stripe.expand_as(block), live

    draws = []
    for row in rows:
        rng = torch.Generator(device=device).manual_seed(
            random.Random(f"{seed}/{row['id']}").getrandbits(63)
        )
        draws.append(torch.rand((layers, width), device=device, generator=rng))
    eligible = torch.arange(width, device=device) >= offset[:, 0]
    order = torch.stack(draws, 1).masked_fill_(~eligible[None], torch.inf).argsort(-1)
    ranks = index.masked_fill(~live, 0).flatten(1).expand(layers, -1, -1)
    random_ids = order.gather(-1, ranks).view_as(block)
    yield "random", torch.where(live, random_ids, dummy).sort(-1).values, live

    # 每个补齐列为所有头共有，至多一列只属于短头。每头不超过 k 个补齐列。
    # 若最后一列给错，长头与短头交换它和一个真实位置可使奖励净增至少 1。
    bonus = (slot < k - quota[:, :, None]).float() * 2.0
    for name, score in scores.items():
        if score.amin() < 0 or score.amax() > 1:
            raise ValueError("正文评分超出单位置上界")
        padded_scores = torch.cat((score, bonus.expand(layers, -1, -1, -1)), -1)
        assignment, _ = crossed(block, padded_scores, solve)
        if not torch.equal(assignment < width, live.expand_as(assignment)):
            raise ValueError("分配改变了不等长的行配额")
        yield name, assignment, live
        top = score.masked_fill(~eligible[None, :, None], -torch.inf).topk(k, dim=-1).indices
        yield "free_" + name, torch.where(live, top, dummy).sort(-1).values, live


def head_read(model, past, prefix, q, qm, lengths, limit, check=False):
    # 普通 FA2 把一行前缀掩码共用于所有 KV 头。这里把头并入 batch，
    # 每一组查询头只使用对应的那一行真实前缀。模型的其他计算仍使用原 batch。
    batch, heads, width = prefix.shape
    backend = "flash_attention_2"
    original = ALL_ATTENTION_FUNCTIONS[backend]
    visible = torch.cat((prefix, qm[:, None].expand(-1, heads, -1)), -1)
    tail = visible.new_ones((batch, heads, limit))
    visible = torch.cat((visible, tail), -1)

    def read(module, query, key, value, attention_mask, **settings):
        _, q_heads, tokens, d = query.shape
        g = q_heads // heads
        valid = visible[:, :, : key.size(2)]
        output, _ = original(
            module,
            query.reshape(batch * heads, g, tokens, d),
            key.reshape(batch * heads, 1, -1, d),
            value.reshape(batch * heads, 1, -1, d),
            valid.flatten(0, 1),
            **settings,
        )
        output = (
            output.view(batch, heads, tokens, g, d)
            .transpose(1, 2)
            .reshape(batch, tokens, q_heads, d)
        )
        if check and tokens > 1:
            parts = []
            for h in range(heads):
                sub, _ = original(
                    module,
                    query[:, h * g : (h + 1) * g],
                    key[:, h : h + 1],
                    value[:, h : h + 1],
                    valid[:, h],
                    **settings,
                )
                parts.append(sub)
            if not torch.equal(torch.cat(parts, 2), output):
                raise ValueError(f"逐 KV 头与合并后的问题读出不符 {module.layer_idx}")
        return output, None

    ALL_ATTENTION_FUNCTIONS[backend] = read
    try:
        return greedy_ids(model, past, qm.new_ones((batch, width)), q, qm, lengths, limit)
    finally:
        ALL_ATTENTION_FUNCTIONS[backend] = original


def evaluate(tokenizer, model, batch, limit, seed, probe_batch, solve, check):
    rows, cache, mask, q, qm, lengths, start, eligible = prepare_prefix(model, batch)
    layers, batch_size, heads, header = start.shape
    width = mask.size(1)
    doc = lengths - header
    replay = batch_replay(
        tokenizer, model, cache, mask, [c for _, c, _ in batch], header, probe_batch
    )
    d, dm = padded([row.pop("donor_tokens") for row in rows])
    if (lengths + dm.sum(1) > model.config.max_position_embeddings).any():
        raise ValueError("供题与原文超过模型窗口")
    _, donor = question_scores(model.model, cache, mask, dm, eligible, input_ids=d)
    raw, pooled = question_scores(model.model, cache, mask, qm, eligible, input_ids=q)
    if check:
        original = index_sets(pooled, eligible, 64)[0]
        past = gather_heads(cache, torch.cat((start, original), -1))
        same = mask.new_ones((batch_size, heads, header + 64))
        actual = head_read(model, past, same, q, qm, lengths, limit)
        if actual != greedy_ids(model, past, same[:, 0], q, qm, lengths, limit):
            raise ValueError("等长分组与普通 FA2 生成结果不同")
        del past

    slots = (doc.double() / heads + header).tolist()
    for row, n in zip(rows, doc.tolist(), strict=True):
        row["document"] = n
        row["heads"] = heads
        row["header"] = header
        row["effective_bytes"] = (n + header * heads) * layers * cache[0][0].size(-1) * 4
    scores = {"R": replay, "D": donor, "Q": pooled}
    views = list(partition_masks(rows, doc, width, scores, solve, seed))
    q_idx = next(idx for name, idx, _ in views if name == "Q")
    q_member = torch.zeros(
        (layers, batch_size, heads, width + q_idx.size(-1)), device=mask.device, dtype=torch.bool
    ).scatter_(-1, q_idx, True)
    support = torch.zeros_like(eligible)
    for m, (row, offset) in enumerate(zip(rows, (width - lengths).tolist(), strict=True)):
        for i in row["support"]:
            a, b = row["starts"][i : i + 2]
            support[m, offset + a : offset + b] = True
    for name, idx, live in views:
        seen = counts(idx, width + idx.size(-1))[..., :width]
        if not torch.equal(seen.sum(-1), doc.expand(layers, -1)):
            raise ValueError("正文 KV 总量不符")
        if not name.startswith("free_") and not torch.equal(seen, eligible.expand_as(seen)):
            raise ValueError("每个正文位置须恰好出现一次")
        real = idx.masked_fill(~live, 0)
        past = gather_heads(cache, torch.cat((start, real), -1))
        prefix = torch.cat((mask.new_ones((batch_size, heads, header)), live), -1)
        pad = ~prefix.bool().unsqueeze(-1)
        for layer in past:
            for z in layer:
                z.masked_fill_(pad, 0)
        allocated = sum(z.nbytes for layer in past for z in layer) // batch_size
        ids, done = head_read(model, past, prefix, q, qm, lengths, limit, check and name == "Q")
        del past
        texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
        record(rows, name, [s.strip() for s in texts], done, slots)
        support_coverage(rows, name, real, eligible, width - lengths)
        measures = torch.stack(
            (
                retained(raw, real).sum(0),
                *(retained(x, real).sum(0) for x in scores.values()),
                (seen > 0).float().sum(-1).mean(0) / doc,
                ((seen > 0) & support).float().sum(-1).mean(0) / support.sum(1),
                (~q_member.gather(-1, idx)).float().sum((2, 3)).mean(0) / doc,
            ),
            1,
        )
        for row, vals in zip(rows, measures.tolist(), strict=True):
            row["allocated_bytes"] = allocated
            row["results"][name].update(
                zip(
                    (
                        "attention",
                        "replay",
                        "donor",
                        "question",
                        "fraction",
                        "support_layer",
                        "changed",
                    ),
                    vals,
                    strict=True,
                )
            )
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--solver", required=True)
    parser.add_argument("--donors", required=True)
    parser.add_argument("--probe-batch", type=int, required=True)
    args = parser.parse_args()
    if (args.limit, args.prompt, Path(args.donors).name) != (
        32,
        "short",
        "musique_ans_v1.0_train.jsonl",
    ):
        parser.error("使用训练集供题和 32 词元短回答协议")
    if args.split == "train" and (args.count, args.seed) != (192, 82201):
        parser.error("校准使用固定 192 题")
    args.donor_seed = 472901
    run_qa(
        args,
        "partition",
        partial(
            evaluate,
            probe_batch=args.probe_batch,
            solve=assignment_solver(args.solver),
            check=args.split == "train",
        ),
        prepare_queries=partial(distractors, path=args.donors, seed=args.donor_seed),
    )


if __name__ == "__main__":
    main()
