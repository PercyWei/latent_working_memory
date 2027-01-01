"""用同一注意力评分规则交叉位置集合、各位置的副本数和头间分配。"""

from collections import defaultdict
from functools import partial
import json
from pathlib import Path
import random

import torch

from benchmarks.longbench_qa.data import SUBSET_QUESTION_FORMATS
from . import short_read
from .budgets import assignment_solver, crossed
from .decoding import greedy_ids, padded
from .demand import gather_heads, prepare_prefix, question_scores
from .localize import index_sets, retained
from .musique import QUESTION_FORMAT, SHORT, qa_parser, record, run_qa


def distractors(builder, data, path, seed):
    # 用模板中问题前后的固定文字做相同切分，逐题核对与真实渲染相同。
    start = "Context."
    suffix = builder.parts().suffix
    subset = data[0][0].get("longbench_subset")
    template = SUBSET_QUESTION_FORMATS[subset] if subset else QUESTION_FORMAT + SHORT

    def query_ids(text):
        s = start + template.format(question=text) + suffix
        enc = builder.tokenizer(s, add_special_tokens=False, return_offsets_mapping=True)
        return enc.input_ids[enc.char_to_token(len(start) + 2) :]

    pool = defaultdict(list)
    with Path(path).open() as f:
        for line in f:
            x = json.loads(line)
            ids = query_ids(x["question"])
            pool[len(ids)].append((x["_id" if subset else "id"], x["question"], ids))
    rng = random.Random(seed)
    for group in pool.values():
        rng.shuffle(group)
    hits = 0
    for row, _, q in data:
        if q != query_ids(row["question"]):
            raise ValueError("替代问题边界与真实问题渲染不一致")
        parts = set() if subset else set(row["id"].split("__")[1].split("_"))
        for n in sorted(pool, key=lambda k: (abs(k - len(q)), k)):
            group = pool[n]
            found = next(
                (
                    i
                    for i in range(len(group) - 1, -1, -1)
                    if group[i][1] != row["question"]
                    and (not parts or parts.isdisjoint(group[i][0].split("__")[1].split("_")))
                ),
                None,
            )
            if found is None:
                continue
            row["donor_id"], _, row["donor_tokens"] = group.pop(found)
            row["donor_length"] = n
            hits += n == len(q)
            break
        else:
            raise ValueError("缺少与原始问题分开的替代题")
    print(f"同长替代问题 {hits}/{len(data)}", flush=True)


def counts(idx, width):
    shape = (*idx.shape[:2], width)
    t = idx.flatten(2)
    return idx.new_zeros(shape, dtype=torch.int32).scatter_add_(
        -1, t, torch.ones_like(t, dtype=torch.int32)
    )


def rank_scores(scores, eligible):
    # 并列的词元同分。严格高于当前位置的正文词元数即降序序列的左插入点。
    missing = ~eligible[None, :, None]
    cost = (-scores).masked_fill_(missing, torch.inf)
    better = torch.searchsorted(cost.sort(-1).values, cost, out_int32=True)
    return (eligible.sum(-1, dtype=torch.int32)[None, :, None, None] - better).float()


def ordinal_regret(scores, copies, original, matched):
    # 各头极差之和至多为 1。消去固定列后，最坏损失等于最大的排名前缀亏空。
    h, quota = original.shape[-2:]
    variable = (copies > 0) & (copies < h)
    k = quota - (copies == h).sum(-1)
    active = scores.masked_fill(~variable[:, :, None], 0)
    top = active.topk(quota).values
    cutoff = (k - 1).clamp_min(0)[:, :, None, None].expand(-1, -1, h, 1)
    threshold = top.gather(-1, cutoff)
    required = (top > threshold).sum(-1)

    def loss(idx):
        kept = active.gather(-1, idx)
        missed = required - (kept > threshold).sum(-1)
        lower = k[:, :, None] - (kept >= threshold).sum(-1)
        return torch.maximum(missed, lower).amax(-1)

    before, after = loss(original), loss(matched)
    if ((before == 0) & (after > 0)).any() or (after > k).any():
        raise ValueError("排名最优解与可行前缀上界冲突")
    return torch.stack((k, before, after), -1).transpose(0, 1).tolist()


def paired_scores(model, batch, budget, rank_only):
    rows, cache, mask, q, qm, lengths, start, eligible = prepare_prefix(model, batch)
    d, dm = padded([r.pop("donor_tokens") for r in rows])
    if (lengths + dm.sum(1) > model.config.max_position_embeddings).any():
        raise ValueError("替代问题超过模型窗口")
    raw_d, score_d = question_scores(model.model, cache, mask, dm, eligible, input_ids=d)
    del raw_d
    raw, score_q = question_scores(model.model, cache, mask, qm, eligible, input_ids=q)
    native = {k: index_sets(s, eligible, budget)[0] for k, s in (("D", score_d), ("Q", score_q))}
    if rank_only:
        score_d = rank_scores(score_d, eligible)
        score_q = rank_scores(score_q, eligible)
    return rows, cache, mask, q, qm, lengths, start, raw, score_d, score_q, native


def fixed_support_masks(width, orig, own, other, solve):
    """固定同一份位置集合，依次返回两种列配额和各自的两种分配。"""
    fixed, displaced = crossed(orig, other, solve)
    changed, _ = crossed(orig, other, solve, support=True)
    restored, alt_displaced = crossed(changed, own, solve)
    base = counts(orig, width)
    alt = counts(changed, width)
    if (
        not torch.equal(base > 0, alt > 0)
        or not torch.equal(counts(fixed, width), base)
        or not torch.equal(counts(restored, width), alt)
    ):
        raise ValueError("列集合或各列配额改变")
    return (orig, fixed, base, displaced), (restored, changed, alt, alt_displaced)


def factor_masks(rows, width, raw, score_d, score_q, native, solve, rank_only):
    head_mean = score_q.mean(2)
    total = score_q.sum((0, 2, 3))
    for row in rows:
        row["margins"] = {}
    for a, b, own, other in [("D", "Q", score_d, score_q), ("Q", "D", score_q, score_d)]:
        # a 固定每层的位置集合。中间字母选择列和，最后字母确定读者。
        orig = native[a]
        (_, fixed, base, displaced), (restored, changed, alt, alt_displaced) = fixed_support_masks(
            width, orig, own, other, solve
        )
        # 随机打乱各层的行（含固定点）有封闭形式的分数与改动数期望。
        for tag, c, actual in ((a + a, base, displaced), (a + b, alt, alt_displaced)):
            expected = (c * head_mean).sum((0, 2)) / total
            distance = (c * (1 - c / orig.size(2))).sum((0, 2)) / (orig.numel() // len(rows))
            metrics = torch.stack((expected, distance, actual), 1)
            for row, (score, random_change, change) in zip(rows, metrics.tolist(), strict=True):
                row["margins"][tag] = dict(
                    random_score=score, random_change=random_change, change=change
                )
        if rank_only:
            for row, loss in zip(rows, ordinal_regret(other, base, orig, fixed), strict=True):
                row["margins"][a + a]["regret"] = loss
        source = torch.zeros_like(raw, dtype=torch.bool).scatter_(-1, orig, True)
        for name, idx in [
            (a + a + a, orig),
            (a + a + b, fixed),
            (a + b + b, changed),
            (a + b + a, restored),
        ]:
            c = base if name[0] == name[1] else alt
            measures = torch.stack(
                (
                    retained(raw, idx).sum(0),
                    retained(score_q, idx).sum(0),
                    retained(score_d, idx).sum(0),
                    (~source.gather(-1, idx)).float().mean((0, 2, 3)),
                    (c > 0).float().sum(-1).mean(0),
                    (base - c).clamp_min_(0).sum((0, 2)) / (idx.numel() // len(rows)),
                ),
                1,
            )
            yield name, idx, measures


def record_measures(rows, name, measures):
    for row, nums in zip(rows, measures.tolist(), strict=True):
        row["results"][name].update(
            zip(
                ("attention", "q_score", "d_score", "changed", "support", "copies_changed"),
                nums,
                strict=True,
            )
        )


def evaluate(tokenizer, model, batch, limit, seed, solve, budget, rank_only=False):
    rows, cache, mask, q, qm, lengths, start, raw, score_d, score_q, native = paired_scores(
        model, batch, budget, rank_only
    )
    width = mask.size(1)
    slots = start.size(-1) + budget
    visible = mask.new_ones((len(rows), slots))
    long_extension = limit == 128 and "longbench_subset" in rows[0]
    decode = short_read.greedy_ids if long_extension else greedy_ids
    verify_batch = long_extension and not short_read.capture.cache_info().misses
    for name, idx, measures in factor_masks(
        rows, width, raw, score_d, score_q, native, solve, rank_only
    ):
        keep = torch.cat((start, idx), -1)
        if (keep[..., 1:] <= keep[..., :-1]).any():
            raise ValueError("位置列表出现重复或越界")
        past = gather_heads(cache, keep)
        ids, done = decode(model, past, visible, q, qm, lengths, limit)
        if verify_batch and (ids, done) != greedy_ids(model, past, visible, q, qm, lengths, limit):
            raise ValueError(f"延长生成时 CUDA 图与原生解码不同 {name}")
        del past
        texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
        record(rows, name, [s.strip() for s in texts], done, [slots] * len(rows))
        if limit == 128:
            eos = model.generation_config.eos_token_id
            stops = set(eos if isinstance(eos, list) else [eos])
            short = [tokens[:32] for tokens in ids]
            decoded = tokenizer.batch_decode(short, skip_special_tokens=True)
            for r, tokens, answer in zip(rows, short, decoded, strict=True):
                r["results"][name].update(
                    short=answer.strip(), short_done=not stops.isdisjoint(tokens)
                )
        record_measures(rows, name, measures)
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--donors", required=True)
    parser.add_argument("--solver", required=True)
    parser.add_argument("--rank-only", action="store_true")
    parser.add_argument("--budget", type=int, choices=(64, 256), default=64)
    args = parser.parse_args()
    if args.budget == 256 and (args.split, args.count, args.limit, args.rank_only) != (
        "dev",
        None,
        32,
        False,
    ):
        parser.error("256 槽对照仅使用完整 MuSiQue dev、原始分数和 32 词元上限")
    if args.rank_only and (args.split, args.count, args.limit) != ("dev", None, 32):
        parser.error("头内排名对照使用完整 MuSiQue dev 和 32 词元上限")
    if args.prompt != "short" or Path(args.donors).name != "musique_ans_v1.0_train.jsonl":
        parser.error("须使用训练集替代问题及短答案协议")
    if args.limit != 32 and not (
        args.split == "dev"
        and args.limit == 128
        and args.model in ("Qwen3-4B-Instruct-2507", "Mistral-7B-Instruct-v0.2")
    ):
        parser.error("标准答案上限 32，另对 Qwen3 和 Mistral 复核 128 词元")
    if args.split == "train" and (args.count, args.seed) != (192, 82201):
        parser.error("初筛使用同一批 192 道训练题")
    args.donor_seed = 472901
    study = "extended-factors" if args.limit == 128 else "three-factors"
    if args.budget == 256:
        study = "wide-factors"
    run_qa(
        args,
        "rank-factors" if args.rank_only else study,
        partial(
            evaluate,
            solve=assignment_solver(args.solver),
            budget=args.budget,
            rank_only=args.rank_only,
        ),
        prepare_queries=partial(distractors, path=args.donors, seed=args.donor_seed),
    )


if __name__ == "__main__":
    main()
