"""Qwen3-32B 双卡复核。相同问题、不同前缀作为互不连通的批次行共同解码。"""

from functools import partial
from pathlib import Path

import torch

from .budgets import assignment_solver
from .decoding import greedy, greedy_ids
from .demand import gather_heads
from .factors import distractors, factor_masks, paired_scores, record_measures
from .musique import qa_parser, record, run_qa


def prepare(builder, data, path, seed, verify):
    distractors(builder, data, path, seed)
    if verify:
        data[0][0]["verify_order"] = True


def evaluate(tokenizer, model, batch, limit, seed, solve, k):
    rows, cache, mask, q, qm, lengths, start, raw, d, qscore, native = paired_scores(
        model, batch, k, False
    )
    b = len(rows)
    if len(cache) != 64 or any(
        z.device != torch.device("cuda", i // 32) or z.shape != (b, 8, mask.size(1), 128)
        for i, layer in enumerate(cache)
        for z in layer
    ):
        raise ValueError("32B 缓存层、形状或设备错误")
    pred, stopped = greedy(model, tokenizer, cache, mask, q, qm, lengths, limit)
    record(rows, "full", pred, stopped, lengths.tolist())
    banks = {}
    diagnostics = {}
    for name, idx, values in factor_masks(rows, mask.size(1), raw, d, qscore, native, solve, False):
        banks[name] = idx
        diagnostics[name] = values
    banks["question_rotation"] = native["Q"].roll(1, 2)
    banks["donor_rotation"] = native["D"].roll(1, 2)
    banks["repeat"] = native["Q"]
    slots = start.size(-1) + k
    copies = []
    for idx in banks.values():
        chosen = torch.cat((start, idx), -1)
        if (chosen[..., 1:] <= chosen[..., :-1]).any():
            raise ValueError("32B 掩码重复或乱序")
        copies.append(gather_heads(cache, chosen))
    del cache
    past = [
        tuple(torch.cat(z, 0) for z in zip(*layers, strict=True))
        for layers in zip(*copies, strict=True)
    ]
    del copies
    nq = len(banks)
    visible = qm.new_ones((nq * b, slots))
    question = q.repeat(nq, 1)
    question_mask = qm.repeat(nq, 1)
    origins = lengths.repeat(nq)
    ids, done = greedy_ids(model, past, visible, question, question_mask, origins, limit)
    if rows[0].get("verify_order"):
        reverse = [tuple(z.flip(0) for z in layer) for layer in past]
        rid, rdone = greedy_ids(
            model, reverse, visible, question.flip(0), question_mask.flip(0), origins.flip(0), limit
        )
        if (rid[::-1], rdone[::-1]) != (ids, done):
            raise ValueError("倒置批次后的作答与原结果不符")
        print("首批倒置后全部生成词元和停止状态相同", flush=True)
    a = list(banks).index("QQQ") * b
    if (ids[a : a + b], done[a : a + b]) != (ids[-b:], done[-b:]):
        raise ValueError("批内重复端点不符")
    decoded = tokenizer.batch_decode(ids, skip_special_tokens=True)
    for i, name in enumerate(banks):
        part = slice(i * b, (i + 1) * b)
        record(rows, name, [s.strip() for s in decoded[part]], done[part], [slots] * b)
        if name in diagnostics:
            record_measures(rows, name, diagnostics[name])
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--donors", required=True)
    parser.add_argument("--solver", required=True)
    args = parser.parse_args()
    if (args.model, args.prompt, args.limit) != ("Qwen3-32B", "short", 32) or Path(
        args.donors
    ).name != "musique_ans_v1.0_train.jsonl":
        parser.error("32B 复核沿用原供体和简答协议")
    if args.split == "train" and (args.count, args.seed) != (192, 82201):
        parser.error("校准沿用 192 道训练题")
    if args.split == "dev" and (args.count is not None or args.seed != 127613):
        parser.error("完整 dev 评估参数不符")
    args.budget = 64
    args.donor_seed = 472901
    run_qa(
        args,
        "scale",
        partial(evaluate, solve=assignment_solver(args.solver), k=args.budget),
        prepare_queries=partial(
            prepare, path=args.donors, seed=args.donor_seed, verify=args.split == "train"
        ),
    )


if __name__ == "__main__":
    main()
