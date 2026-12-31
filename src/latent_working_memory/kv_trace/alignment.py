"""检验固定的少数层是否决定逐头选位的效果。训练集校准后不再按数据集调层。"""

from functools import partial
import json
from pathlib import Path

import torch

from .decoding import greedy
from .demand import gather_heads, measure_coverage, prepare_prefix, question_scores
from .localize import index_sets, retained
from .musique import qa_parser, record, run_qa
from .replay import replay_scores


def policies(head, rotated, shared, profile):
    layers = len(head)

    def mix(base, other, chosen):
        selected = torch.zeros(layers, dtype=torch.bool, device=head.device)
        selected[chosen] = True
        return torch.where(selected[:, None, None, None], other, base)

    yield "head", head
    yield "head_reverse", head.flip(0)
    yield "head_shift", head.roll(1, 0)
    yield "head_swap", rotated
    for kind in ["sensitive", "control"]:
        levels = profile[kind]
        yield f"head_swap_{kind}", mix(head, rotated, levels)
        yield f"head_restore_{kind}", mix(rotated, head, levels)
    yield "layer", shared
    yield "share_js", mix(shared, head, profile["share_js_rank"][:3])
    yield "share_mass", mix(shared, head, profile["share_mass_rank"][:3])
    yield "share_middle", mix(shared, head, [layers // 2 - 1, layers // 2, layers // 2 + 1])


def evaluate(tokenizer, model, batch, limit, seed, budget, profile, selection):
    rows, cache, mask, q, qm, lengths, start, eligible = prepare_prefix(model, batch)
    if not torch.all(eligible.sum(1) >= budget):
        raise ValueError("正文短于选位预算")
    if selection == "replay":
        contexts = [ctx for _, ctx, _ in batch]
        score = replay_scores(tokenizer, model, cache, mask, contexts, start.size(-1))
    else:
        raw, score = question_scores(model.model, cache, mask, qm, eligible, input_ids=q)
    head, rotated, shared = index_sets(score, eligible, budget)
    if selection == "replay":
        # 选位已完成。额外的真实问题注意力只供成本比较，不进入任何索引。
        raw, _ = question_scores(model.model, cache, mask, qm, eligible, input_ids=q)
    if len(profile["share_js_rank"]) != len(head):
        raise ValueError("校准层数不一致")
    pred, done = greedy(model, tokenizer, cache, mask, q, qm, lengths, limit)
    record(rows, "full", pred, done, lengths.tolist())
    header = start.size(-1)
    slots = [header + budget] * len(rows)
    visible = mask.new_ones((len(rows), slots[0]))
    offsets = mask.size(1) - lengths
    counts = {}
    native = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, head, True)
    original = retained(raw, head).sum(0)
    per_layer = head.flatten(2).sort(-1).values
    for name, idx in policies(head, rotated, shared, profile):
        keep = torch.cat((start, idx), -1)
        if (keep[..., 1:] <= keep[..., :-1]).any():
            raise ValueError("预算出现重复或模板位置")
        if name.startswith(("head_swap", "head_restore")) and not torch.equal(
            idx.flatten(2).sort(-1).values, per_layer
        ):
            raise ValueError("同层置换改变了该层位置副本数")
        # 只搬选择索引，所有实际读取的 K 与 V 各自属于原层和原头。
        past = gather_heads(cache, keep)
        pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
        record(rows, name, pred, done, slots)
        measure_coverage(rows, name, score, idx, offsets, counts)
        mass = retained(raw, idx).sum(0)
        replaced = (~native.gather(-1, idx)).float().mean((0, 2, 3))
        quality = torch.stack((mass, original - mass, replaced), 1).tolist()
        for row, (value, loss, fraction) in zip(rows, quality, strict=True):
            row["results"][name].update(attention=value, loss=loss, changed=fraction)
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--selection", choices=("question", "replay"), default="question")
    args = parser.parse_args()
    args.profile = json.loads(args.profile.read_text())
    if args.profile["model"] != args.model or args.prompt != "short" or args.budget < 1:
        raise ValueError("校准模型、提示或预算错误")
    run_qa(
        args,
        "alignment",
        partial(evaluate, budget=args.budget, profile=args.profile, selection=args.selection),
    )


if __name__ == "__main__":
    main()
