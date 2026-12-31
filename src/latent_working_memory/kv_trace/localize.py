"""用无标签的首词分布变化定位依赖逐头选位的层。"""

from functools import partial
import math

import torch
from transformers import DynamicCache

from .decoding import position_ids
from .demand import gather_heads, prepare
from .musique import qa_parser, run_qa


def js_divergence(a, b):
    mean = torch.logaddexp(a, b) - math.log(2)
    return ((a.exp() * (a - mean)).sum(-1) + (b.exp() * (b - mean)).sum(-1)) / 2


def index_sets(score, eligible, budget):
    head = (
        score.masked_fill(~eligible[None, :, None], -torch.inf)
        .topk(budget, dim=-1)
        .indices.sort(-1)
        .values
    )
    shared = (
        score.mean(2, keepdim=True)
        .masked_fill(~eligible[None, :, None], -torch.inf)
        .topk(budget, dim=-1)
        .indices.sort(-1)
        .values
    )
    return head, head.roll(1, 2), shared.expand_as(head)


def retained(values, indices):
    return values.gather(-1, indices).sum((2, 3)) / values.sum((0, 2, 3))[None, :]


def first_token_reader(model, q, qm, lengths, visible):
    mask = torch.cat((visible, qm), 1)
    positions = lengths[:, None] + position_ids(qm)

    def read(past):
        logits = model(
            input_ids=q,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=DynamicCache(past),
            use_cache=True,
            logits_to_keep=1,
        ).logits[:, -1]
        return logits.float().log_softmax(-1)

    return read


def evaluate(tokenizer, model, batch, limit, seed, budget):
    rows, cache, mask, q, qm, lengths, start, eligible, raw, score = prepare(model, batch)
    head, shift, shared = index_sets(score, eligible, budget)
    base = gather_heads(cache, torch.cat((start, head), -1))
    read = first_token_reader(model, q, qm, lengths, qm.new_ones((len(q), start.size(-1) + budget)))
    reference = read(base)
    ref_mass = retained(raw, head)
    ref_score = retained(score, head)
    native = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, head, True)
    for mode, selected in [("shift", shift), ("share", shared)]:
        other = gather_heads(cache, torch.cat((start, selected), -1))
        rows_changed = (~native.gather(-1, selected)).float().mean((2, 3))
        loss = ref_mass - retained(raw, selected)
        cost = ref_score - retained(score, selected)
        metrics = []
        for i, layer in enumerate(other):
            modified = read([*base[:i], layer, *base[i + 1 :]])
            js = js_divergence(reference, modified)
            flip = (reference.argmax(-1) != modified.argmax(-1)).float()
            metrics.append(torch.stack((js, flip, loss[i], cost[i], rows_changed[i]), dim=-1))
        stats = torch.stack(metrics, dim=1)
        if not torch.isfinite(stats).all():
            raise ValueError("非有限统计")
        for row, per_layer in zip(rows, stats.tolist(), strict=True):
            for i, vals in enumerate(per_layer):
                row["results"][f"{mode}_{i}"] = dict(
                    zip(["js", "flip", "mass_loss", "score_loss", "changed"], vals, strict=True)
                )
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    if args.prompt != "short" or args.split != "train" or args.limit != 1 or args.budget < 1:
        raise ValueError("层定位使用固定短语提示的训练题与首词分布")
    run_qa(args, "single-layer-alignment", partial(evaluate, budget=args.budget))


if __name__ == "__main__":
    main()
