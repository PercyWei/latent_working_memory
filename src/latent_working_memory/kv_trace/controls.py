"""区分选位错配的局部影响、通用层脆弱性及对 K/V 配对的依赖。"""

from functools import partial

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .demand import gather_heads, prepare
from .localize import first_token_reader, index_sets, js_divergence
from .musique import qa_parser, run_qa


def paired_attention(read, base, swap, valid):
    """问题在该层的输入固定，反事实分支只替换正文 KV，不送入下一层。"""
    fields = []
    backend = "flash_attention_2"
    attention = ALL_ATTENTION_FUNCTIONS[backend]

    def observe(module, query, key, value, attention_mask, **settings):
        before = attention(module, query, key, value, attention_mask, **settings)
        k, v = swap[len(fields)]
        n = k.size(2)
        new_k = torch.cat((k, key[:, :, n:]), 2)
        new_v = torch.cat((v, value[:, :, n:]), 2)
        after = attention(module, query, new_k, new_v, attention_mask, **settings)
        original = module.o_proj(before[0].flatten(2)).float()
        modified = module.o_proj(after[0].flatten(2)).float()
        squared = (original - modified).square().mean(-1)
        change = (squared * valid).sum(-1)
        energy = (original.square().mean(-1) * valid).sum(-1)
        fields.append(
            torch.stack(
                (
                    (change / valid.sum(-1)).sqrt(),
                    (change / energy).sqrt(),
                    squared[:, -1].sqrt(),
                ),
                dim=1,
            )
        )
        return before

    ALL_ATTENTION_FUNCTIONS[backend] = observe
    try:
        reference = read(base)
    finally:
        ALL_ATTENTION_FUNCTIONS[backend] = attention
    if len(fields) != len(base):
        raise ValueError("局部注意力未覆盖所有层")
    return reference, fields


def omit_attention(module, inputs, output):
    return torch.zeros_like(output[0]), output[1]


def omit_mlp(module, inputs, output):
    return torch.zeros_like(output)


def evaluate(tokenizer, model, batch, limit, seed, budget):
    rows, cache, _, q, qm, lengths, start, eligible, raw, score = prepare(model, batch)
    head, rotated, _ = index_sets(score, eligible, budget)
    base, swapped = (
        gather_heads(cache, torch.cat((start, indices), -1)) for indices in [head, rotated]
    )
    del cache, raw, score
    read = first_token_reader(model, q, qm, lengths, base)
    reference, errors = paired_attention(read, base, swapped, qm)
    if not torch.equal(reference, read(base)):
        raise ValueError("测量局部误差影响了未轮换读出")
    metrics = []
    for i, layer in enumerate(model.model.layers):
        out = []
        for block, hook in ((layer.self_attn, omit_attention), (layer.mlp, omit_mlp)):
            handle = block.register_forward_hook(hook)
            try:
                out.append(js_divergence(reference, read(base)))
            finally:
                handle.remove()
        k, v = base[i]
        moved = torch.cat((v[:, :, :-budget], v[:, :, -budget:].roll(budget // 2, 2)), 2)
        other = read([*base[:i], (k, moved), *base[i + 1 :]])
        out.append(js_divergence(reference, other))
        metrics.append(torch.cat((errors[i], torch.stack(out, 1)), 1))
    per_input = torch.stack(metrics, dim=1)
    if not torch.isfinite(per_input).all():
        raise ValueError("逐层控制分数非有限")
    keys = ("local", "relative", "last", "no_attention", "no_mlp", "shift_v")
    for row, per_layer in zip(rows, per_input.tolist(), strict=True):
        for i, stats in enumerate(per_layer):
            row["results"][str(i)] = dict(zip(keys, stats, strict=True))
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    if (args.split, args.count, args.seed, args.prompt, args.limit, args.budget) != (
        "train",
        256,
        91301,
        "short",
        1,
        64,
    ):
        raise ValueError("控制实验需使用同一份训练校准集")
    run_qa(args, "layer-controls", partial(evaluate, budget=args.budget))


if __name__ == "__main__":
    main()
