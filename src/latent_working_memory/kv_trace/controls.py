"""区分选位错配的局部影响、通用层脆弱性及对 K/V 配对的依赖。"""

from functools import partial
import random

import torch
from torch.nn import functional as F
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .decoding import greedy_ids, padded, position_ids
from .demand import gather_heads, prepare
from .localize import first_token_reader, index_sets, js_divergence
from .musique import qa_parser, run_qa


def paired_attention(model, read, base, swap, valid):
    """问题在该层的输入固定，反事实分支只替换正文 KV，不送入下一层。"""
    fields = []
    deltas = []
    residual = []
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
        deltas.append(modified[:, -1] - original[:, -1])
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

    norm = model.model.norm
    capture = norm.register_forward_pre_hook(
        lambda module, args: residual.append(args[0][:, -1].float())
    )
    ALL_ATTENTION_FUNCTIONS[backend] = observe
    try:
        reference = read(base)
    finally:
        capture.remove()
        ALL_ATTENTION_FUNCTIONS[backend] = attention
    if len(fields) != len(base):
        raise ValueError("局部注意力未覆盖所有层")
    # 只走最后一个词元的恒等残差支路。对 RMSNorm 求方向导数，再投影到词表。
    (x,) = residual
    delta = torch.stack(deltas)
    variance = x.square().mean(-1, keepdim=True) + norm.variance_epsilon
    dx = delta - x * (delta * x).mean(-1, keepdim=True) / variance
    projected = norm.weight.float() * variance.rsqrt() * dx
    logits = F.linear(projected.bfloat16(), model.lm_head.weight).float()
    estimate = (reference + logits).log_softmax(-1)
    divergence = ((reference - estimate) * reference.exp()).sum(-1, keepdim=True)
    return reference, fields, divergence


def omit_attention(module, inputs, output):
    return torch.zeros_like(output[0]), output[1]


def omit_mlp(module, inputs, output):
    return torch.zeros_like(output)


def noise_response(rows, cache, eligible, read, seed):
    # RippleKV 的扰动公式。完整前缀、首词 KL，两个幅度使用相同的噪声实现。
    reference = read(cache)
    prob = reference.exp()
    generators = [
        torch.Generator(device=eligible.device).manual_seed(
            random.Random(str(seed) + r["id"]).getrandbits(62)
        )
        for r in rows
    ]
    values = []
    for i, (k, v) in enumerate(cache):
        scale = (
            torch.linalg.vector_norm(v.float(), dim=-1, keepdim=True) * eligible[:, None, :, None]
        )
        change = (
            torch.stack(
                [torch.randn(v.shape[1:], device=v.device, generator=g) for g in generators]
            )
            * scale
        )
        stats = []
        for alpha in (0.03, 0.10):
            noisy = (v.float() + alpha * change).to(v.dtype)
            other = read([*cache[:i], (k, noisy), *cache[i + 1 :]])
            stats.append(((reference - other) * prob).sum(-1))
        values.append(torch.stack(stats, 1))
    return values


def self_answer_costs(model, batch, teacher, base, swapped, lengths):
    """用未压缩模型的回答构造目标。左填充后，末尾有效位置依次预测该回答的词元。"""
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    inputs, targets = [], []
    for (row, _, query), seq in zip(batch, teacher, strict=True):
        n = next((j + 1 for j, t in enumerate(seq) if t in stops), len(seq))
        target = seq[:n]
        row["teacher_ids"] = target
        inputs.append(query + target[:-1])
        targets.append(target)
    ids, mask = padded(inputs)
    labels, active = padded(targets)
    n = active.sum(1)
    width = labels.size(1)
    start = (width - n)[:, None]
    pos = lengths[:, None] + position_ids(mask)
    full = torch.cat((mask.new_ones((len(batch), base[0][0].size(2))), mask), 1)

    def score(past):
        logits = model(
            input_ids=ids,
            attention_mask=full,
            position_ids=pos,
            past_key_values=DynamicCache(past),
            use_cache=True,
            logits_to_keep=width,
        ).logits
        loss = F.cross_entropy(
            logits.flatten(0, 1).float(), labels.flatten(), reduction="none"
        ).view_as(active)
        return torch.stack(((loss * active).sum(1) / n, loss.gather(1, start).squeeze(1)), 1)

    reference = score(base)
    return [
        score([*base[:i], other, *base[i + 1 :]]) - reference for i, other in enumerate(swapped)
    ]


def evaluate(tokenizer, model, batch, limit, seed, budget, teacher_limit):
    rows, cache, mask, q, qm, lengths, start, eligible, raw, score = prepare(model, batch)
    head, rotated, _ = index_sets(score, eligible, budget)
    base, swapped = (
        gather_heads(cache, torch.cat((start, indices), -1)) for indices in [head, rotated]
    )
    del raw, score
    noise = noise_response(
        rows, cache, eligible, first_token_reader(model, q, qm, lengths, mask), seed
    )
    teacher, _ = greedy_ids(model, cache, mask, q, qm, lengths, teacher_limit)
    del cache
    answer_costs = self_answer_costs(model, batch, teacher, base, swapped, lengths)
    read = first_token_reader(model, q, qm, lengths, qm.new_ones((len(q), start.size(-1) + budget)))
    reference, errors, direct = paired_attention(model, read, base, swapped, qm)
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
        metrics.append(
            torch.cat((errors[i], torch.stack(out, 1), noise[i], answer_costs[i], direct[i]), 1)
        )
    per_input = torch.stack(metrics, dim=1)
    if not torch.isfinite(per_input).all():
        raise ValueError("逐层控制分数非有限")
    keys = (
        "local",
        "relative",
        "last",
        "no_attention",
        "no_mlp",
        "shift_v",
        "noise_003",
        "noise_010",
        "answer_nll",
        "first_nll",
        "direct_kl",
    )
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
    args.teacher_limit = 32
    run_qa(
        args,
        "layer-controls",
        partial(evaluate, budget=args.budget, teacher_limit=args.teacher_limit),
    )


if __name__ == "__main__":
    main()
