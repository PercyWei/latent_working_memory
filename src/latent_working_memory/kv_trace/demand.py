"""从完整前缀上的一次问题前向取得分数，只把选择出来的前缀 KV 交给实际答题。"""

from functools import partial
import random

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .decoding import encode_prefix, greedy, padded, position_ids
from .musique import qa_parser, record, run_qa


def question_mask(mask, qm):
    width = qm.size(1)
    length = mask.size(1)
    query_indices = torch.arange(width, device=qm.device)
    all_keys = torch.arange(length + width, device=qm.device)
    return (all_keys[None, :] <= length + query_indices[:, None])[None, None] & torch.cat(
        (mask, qm), 1
    )[:, None, None, :].bool()


def prefix_logits(module, query, key, allowed):
    batch, _, width, _ = query.shape
    length = key.size(2) - width
    h = key.size(1)
    g = query.size(1) // h
    x = query.reshape(batch, h, g * width, -1)
    raw = (x @ key.transpose(-2, -1)).float().view(batch, h, g, width, length + width)
    return raw.mul_(module.scaling).masked_fill_(~allowed[:, :, None], -torch.inf)


def prefix_attention(module, query, key, allowed, qm):
    logits = prefix_logits(module, query, key, allowed)
    g = logits.size(2)
    p = logits.softmax(-1)[..., : key.size(2) - qm.size(1)]
    return (p * qm[:, None, None, :, None]).sum((2, 3)) / (g * qm.sum(1)[:, None, None])


def observed_attention(decoder, cache, mask, qm, eligible, lengths, audit=None, **inputs):
    """给每层、每个 KV 头、每个前缀 token 打分。逐层计算 Q × (N + Q)，不保留稠密注意力矩阵。"""
    allowed = question_mask(mask, qm)
    scores = []
    backend = "flash_attention_2"
    original = ALL_ATTENTION_FUNCTIONS[backend]

    def observe(module, query, key, value, attention_mask, **settings):
        # 此处截取实际使用的 post-RoPE Q、K；模型前向仍调用原始 FlashAttention 2。
        device = query.device
        weight = prefix_attention(module, query, key, allowed.to(device), qm.to(device))
        weight = weight.to(mask.device).masked_fill_(~eligible[:, None], 0.0)
        scores.append(weight)
        if audit is not None:
            audit(len(scores) - 1, module, query, key, value)
        return original(module, query, key, value, attention_mask, **settings)

    ALL_ATTENTION_FUNCTIONS[backend] = observe
    try:
        decoder(
            **inputs,
            attention_mask=torch.cat((mask, qm), 1),
            position_ids=lengths[:, None] + position_ids(qm),
            past_key_values=DynamicCache(cache),
            use_cache=True,
        )
    finally:
        ALL_ATTENTION_FUNCTIONS[backend] = original
    if len(scores) != len(cache):
        raise ValueError("未能观测所有层的注意力")
    raw = torch.stack(scores)
    if not torch.isfinite(raw).all():
        raise ValueError("非有限注意力统计")
    return raw


def question_scores(decoder, cache, mask, qm, eligible, **inputs):
    raw = observed_attention(decoder, cache, mask, qm, eligible, mask.sum(1), **inputs)
    pooled = F.avg_pool1d(raw.flatten(0, 1), 5, stride=1, padding=2).view_as(raw)
    return raw, pooled.masked_fill_(~eligible[None, :, None, :], 0.0)


def gather_heads(cache, indices):
    # indices [layers,batch,kv_heads,slots]，所有层和头实际缩减到相同槽数。
    return [
        tuple(
            z.gather(2, idx.to(z.device)[..., None].expand(-1, -1, -1, z.size(-1))) for z in layer
        )
        for layer, idx in zip(cache, indices, strict=True)
    ]


def allocations(score, eligible, budget, seeds):
    layers, batch, heads, n = score.shape
    if layers % 2 or (eligible.sum(1) < budget * 2).any():
        raise ValueError("配对分配要求偶数层，且正文不少于两倍预算")

    def ranked(x, k):
        return x.masked_fill(~eligible[None, :, None, :], -torch.inf).topk(k, dim=-1).indices

    recent = torch.arange(n - budget, n, device=score.device)
    yield "recent", recent.expand(layers, batch, heads, -1)
    draws = []
    for seed in seeds:
        generator = torch.Generator(device=score.device).manual_seed(seed)
        draws.append(torch.rand((layers, heads, n), device=score.device, generator=generator))
    yield "random", ranked(torch.stack(draws, 1), budget)
    del draws
    head = ranked(score, budget)
    yield "head", head
    yield "head_reverse", head.flip(0)
    yield "head_shift", head.roll(1, 0)
    yield "head_swap", head.roll(1, 2)
    by_layer = score.mean(2, keepdim=True)
    yield "layer", ranked(by_layer, budget).expand(-1, -1, heads, -1)
    middle = by_layer[layers // 3 : 2 * layers // 3].mean(0, keepdim=True)
    yield "middle", ranked(middle, budget).expand(layers, -1, heads, -1)
    shared = by_layer.mean(0, keepdim=True)
    pool = ranked(shared, budget * 2)
    yield "global", pool[..., :budget].expand(layers, -1, heads, -1)
    half = layers // 2
    # 固定全局最重要的一半。边际候选每个保留一份，按前后两层的注意力差分配。
    common = budget // 2
    k = budget - common
    anchor = pool[..., :common].expand(layers, -1, heads, -1)
    extra = pool[..., common : common + 2 * k].expand(layers, -1, heads, -1)
    local = score.gather(-1, extra)
    scaled = local / local.sum(-1, keepdim=True).clamp_min(1.0e-20)

    def assign(delta):
        order = delta.argsort(-1, descending=True)
        pick = torch.cat((order[..., :k], order[..., k:]), 0)
        return torch.cat((anchor, extra.gather(-1, pick)), -1)

    paired = assign(scaled[:half] - scaled[half:])
    yield "paired", paired
    yield "paired_swap", paired.roll(half, 0)
    mass = local[:half] - local[half:]
    yield "paired_mass", assign(mass)
    yield "paired_layer", assign(mass.mean(2, keepdim=True).expand(-1, -1, heads, -1))


def measure_coverage(rows, name, score, indices, offsets, expected):
    """分配结束后才使用支撑标注。按每题、每位置汇总副本，不把头或层作独立样本。"""
    layers, batch, heads, n = score.shape
    flat = indices.transpose(0, 1).reshape(batch, -1)
    counts = torch.zeros((batch, n), dtype=torch.int32, device=indices.device)
    counts.scatter_add_(1, flat, torch.ones_like(flat, dtype=counts.dtype))
    group = name.split("_")[0]
    if group in ("head", "paired"):
        if name == group:
            expected[group] = counts
        elif not torch.equal(counts, expected[group]):
            raise ValueError(f"{name} 改变了位置副本数")
    mass = score.gather(-1, indices).sum((0, 2, 3)) / score.sum((0, 2, 3))
    offsets_cpu = offsets.tolist()
    docs = counts.cpu()
    for row, c, off, ratio in zip(rows, docs, offsets_cpu, mass.tolist(), strict=True):
        stats = row["results"][name]
        stats.update(unique=int(torch.count_nonzero(c)), score_mass=ratio)
        if not row["support"]:
            continue
        for role, doc in (("first", row["support"][0]), ("last", row["support"][-1])):
            begin, end = row["starts"][doc : doc + 2]
            inside = c[off + begin : off + end]
            stats[role + "_union"] = float((inside > 0).float().mean())
            stats[role + "_density"] = float(inside.float().mean()) / (layers * heads)


def prepare_prefix(model, batch):
    rows, contexts, queries = zip(*batch, strict=True)
    ids, mask = padded(contexts)
    q, qm = padded(queries)
    n = ids.size(1)
    lengths = mask.sum(1)
    offsets = n - lengths
    header = rows[0]["starts"][0]
    if any(r["starts"][0] != header for r in rows):
        raise ValueError("同一批的指令长度不同")
    cache = encode_prefix(model, ids, mask, position_ids(mask))
    eligible = torch.arange(n, device=ids.device)[None, :] >= offsets[:, None] + header
    layers, heads = len(cache), cache[0][0].size(1)
    start = (offsets[:, None] + torch.arange(header, device=ids.device))[None, :, None, :].expand(
        layers, -1, heads, -1
    )
    return rows, cache, mask, q, qm, lengths, start, eligible


def prepare(model, batch):
    rows, cache, mask, q, qm, lengths, start, eligible = prepare_prefix(model, batch)
    raw, score = question_scores(model.model, cache, mask, qm, eligible, input_ids=q)
    return rows, cache, mask, q, qm, lengths, start, eligible, raw, score


def evaluate(tokenizer, model, batch, limit, seed, budget):
    rows, cache, mask, q, qm, lengths, start, eligible, _, score = prepare(model, batch)
    b, n = mask.shape
    offsets = n - lengths
    pred, done = greedy(model, tokenizer, cache, mask, q, qm, lengths, limit)
    record(rows, "full", pred, done, lengths.tolist())
    slots = [start.size(-1) + budget] * b
    visible = mask.new_ones((b, slots[0]))
    expected = {}
    seeds = [random.Random(f"{seed}-{row['id']}").getrandbits(63) for row in rows]
    for name, indices in allocations(score, eligible, budget, seeds):
        keep = torch.cat((start, indices.sort(-1).values), -1)
        if (keep[..., 1:] <= keep[..., :-1]).any():
            raise ValueError("选择了重复位置或进入模板区")
        past = gather_heads(cache, keep)
        pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
        record(rows, name, pred, done, slots)
        measure_coverage(rows, name, score, indices, offsets, expected)
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    if args.prompt == "calibrate" or args.budget < 1:
        raise ValueError("使用已确定的提示及正整数预算")
    run_qa(args, "question-demand", partial(evaluate, budget=args.budget))


if __name__ == "__main__":
    main()
