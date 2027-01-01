"""在同段、同层的成对 KV 头之间交换独有位置，固定每个头给每段的槽数。"""

from functools import partial
import random

import torch

from benchmarks.vendor.musique import normalize_answer
from .short_read import greedy
from .demand import gather_heads, measure_coverage, prepare
from .localize import index_sets, retained
from .musique import qa_parser, record, run_qa


def annotate(row, example):
    answers = row["references"] + [s["answer"] for s in example["question_decomposition"]]
    words = {normalize_answer(a) for a in answers} - {""}
    allowed = []
    for i, para in enumerate(example["paragraphs"]):
        if para["idx"] != i or para["is_supporting"] != (i in row["support"]):
            raise ValueError("支撑段标注不一致")
        text = " " + normalize_answer(para["title"] + " " + para["paragraph_text"]) + " "
        if i not in row["support"] and not any(f" {a} " in text for a in words):
            allowed.append(i)
    row["unprotected"] = allowed


def switches(rows, head, native, offsets, seed):
    layers, batch, heads, slots = head.shape
    if heads % 2:
        raise ValueError("头数必须为偶数")
    cap = max(len(r["starts"]) - 1 for r in rows)
    doc_at, role, orders, priorities = [], [], [], []
    for row, off in zip(rows, offsets.tolist(), strict=True):
        rng = random.Random(str(seed) + "/" + row["id"])
        gen = torch.Generator(device=head.device).manual_seed(rng.getrandbits(62))
        # 1 表示支撑段，2 表示非支撑但命中答案词面，3 表示其余非支撑段。
        role_map = [0] * (cap + 1)
        at = [cap] * (off + row["starts"][0])
        for j, k in enumerate(rng.sample(range(len(row["starts"]) - 1), len(row["starts"]) - 1)):
            at.extend([k] * (row["starts"][j + 1] - row["starts"][j]))
            role_map[k] = 1 if j in row["support"] else 3 if j in row["unprotected"] else 2
        doc_at.append(at)
        role.append(role_map)
        orders.append(torch.rand((layers, heads), generator=gen, device=head.device).argsort(-1))
        priorities.append(torch.rand((layers, heads, slots), generator=gen, device=head.device))
    order = torch.stack(orders, dim=1)
    inverse = order.argsort(-1)
    priority = torch.stack(priorities, dim=1)
    other = order.view(layers, batch, -1, 2).flip(-1).flatten(2).gather(2, inverse)
    other_slots = head.gather(2, other[..., None].expand_as(head))
    eligible = ~native.gather(-1, other_slots).gather(2, other[..., None].expand_as(head))
    docs = torch.tensor(doc_at, device=head.device)
    role = torch.tensor(role, device=head.device)

    def paragraph_of(indices):
        return docs[None, :, None, :].expand(layers, batch, heads, -1).gather(-1, indices)

    own = paragraph_of(head)
    if (own == cap).any():
        raise ValueError("正文之外存在选位")
    # 每个头内按段序、随机优先级排序。两侧同段第 k 个独有位置相互交换。
    labels = own.masked_fill(~eligible, cap)
    perm = (labels.double() + priority).argsort(-1)
    idx = head.gather(-1, perm)
    doc = labels.gather(-1, perm)
    counts = torch.zeros((*head.shape[:-1], cap + 1), device=head.device, dtype=torch.long)
    counts.scatter_add_(-1, doc, torch.ones_like(doc))
    starts = counts.cumsum(-1) - counts
    rank = torch.arange(slots, device=head.device) - starts.gather(-1, doc)
    partner = other[..., None].expand_as(starts)
    exists = (doc != cap) & (rank < counts.gather(2, partner).gather(-1, doc))
    paired = starts.gather(2, partner).gather(-1, doc) + rank
    donor = idx.gather(2, other[..., None].expand_as(idx)).gather(-1, paired.clamp_max_(slots - 1))
    kind = role[None, :, None, :].expand(layers, batch, heads, -1).gather(-1, doc)
    evidence = exists & (kind == 1)
    rest = exists & (kind > 1)
    m = torch.minimum(evidence.sum(-1, keepdim=True), rest.sum(-1, keepdim=True))
    for name, mask in [
        ("within", exists),
        ("support", evidence),
        ("rest", rest),
        ("protected", exists & (kind == 3)),
        ("matched_support", evidence & (evidence.cumsum(-1) <= m)),
        ("matched_rest", rest & (rest.cumsum(-1) <= m)),
    ]:
        new = torch.where(mask, donor, idx).sort(-1).values
        if (new[..., 1:] <= new[..., :-1]).any() or not torch.equal(paragraph_of(new), own):
            raise ValueError(f"{name} 改变了单头的段落配额或重复选位")
        if not torch.equal(new.flatten(2).sort(-1).values, head.flatten(2).sort(-1).values):
            raise ValueError(f"{name} 改变了层内位置副本数")
        replaced = (~native.gather(-1, new)).sum(-1, keepdim=True)
        if not torch.equal(
            replaced, m if name.startswith("matched") else mask.sum(-1, keepdim=True)
        ):
            raise ValueError("各头实际改动数不符")
        if name in ("protected", "rest", "matched_rest"):
            limit = 3 if name == "protected" else 2
            frozen = role[None, :, None, :].expand(layers, batch, heads, -1).gather(-1, own) < limit
            if ((new != head) & frozen).any():
                raise ValueError("动到了禁止更改的证据")
        yield name, new


def evaluate(tokenizer, model, batch, limit, seed, budget, pair_seed):
    rows, cache, mask, q, qm, lengths, start, eligible, raw, score = prepare(model, batch)
    head, _, _ = index_sets(score, eligible, budget)
    native = torch.zeros_like(raw, dtype=torch.bool).scatter_(-1, head, True)
    offsets = mask.size(1) - lengths
    slots = start.size(-1) + budget
    visible = mask.new_ones((len(rows), slots))
    mass = retained(raw, head).sum(0)
    counts = {}
    variants = switches(rows, head, native, offsets, pair_seed)
    for name, indices in [("head", head), *variants]:
        past = gather_heads(cache, torch.cat((start, indices), -1))
        pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
        record(rows, name, pred, done, [slots] * len(rows))
        measure_coverage(rows, name, score, indices, offsets, counts)
        now = retained(raw, indices).sum(0)
        diff = (~native.gather(-1, indices)).float().mean((0, 2, 3))
        for row, (value, cost, changed) in zip(
            rows, torch.stack((now, mass - now, diff), 1).tolist(), strict=True
        ):
            row["results"][name].update(attention=value, loss=cost, changed=changed)
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--pair-seed", type=int, required=True)
    args = parser.parse_args()
    if (args.budget, args.prompt, args.limit) != (64, "short", 32):
        raise ValueError("段内交换必须沿用 K=64 的主评估协议")
    run_qa(
        args, "paragraph", partial(evaluate, budget=args.budget, pair_seed=args.pair_seed), annotate
    )


if __name__ == "__main__":
    main()
