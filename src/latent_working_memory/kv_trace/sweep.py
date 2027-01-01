"""逐层独立轮换本层所有 KV 头的选位，保留同一基准回答，遍历全部层。"""

from functools import partial

import torch

from benchmarks.vendor.musique import normalize_answer
from .short_read import greedy_ids
from .demand import gather_heads, prepare
from .localize import index_sets
from .musique import qa_parser, record, run_qa


def evaluate(tokenizer, model, batch, limit, seed, budget):
    rows, cache, mask, q, qm, lengths, start, eligible, raw, score = prepare(model, batch)
    head, rotated, _ = index_sets(score, eligible, budget)
    if not torch.equal(head.flatten(2).sort(-1).values, rotated.flatten(2).sort(-1).values):
        raise ValueError("同层选位的副本数不一致")
    native, swap = (
        gather_heads(cache, torch.cat((start, indices), -1)) for indices in (head, rotated)
    )
    del raw, score, cache
    n = start.size(-1) + budget
    visible = mask.new_ones((len(rows), n))
    for level in range(-1, len(head)):
        if level == -1:
            view, past = "head", native
        else:
            view = f"shift_{level}"
            past = [*native[:level], swap[level], *native[level + 1 :]]
        tokens, done = greedy_ids(model, past, visible, q, qm, lengths, limit)
        texts = [s.strip() for s in tokenizer.batch_decode(tokens, skip_special_tokens=True)]
        record(rows, view, texts, done, [n] * len(rows))
        for row, ids, text in zip(rows, tokens, texts, strict=True):
            baseline = row["results"]["head"]
            result = row["results"][view]
            result["first_id"] = ids[0]
            result["first_changed"] = ids[0] != baseline["first_id"]
            result["answer_changed"] = normalize_answer(text) != normalize_answer(
                baseline["prediction"]
            )
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    if (args.split, args.prompt, args.limit, args.budget) != ("dev", "short", 32, 64):
        raise ValueError("需与完整留出组的设置一致")
    run_qa(args, "sweep", partial(evaluate, budget=args.budget))


if __name__ == "__main__":
    main()
