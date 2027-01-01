"""固定第一个生成词元，交叉全原文、逐头原配和同层轮换的完整后续读者。"""

import torch

from .decoding import greedy_ids
from .demand import gather_heads, prepare
from .localize import index_sets
from .musique import qa_parser, record, run_qa


def evaluate(tokenizer, model, batch, limit, seed):
    rows, cache, mask, q, qm, lengths, start, eligible, raw, score = prepare(model, batch)
    head, shifted, _ = index_sets(score, eligible, 64)
    del raw, score
    visible = mask.new_ones((len(rows), start.size(-1) + 64))
    readers = {"F": (cache, mask)}
    for label, positions in (("N", head), ("R", shifted)):
        readers[label] = (gather_heads(cache, torch.cat((start, positions), -1)), visible)
    first = {}

    def decode(a, b):
        past, m = readers[b]
        ids, done = greedy_ids(model, past, m, q, qm, lengths, limit, None if a == b else first[a])
        tokens = torch.tensor([seq[0] for seq in ids], device=q.device)
        if a == b:
            first[a] = tokens
        elif not torch.equal(tokens, first[a]):
            raise ValueError("首词干预不一致")
        ans = tokenizer.batch_decode(ids, skip_special_tokens=True)
        record(rows, a + b, [s.strip() for s in ans], done, m.sum(-1).tolist())

    for a in readers:
        decode(a, a)
    for b in readers:
        for a in readers:
            if a != b:
                decode(a, b)
    for r, t in zip(rows, torch.stack(list(first.values()), 1).tolist(), strict=True):
        r["first"] = dict(zip(readers, t, strict=True))
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    args = parser.parse_args()
    if (args.prompt, args.limit, args.split, args.count) != ("short", 32, "dev", None):
        parser.error("首词交叉使用完整 MuSiQue dev 和原 32 词元上限")
    args.budget = 64
    run_qa(args, "first-token", evaluate)


if __name__ == "__main__":
    main()
