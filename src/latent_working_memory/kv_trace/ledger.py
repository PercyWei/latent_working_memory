"""交换两条记录的颜色，只改变两个 token。预填截止到问题出现之前。"""

import argparse
import json
from pathlib import Path
import random
import time

import torch

from .runtime import finish, prefill, read, select, start

COLORS = "red blue green black white yellow brown orange pink purple gray gold silver".split()


def ledger(tokenizer, index, seed, records):
    rng = random.Random(seed + index)
    keys = rng.sample(range(1000, 10000), records)
    answers = rng.sample(COLORS, 2)
    distractors = [x for x in COLORS if x not in answers]
    colors = rng.choices(distractors, k=records)
    a = rng.randrange(5, records // 2 - 4)
    b = rng.randrange(records // 2 + 4, records - 5)
    if rng.randrange(2):
        a, b = b, a
    suffix = f"Question: What color is assigned to locker A{keys[a]}? Answer only with the lowercase color."
    worlds = []
    for pair in [answers, answers[::-1]]:
        colors[a], colors[b] = pair
        lines = [f"Locker A{k}: {c}." for k, c in zip(keys, colors, strict=True)]
        content = "Read the register.\n" + "\n".join(lines) + "\n\n" + suffix
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        encode = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        split = encode.char_to_token(text.index(suffix))
        worlds.append(encode.input_ids[:split])
        question = encode.input_ids[split:]
    edits = [i for i, (x, y) in enumerate(zip(*worlds, strict=True)) if x != y]
    if len(edits) != 2:
        raise ValueError(f"反事实对必须恰好有两个位置不同 {edits}")
    targets = [tokenizer.encode(word, add_special_tokens=False) for word in answers]
    if any(len(tokens) != 1 for tokens in targets):
        raise ValueError("颜色须对应单个回答 token")
    row = {
        "id": index,
        "query_row": a,
        "other_row": b,
        "edits": edits,
        "answers": answers,
        "prefix_tokens": len(worlds[0]),
        "query_tokens": len(question),
        "results": {},
    }
    return row, worlds, question, [tokens[0] for tokens in targets]


def retained(length, edits, left, right):
    offsets = torch.arange(-left, right + 1, device=edits.device)
    remove = (edits[..., None] + offsets).flatten(1)
    positions = torch.arange(length, device=edits.device).expand(edits.size(0), -1)
    mask = torch.ones_like(positions, dtype=torch.bool).scatter_(1, remove, False)
    return positions[mask].view(edits.size(0), length - remove.size(1))


def measure(tokenizer, model, examples):
    rows, worlds, questions, targets = zip(*examples, strict=True)
    tokens = torch.tensor(worlds, device="cuda").flatten(0, 1)
    questions = torch.tensor(questions, device="cuda").repeat_interleave(2, dim=0)
    edits = torch.tensor([r["edits"] for r in rows], device="cuda").repeat_interleave(2, dim=0)
    targets = torch.tensor(targets, device="cuda")
    length = tokens.size(1)
    cache = prefill(model, tokens)
    scores = {}

    def evaluate(name, past):
        logits = read(model, past, questions, length)
        pair = logits.gather(1, targets.repeat_interleave(2, dim=0)).reshape(-1, 2, 2)
        margin = pair.diagonal(dim1=1, dim2=2) - pair.flip(2).diagonal(dim1=1, dim2=2)
        scores[name] = (logits.argmax(1).view(-1, 2), margin, past[0][0].size(2))

    evaluate("full", cache)
    keep = retained(length, edits, 0, 0)
    truncated = tokens.gather(1, keep)
    if not torch.equal(truncated[::2], truncated[1::2]):
        raise ValueError("删源后两个输入仍有差异")
    evaluate("precut", prefill(model, truncated, keep))
    for left, right in [(0, 0), (0, 1), (0, 2), (0, 4), (0, 16), (4, 0)]:
        indices = retained(length, edits, left, right)
        name = "evict" if left == right == 0 else f"before{left}" if left else f"after{right}"
        evaluate(name, select(cache, indices))
    # 源位置全部删除，邻域直接换成另一世界同位置的 KV，长度及地址完全不变。
    for shift in [1, 4]:
        reduced = select(cache, keep)
        offsets = torch.arange(1, shift + 1, device="cuda")
        idx = ((edits - torch.arange(1, 3, device="cuda"))[..., None] + offsets).flatten(1)
        for layer in reduced:
            for x in layer:
                index = idx[:, None, :, None].expand(-1, x.size(1), -1, x.size(3))
                patch = x.gather(2, index).unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
                x.scatter_(2, index, patch)
        evaluate(f"swap{shift}", reduced)
        del reduced

    for name, (ids, margin, size) in scores.items():
        for row, pred, m in zip(rows, ids.tolist(), margin.tolist(), strict=True):
            outputs = [tokenizer.decode([i]).strip().lower() for i in pred]
            ok = [x == y for x, y in zip(outputs, row["answers"], strict=True)]
            row["results"][name] = {
                "prediction": outputs,
                "pair_exact": all(ok),
                "accuracy": sum(ok) / 2,
                "pair_prefer": min(m) > 0,
                "reverse_exact": outputs == row["answers"][::-1],
                "margin": sum(m) / 2,
                "margins": m,
                "slots": size,
            }
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", type=int, default=128)
    parser.add_argument("--pairs", type=int, default=192)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=10001)
    args = parser.parse_args()
    settings = {
        "study": "ledger",
        "model": args.model,
        "records": args.records,
        "pairs": args.pairs,
        "batch": args.batch,
        "seed": args.seed,
    }
    t0 = time.monotonic()
    tokenizer, model = start(args.output, settings)
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r["id"] for r in rows] != list(range(len(rows))):
        raise ValueError("已有结果顺序错误")
    with path.open("a") as out:
        for i in range(len(rows), args.pairs, args.batch):
            examples = [
                ledger(tokenizer, j, args.seed, args.records)
                for j in range(i, min(i + args.batch, args.pairs))
            ]
            for row in measure(tokenizer, model, examples):
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if i == 0 or len(rows) % 32 == 0:
                print(f"{len(rows)}/{args.pairs} pairs, {time.monotonic() - t0:.1f}s", flush=True)
    finish(args.output, rows, args.pairs, t0)


if __name__ == "__main__":
    main()
