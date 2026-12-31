"""同一份一一配对的记录，从两个方向检索。答案位置和查询位置各占一个 token。"""

import argparse
import json
from pathlib import Path
import random
import time

import torch

from .depth import NAMES, OFFICES
from .runtime import finish, prefill, read, select, start


def sample(tokenizer, index, seed, records, order):
    rng = random.Random(seed + index)
    names, offices = rng.sample(NAMES, records), rng.sample(OFFICES, records)
    perm = rng.sample(range(records), records)
    columns = (names, offices) if order == "person" else (offices, names)
    body = "".join(f" {columns[0][i]} : {columns[1][i]};" for i in perm)
    header = "Each person is paired with one office, and each office with one person. Pairs:"
    prompts = {
        "office": f"Which office is paired with {names[0]}? Reply with only the office name.",
        "person": f"Who is paired with {offices[0]}? Reply with only the person's name.",
    }
    queries = {}
    ids = None
    for key, prompt in prompts.items():
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": header + body + " End.\n\n" + prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offset = text.index(body)
        cut = encoded.char_to_token(offset + len(body) + 1)
        begin = encoded.char_to_token(offset + 1)
        if ids is not None and encoded.input_ids[:cut] != ids:
            raise ValueError("问题影响了上下文分词")
        ids = encoded.input_ids[:cut]
        queries[key] = encoded.input_ids[cut:]
    if cut - begin != 4 * records:
        raise ValueError("每行应恰好占四个 token")
    starts = sorted([begin + perm.index(i) * 4 for i in (0, 1)])
    directions = ["person", "office"] if order == "person" else ["office", "person"]
    worlds, questions, targets, words = [], [], [], []
    for j, column in enumerate(columns):
        changed = ids.copy()
        p, q = [b + 2 * j for b in starts]
        changed[p], changed[q] = ids[q], ids[p]
        if {tokenizer.decode([ids[k]]).strip() for k in (p, q)} != set(column[:2]):
            raise ValueError("标注与分词不一致")
        worlds.extend([ids, changed])
        questions.append(queries[directions[j]])
        gold = [tokenizer.encode(v, add_special_tokens=False) for v in column[:2]]
        if not all(len(t) == 1 for t in gold):
            raise ValueError("答案须对应一个 token")
        targets.append([v[0] for v in gold])
        words.append(column[:2])
    row = {"id": index, "edits": starts, "begin": begin, "answers": words, "results": {}}
    return row, worlds, questions, targets


def patched(cache, index, what):
    # 上下文、问题、原始位置、缓存长度均不变，只在两个版本间交换指定位置的指定分量。
    out = []
    for layer in cache:
        pair = []
        for component, tensor in zip(("k", "v"), layer, strict=True):
            if component in what:
                idx = index[:, None, :, None].expand(-1, tensor.size(1), -1, tensor.size(3))
                other = tensor.gather(2, idx).unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
                tensor = tensor.scatter(2, idx, other)
            pair.append(tensor)
        out.append(tuple(pair))
    return out


def binding(tokenizer, model, examples):
    rows, worlds, questions, labels = zip(*examples, strict=True)
    batch = len(rows)
    all_ids = torch.tensor(worlds, device="cuda")
    targets = torch.tensor(labels, device="cuda")
    starts = torch.tensor([r["edits"] for r in rows], device="cuda").repeat_interleave(2, 0)
    begin = rows[0]["begin"]
    length = all_ids.size(2)
    positions = torch.arange(length, device="cuda").expand(2 * batch, -1)
    block = torch.arange(begin, length, 4, device="cuda")
    for target, side in enumerate(("left", "right")):
        ids = all_ids[:, 2 * target : 2 * target + 2].flatten(0, 1)
        query = torch.tensor([pair[target] for pair in questions], device="cuda").repeat_interleave(
            2, 0
        )
        choices = targets[:, target].repeat_interleave(2, 0)
        full = prefill(model, ids)
        scores = {}

        def evaluate(view, cache):
            logits = read(model, cache, query, length)
            pair = logits.gather(1, choices).view(batch, 2, 2)
            margin = pair.diagonal(dim1=1, dim2=2) - pair.flip(2).diagonal(dim1=1, dim2=2)
            scores[view] = logits.argmax(1).view(-1, 2), margin, cache[0][0].size(2)

        evaluate("full", full)
        remove = starts + 2 * target
        mask = torch.ones_like(positions, dtype=torch.bool).scatter_(1, remove, False)
        keep = positions[mask].view(2 * batch, -1)
        trimmed = ids.gather(1, keep)
        if not torch.equal(trimmed[::2], trimmed[1::2]):
            raise ValueError("两个世界的可见 token 不一致")
        evaluate("precut", prefill(model, trimmed, keep))
        evicted = select(full, keep)
        evaluate("cut", evicted)
        for column, name in enumerate(("left", "colon", "right", "end")):
            idx = torch.cat([positions[0, :begin], block + column]).expand(2 * batch, -1)
            evaluate("only_" + name, select(full, idx))
        # 源 token 已删除。固定其余缓存，分离同一行其他 token 的 K 和 V。
        for column, name in [(2 - target * 2, "cue"), (1, "colon"), (3, "end")]:
            raw = starts + column
            idx = raw - (raw[:, :, None] > remove[:, None, :]).sum(-1)
            for what in ["kv", "k", "v"] if name == "cue" else ["kv"]:
                evaluate(f"swap_{name}_{what}", patched(evicted, idx, what))
        for view, (pred, margin, slots) in scores.items():
            for row, pair_ids, m in zip(rows, pred.tolist(), margin.tolist(), strict=True):
                output = [tokenizer.decode([i]).lower().strip() for i in pair_ids]
                gold = [x.lower() for x in row["answers"][target]]
                row["results"][f"{side}_{view}"] = {
                    "prediction": output,
                    "both": output == gold,
                    "reversed": output == gold[::-1],
                    "accuracy": sum(x == y for x, y in zip(output, gold, strict=True)) / 2,
                    "margin": sum(m) / 2,
                    "prefer": min(m) > 0,
                    "slots": slots,
                }
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order", choices=["person", "office"], required=True)
    parser.add_argument("--records", type=int, default=48)
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=60101)
    args = parser.parse_args()
    settings = {"study": "binding", **{k: v for k, v in vars(args).items() if k != "output"}}
    t0 = time.monotonic()
    tokenizer, model = start(args.output, settings)
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r["id"] for r in rows] != list(range(len(rows))):
        raise ValueError("已有结果顺序错误")
    with path.open("a") as out:
        for i in range(len(rows), args.pairs, args.batch):
            examples = [
                sample(tokenizer, j, args.seed, args.records, args.order)
                for j in range(i, min(i + args.batch, args.pairs))
            ]
            for row in binding(tokenizer, model, examples):
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if i == 0 or len(rows) % 64 == 0:
                print(f"{len(rows)}/{args.pairs} pairs, {time.monotonic() - t0:.1f}s", flush=True)
    finish(args.output, rows, args.pairs, t0)


if __name__ == "__main__":
    main()
