"""用 SQuAD 训练段落中的年份或地点线索做成对替换，检查删除答案后的自由生成。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import time

import torch

from .binding import patched
from .decoding import encode_prefix, greedy, padded, position_ids
from .depth import OFFICES
from .runtime import finish, select, start


STOP = set(
    "when what where which year years that this were does during with from have after before while first some their whom into they whose until most took also long been than many there about people".split()
)


def content(text):
    return set(re.findall("[a-z]{4,}", text.lower())) - STOP


def candidates(source, fold, seed, field):
    articles = json.loads(source.read_text())["data"]
    rng = random.Random(seed)
    rng.shuffle(articles)
    split = len(articles) // 4
    articles = articles[:split] if fold == "discovery" else articles[split:]
    items = []
    for article in articles:
        for para_index, para in enumerate(article["paragraphs"]):
            context = para["context"]
            for qa in para["qas"]:
                answer = qa["answers"][0]
                original, pos, question = answer["text"], answer["answer_start"], qa["question"]
                if field == "year":
                    if not re.fullmatch(r"1[0-9]{3}|20[01][0-9]", original):
                        continue
                    if not re.search(r"\b(year|when)\b", question, re.I):
                        continue
                else:
                    if not re.fullmatch("[A-Z][a-z]+", original):
                        continue
                    if not re.search(
                        r"\b(city|country|nation|state|continent|where|town|island|region|province|capital)\b",
                        question,
                        re.I,
                    ):
                        continue
                if context[pos : pos + len(original)] != original:
                    raise ValueError(f"原始答案与标注位置不符 {qa['id']}")
                before, after = context[:pos], context[pos + len(original) :]
                if (
                    len(before) < 80
                    or len(after) < 90
                    or not before.endswith(" ")
                    or context.count(original) != 1
                    or original in question
                    or re.match(r"[\w–/-]", after)
                ):
                    continue
                if field == "year":
                    century = int(original) // 100 * 100
                    pool = [
                        str(t)
                        for t in range(century, min(century + 100, 2026))
                        if str(t) not in question + context
                    ]
                else:
                    if after[0] not in "., " or before.lower().endswith(" the "):
                        continue
                    pool = [
                        word for word in OFFICES if word.lower() not in (question + context).lower()
                    ]
                arng = random.Random(qa["id"] + str(seed))
                values = arng.sample(pool, 2)
                cue = content(question)
                left = sorted(content(before[-80:]) & cue)
                right = sorted(content(after[:80]) & cue)
                item = {
                    "id": qa["id"],
                    "field": field,
                    "article": article["title"],
                    "para": para_index,
                    "original": original,
                    "question": question,
                    "answers": values,
                    "left": left,
                    "right": right,
                    "results": {},
                }
                items.append((item, before, after))
                break
    rng.shuffle(items)
    return items


def encode(tokenizer, item):
    row, before, after = item
    target = "four-digit year" if row["field"] == "year" else "one-word place name"
    suffix = (
        "Question: " + row["question"] + "\nAnswer from the passage with only the " + target + "."
    )
    header = "Use the passage as written, even if it conflicts with outside knowledge.\nPassage: "
    worlds = []
    question = prior = None
    for value in row["answers"]:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": header + before + value + after + "\n\n" + suffix}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        cut = enc.char_to_token(text.rindex(suffix))
        begin = text.index(before) + len(before)
        location = enc.char_to_token(begin)
        stop = enc.char_to_token(begin + len(value) - 1) + 1
        if worlds and (
            enc.input_ids[cut:] != question
            or prior != (location, stop)
            or enc.input_ids[:location] != worlds[0][:location]
            or enc.input_ids[stop:cut] != worlds[0][stop:]
        ):
            raise ValueError(f"反事实改变了答案以外的 token {row['id']}")
        prior = location, stop
        question = enc.input_ids[cut:]
        worlds.append(enc.input_ids[:cut])
    row.update(begin=location, width=stop - location, length=cut, query_tokens=len(question))
    if cut - stop < 8 or (row["field"] == "place" and stop - location != 1):
        raise ValueError("后继位置不足或地点不满足单 token 约束")
    return row, worlds, question


def evaluate_batch(model, tokenizer, batch, limit):
    rows, worlds, questions = zip(*batch, strict=True)
    ids, mask = padded([v for pair in worlds for v in pair])
    q, qm = padded([question for question in questions for _ in range(2)])
    size, length = ids.shape
    lengths = mask.sum(1)
    positions = position_ids(mask)
    cache = encode_prefix(model, ids, mask, positions)
    width = rows[0]["width"]
    if any(r["width"] != width for r in rows):
        raise ValueError("批内值宽度不同")
    begin = (
        torch.tensor([r["begin"] for r in rows], device="cuda").repeat_interleave(2)
        + length
        - lengths
    )
    all_indices = torch.arange(length, device="cuda").expand(size, -1)
    keep = all_indices[
        (all_indices < begin[:, None]) | (all_indices >= begin[:, None] + width)
    ].view(size, -1)
    post_mask = mask.gather(1, keep)
    pruned = ids.gather(1, keep)
    if not torch.equal(pruned[::2], pruned[1::2]):
        raise ValueError("删除答案后文本不同")

    def run(view, states, visible):
        outputs, stopped = greedy(model, tokenizer, states, visible, q, qm, lengths, limit)
        for i, row in enumerate(rows):
            out = outputs[2 * i : 2 * i + 2]
            ends = stopped[2 * i : 2 * i + 2]
            gold = row["answers"]
            score = [pred == ref and done for pred, ref, done in zip(out, gold, ends, strict=True)]
            row["results"][view] = {
                "prediction": out,
                "done": ends,
                "both": all(score),
                "accuracy": sum(score) / 2,
                "reversed": out == gold[::-1] and all(ends),
                "contains_both": all(ref in pred for ref, pred in zip(gold, out, strict=True)),
                "slots": row["length"] - (0 if view == "full" else width),
            }

    run("full", cache, mask)
    run("precut", encode_prefix(model, pruned, post_mask, positions.gather(1, keep)), post_mask)
    cut = select(cache, keep)
    run("cut", cut, post_mask)
    for n, what in [(1, "kv"), (4, "kv"), (8, "kv"), (8, "k"), (8, "v")]:
        idx = begin[:, None] + torch.arange(n, device="cuda")
        run(f"swap{n}_{what}", patched(cut, idx, what), post_mask)
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--field", choices=["year", "place"], required=True)
    parser.add_argument("--fold", choices=["discovery", "heldout"], required=True)
    parser.add_argument("--seed", type=int, default=73001)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    t0 = time.monotonic()
    items = candidates(args.source, args.fold, args.seed, args.field)
    settings = {
        "study": args.field,
        "source": str(args.source.resolve()),
        "model": args.model,
        "seed": args.seed,
        "fold": args.fold,
        "batch": args.batch,
        "limit": args.limit,
        "pairs": len(items),
        "articles": len(Counter(item[0]["article"] for item in items)),
    }
    tokenizer, model = start(args.output, settings)
    data = sorted((encode(tokenizer, item) for item in items), key=lambda x: x[0]["length"])
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r["id"] for r in rows] != [r["id"] for r, _, _ in data[: len(rows)]]:
        raise ValueError("已有结果与输入不符")
    with path.open("a") as out:
        for i in range(len(rows), len(data), args.batch):
            for row in evaluate_batch(model, tokenizer, data[i : i + args.batch], args.limit):
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if i % (args.batch * 8) == 0:
                print(f"{len(rows)}/{len(items)} pairs, {time.monotonic() - t0:.1f}s", flush=True)
    finish(args.output, rows, len(items), t0)


if __name__ == "__main__":
    main()
