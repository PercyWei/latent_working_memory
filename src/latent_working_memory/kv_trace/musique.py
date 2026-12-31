"""在真实问题中交换首、末证据可见层。仅用于诊断，分组使用人工标注。"""

import argparse
from functools import partial
import json
from pathlib import Path
import random
import time

import torch

from benchmarks.musique.data import QUESTION_FORMAT, SYSTEM_PROMPT, official_context
from benchmarks.vendor import longbench
from latent_working_memory.prompts import QAInputBuilder, qa_input_format
from latent_working_memory.v3_3_1.scoring import score_answer

from .decoding import encode_prefix, greedy, padded, position_ids
from .depth import schedules
from .runtime import finish, select, start


def examples(source, split, seed, count):
    if split == "train":
        if source.name != "musique_ans_v1.0_train.jsonl" or not count:
            raise ValueError("探索阶段需要训练集和固定样本数")
        with source.open() as f:
            pool = [line for line in f if json.loads(line)["id"].startswith("2hop__")]
        return [json.loads(line) for line in random.Random(seed).sample(pool, count)]
    if source.name != "musique_ans_v1.0_dev.jsonl" or count:
        raise ValueError("MuSiQue-Ans 评估使用全部 dev")
    with source.open() as f:
        data = [json.loads(line) for line in f]
    if len(data) != 2417:
        raise ValueError("评估题目数与 MuSiQue-Ans dev 不符")
    return data


SHORT = "\nGive only the shortest answer (a name, date, number or phrase). Do not write a sentence or explanation."


def encode(builder, example, formats):
    context, spans = official_context(example["paragraphs"])
    suffix = QUESTION_FORMAT.format(question=example["question"])
    short = builder.render(context + suffix + SHORT)
    prompts = {
        "standard": builder.render(context + suffix),
        "short": short,
        "lead": short + "Answer:",
    }
    text = prompts[formats[0]]
    enc = builder.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    start_at = text.index(context)
    cut = enc.char_to_token(start_at + len(context) + 2)
    starts = [enc.char_to_token(start_at + begin) for begin, _ in spans.values()] + [cut]
    if any(a >= b for a, b in zip(starts, starts[1:])):
        raise ValueError(f"无效段落位置 {example['id']}")
    row = {
        "id": example["id"],
        "question": example["question"],
        "references": [example["answer"], *example["answer_aliases"]],
        "length": cut,
        "query_tokens": len(enc.input_ids) - cut,
        "starts": starts,
        "support": [q["paragraph_support_idx"] for q in example["question_decomposition"]],
        "results": {},
    }
    prefix = enc.input_ids[:cut]
    queries = {formats[0]: enc.input_ids[cut:]}
    for name in formats[1:]:
        ids = builder.tokenizer.encode(prompts[name], add_special_tokens=False)
        if ids[:cut] != prefix:
            raise ValueError("提示修改影响证据前缀分词")
        queries[name] = ids[cut:]
    return row, prefix, queries if len(formats) > 1 else queries[formats[0]]


def oracle_indices(row, seed):
    starts, support = row["starts"], row["support"]
    if support[0] == support[-1]:
        raise ValueError(f"首跳与末跳段落重复 {row['id']}")
    blocks = [list(range(a, b)) for a, b in zip(starts, starts[1:])]
    head = list(range(starts[0]))
    early, late = (blocks[support[i]] for i in [0, -1])
    middle = [
        i
        for j, block in enumerate(blocks)
        if j in support[1:-1] and j not in (support[0], support[-1])
        for i in block
    ]
    others = [block for j, block in enumerate(blocks) if j not in support]
    random.Random(str(seed) + row["id"]).shuffle(others)
    filler = [i for block in others for i in block]
    # 首末段长度不同，固定相同顺序的非支撑段作补齐。中间证据始终可见。
    budget = max((row["length"] - len(head)) // 4, len(early) + len(late) + len(middle))
    row.update(budget=budget, early=len(early), late=len(late), middle=len(middle))

    def indices(active):
        needed = budget - len(active) - len(middle)
        if not 0 <= needed <= len(filler):
            raise ValueError(f"无法等预算补齐 {row['id']}")
        return sorted(head + middle + active + filler[:needed])

    return indices(early), indices(late), indices(early + late)


def cache_subset(cache, lengths, indices):
    idx, visible = padded(indices)
    offset = cache[0][0].size(2) - lengths
    return select(cache, idx + offset[:, None]), visible


def record(rows, name, predictions, stopped, slots):
    for row, prediction, done, count in zip(rows, predictions, stopped, slots, strict=True):
        f1, em = score_answer(prediction, row["references"])
        if "longbench_subset" in row:
            f1 = longbench.score_answer(prediction, row["references"])
        row["results"][name] = {
            "prediction": prediction,
            "done": done,
            "f1": f1,
            "em": em,
            "slots": count,
        }


def evaluate_batch(tokenizer, model, batch, limit, seed):
    rows, contexts, queries = zip(*batch, strict=True)
    ids, mask = padded(contexts)
    q, qm = padded(queries)
    lengths = mask.sum(1)
    cache = encode_prefix(model, ids, mask, position_ids(mask))
    first, last, both = zip(*(oracle_indices(row, seed) for row in rows), strict=True)
    slots = list(map(len, first))

    def run(view, past, visible, counts):
        pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
        record(rows, view, pred, done, counts)

    run("full", cache, mask, lengths.tolist())
    run("all_support", *cache_subset(cache, lengths, both), slots)
    a, visible = cache_subset(cache, lengths, first)
    b, second = cache_subset(cache, lengths, last)
    if not torch.equal(visible, second):
        raise ValueError("两个视图可见位置数不一致")
    del cache
    for name, states in schedules(a, b):
        run(name, states, visible, slots)
    return rows


def calibrate(tokenizer, model, batch, limit, seed):
    rows, contexts, queries = zip(*batch, strict=True)
    ids, mask = padded(contexts)
    lengths = mask.sum(1)
    cache = encode_prefix(model, ids, mask, position_ids(mask))
    for name in queries[0]:
        q, qm = padded([item[name] for item in queries])
        pred, done = greedy(model, tokenizer, cache, mask, q, qm, lengths, limit)
        record(rows, name, pred, done, lengths.tolist())
    return rows


def run_qa(args, study, evaluate, annotate=None, prepare_queries=None):
    t0 = time.monotonic()
    inputs = examples(args.source, args.split, args.seed, args.count)
    formats = ("standard", "short", "lead") if args.prompt == "calibrate" else (args.prompt,)
    settings = {
        "study": study,
        **{k: v for k, v in vars(args).items() if k not in ("source", "output")},
        "source": str(args.source.resolve()),
        "questions": len(inputs),
        "system_prompt": SYSTEM_PROMPT,
        "question_format": QUESTION_FORMAT,
        "short_instruction": SHORT,
    }
    tokenizer, model = start(args.output, settings)
    builder = QAInputBuilder(tokenizer, qa_input_format(tokenizer), SYSTEM_PROMPT)
    data = []
    for x in inputs:
        item = encode(builder, x, formats)
        if annotate is not None:
            annotate(item[0], x)
        data.append(item)
    data.sort(key=lambda item: item[0]["length"])
    if prepare_queries is not None:
        prepare_queries(builder, data)
    run_batches(args, tokenizer, model, data, partial(evaluate, seed=args.seed), t0)


def run_batches(args, tokenizer, model, data, evaluate, t0):
    for _, context, queries in data:
        qlen = max(map(len, queries.values())) if isinstance(queries, dict) else len(queries)
        if len(context) + qlen + args.limit > model.config.max_position_embeddings:
            raise ValueError("上下文与生成长度超过模型窗口")
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r["id"] for r in rows] != [x[0]["id"] for x in data[: len(rows)]]:
        raise ValueError("断点与输入题目不一致")
    with path.open("a") as out:
        for i in range(len(rows), len(data), args.batch):
            for row in evaluate(tokenizer, model, data[i : i + args.batch], args.limit):
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if i % (4 * args.batch) == 0:
                print(
                    f"{len(rows)}/{len(data)} questions, {time.monotonic() - t0:.1f}s", flush=True
                )
    finish(args.output, rows, len(data), t0)


def qa_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "dev"], required=True)
    parser.add_argument("--seed", type=int, default=81001)
    parser.add_argument("--count", type=int)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument(
        "--prompt", choices=("standard", "short", "lead", "calibrate"), default="standard"
    )
    return parser


@torch.inference_mode()
def main():
    args = qa_parser().parse_args()
    if args.prompt == "calibrate":
        if args.split != "train":
            raise ValueError("提示选择仅使用 train")
        run_qa(args, "musique-prompt", calibrate)
    else:
        run_qa(args, "musique-oracle", evaluate_batch)


if __name__ == "__main__":
    main()
