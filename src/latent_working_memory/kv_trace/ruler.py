"""在同一份 RULER v1 QA test 上复核平滑选位和未平滑分配。"""

import argparse
from functools import partial
import json
from pathlib import Path
import time

import torch

from benchmarks.vendor.ruler import postprocess_pred, string_match_part
from latent_working_memory.prompts import QAInputBuilder, QA_SYSTEM_PROMPT, qa_input_format

from .budgets import assignment_solver, crossed
from .decoding import greedy
from .demand import gather_heads, prepare
from .localize import index_sets, retained
from .musique import record, run_batches
from .runtime import start


def sources(path, task):
    if task == "qa_1":
        articles = json.loads((path / "squad.json").read_text())["data"]
        return [
            (item["question"], i)
            for i, article in enumerate(articles)
            for para in article["paragraphs"]
            for item in para["qas"]
            if not item["is_impossible"]
        ]

    items = json.loads((path / "hotpotqa.json").read_text())
    parent = list(range(len(items)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, item in enumerate(items):
        for title, _ in item["supporting_facts"]:
            parent[root(i)] = root(first.setdefault(title, i))
    return [(x["question"], root(i)) for i, x in enumerate(items)]


def questions(path, key):
    with path.open() as f:
        return {json.loads(line)[key].strip() for line in f}


def encode(builder, sample, source, prior):
    text = builder.render(sample["input"])
    question, group = source
    if (
        not sample["input"].endswith("\n\nQuestion: " + question)
        or sample["answer_prefix"] != " Answer:"
    ):
        raise ValueError(f"模板与原题不符 {sample['index']}")
    tokens = builder.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    begin = tokens.char_to_token(text.index("Document 1:\n"))
    cut = tokens.char_to_token(
        text.rindex("\n\nAnswer the question based on the given documents.") + 2
    )
    if not 0 < begin < cut - 64 or cut >= len(tokens.input_ids):
        raise ValueError(f"正文与问题位置错误 {sample['index']}")
    row = {
        "id": sample["index"],
        "question": question,
        "references": sample["outputs"],
        "group": group,
        "overlap": [label for label, pool in prior.items() if question.strip() in pool],
        "length": cut,
        "query_tokens": len(tokens.input_ids) - cut,
        "starts": [begin, cut],
        "results": {},
    }
    return row, tokens.input_ids[:cut], tokens.input_ids[cut:]


def evaluate(tokenizer, model, batch, limit, solve):
    rows, cache, mask, q, qm, lengths, start, eligible, raw, pooled = prepare(model, batch)
    a = index_sets(raw, eligible, 64)[0]
    p, rotated, _ = index_sets(pooled, eligible, 64)
    ppa = crossed(p, raw, solve)[0]
    aap = crossed(a, pooled, solve)[0]
    pred, done = greedy(model, tokenizer, cache, mask, q, qm, lengths, limit)
    record(rows, "full", pred, done, lengths.tolist())
    width = start.size(-1) + 64
    visible = mask.new_ones((len(rows), width))
    for name, idx, native in (
        ("AAA", a, a),
        ("PPP", p, p),
        ("PPA", ppa, p),
        ("AAP", aap, a),
        ("rotate", rotated, p),
    ):
        if not torch.equal(idx.flatten(2).sort().values, native.flatten(2).sort().values):
            raise ValueError(f"逐层副本数改变 {name}")
        keep = torch.cat((start, idx), -1)
        if (keep[..., 1:] <= keep[..., :-1]).any():
            raise ValueError(f"指令或正文位置重复 {name}")
        past = gather_heads(cache, keep)
        pred, done = greedy(model, tokenizer, past, visible, q, qm, lengths, limit)
        del past
        record(rows, name, pred, done, [width] * len(rows))
        chosen = torch.zeros_like(raw, dtype=torch.bool).scatter_(-1, native, True)
        displaced = (~chosen.gather(-1, idx)).float().mean((0, 2, 3))
        metrics = torch.stack(
            (retained(raw, idx).sum(0), retained(pooled, idx).sum(0), displaced), -1
        )
        for row, (x, y, z) in zip(rows, metrics.tolist(), strict=True):
            row["results"][name].update(attention=x, pooled=y, changed=z)
    for row in rows:
        for result in row["results"].values():
            pred = postprocess_pred(result["prediction"])
            result["hit"] = string_match_part([pred], [row["references"]]) / 100
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior-benchmarks", type=Path, required=True)
    parser.add_argument("--task", choices=["qa_1", "qa_2"], required=True)
    parser.add_argument("--solver", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    t0 = time.monotonic()
    args.batch = 12
    args.limit = 32
    source = (
        args.data
        / "benchmarks/ruler-v1-allqa/Meta-Llama-3-8B-Instruct/4096"
        / args.task
        / "test.jsonl"
    )
    origin = sources(args.data / "raw/ruler-v1-source/scripts/data/synthetic/json", args.task)
    prior = {
        "musique": questions(
            args.prior_benchmarks / "musique/musique_ans_v1.0_dev.jsonl", "question"
        ),
        "hotpotqa": questions(args.prior_benchmarks / "longbench_qa/hotpotqa.jsonl", "input"),
    }
    settings = {
        "study": "ruler",
        "model": args.model,
        "subset": args.task,
        "split": "test",
        "source": str(source.resolve()),
        "prior_benchmarks": str(args.prior_benchmarks.resolve()),
        "solver": args.solver,
        "questions": len(origin),
        "system_prompt": QA_SYSTEM_PROMPT,
        "budget": 64,
        "limit": args.limit,
        "batch": args.batch,
        "seed": 42,
        "generator": "NVIDIA/RULER@c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a",
    }
    tokenizer, model = start(args.output, settings)
    builder = QAInputBuilder(tokenizer, qa_input_format(tokenizer))
    data = []
    with source.open() as f:
        for i, (line, item) in enumerate(zip(f, origin, strict=True)):
            sample = json.loads(line)
            if sample["index"] != i:
                raise ValueError("生成次序与来源不一致")
            data.append(encode(builder, sample, item, prior))
    data.sort(key=lambda item: item[0]["length"])
    run_batches(
        args, tokenizer, model, data, partial(evaluate, solve=assignment_solver(args.solver)), t0
    )


if __name__ == "__main__":
    main()
