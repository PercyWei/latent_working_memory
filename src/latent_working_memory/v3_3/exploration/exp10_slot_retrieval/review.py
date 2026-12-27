"""为 LongMemEval 生成匿名卡片，运行本地辅助判分并核对历史一致度。"""

import argparse
from collections import defaultdict
from itertools import batched
import json
import os
from pathlib import Path
import random
from statistics import fmean
import subprocess

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from benchmarks.io import write_json, write_jsonl
from benchmarks.vendor.locomo import normalize_answer
from benchmarks.vendor.longmemeval import get_anscheck_prompt
from .analyze import GUARDS, LME, ROOT, paired, read_run
from .data import documents

OUT = ROOT / "review"
HISTORICAL = {"cr8_longmemeval_s_cleaned", "ratio0.125_longmemeval_s_cleaned"}


def records(name):
    with (OUT / name).open() as stream:
        return [json.loads(line) for line in stream]


def prepare(root):
    questions = {
        q.qid: q for split in ("common", "heldout", "guards") for _, _, (q,) in documents(split)
    }
    items, links = {}, []
    selected = defaultdict(set)

    def add(qid, answer, run, method, review, history=None):
        q = questions[qid]
        key = (qid, answer)
        if key not in items:
            items[key] = {
                "item": len(items),
                "category": q.category,
                "unanswerable": qid.endswith("_abs"),
                "question": q.query,
                "reference": q.reference,
                "response": answer,
            }
        item = items[key]["item"]
        links.append({"item": item, "qid": qid, "run": run, "method": method, "history": history})
        if review:
            selected[qid].add(item)

    for name in LME + GUARDS:
        for row in read_run(name)[2]:
            for method, y in row["generation"].items():
                add(row["id"], y["prediction"], name, method, method in ("full", "fine"))

    pool = json.loads((ROOT.parent / "pools/common-a120-g30.json").read_text())
    common = set(pool["answerable"])
    ids = common | set(pool["guards"])
    paths = sorted(root.glob("*/eval/**/*longmemeval_s_cleaned/details.jsonl"))
    for path in paths:
        method, name = path.relative_to(root).parts[0], path.parent.name
        if method not in {"sdcc", "lclm", "latentpress"}:
            continue
        with path.open() as stream:
            for r in map(json.loads, stream):
                qid = r["question_id"]
                if qid not in ids:
                    continue
                q = questions[qid]
                if q.query != r["metadata"]["question"] or q.reference != str(r["reference"]):
                    raise ValueError(f"unaligned historical question {qid}")
                old = r["autoeval_label"]
                if not isinstance(old["label"], bool):
                    raise ValueError(f"missing judgment for {qid}")
                add(qid, r["hypothesis"], name, method, qid in common and name in HISTORICAL, old)
    if len(links) != 350 * 16 + 30 * 12 + 150 * 9 or len(selected) != 500:
        raise ValueError("incomplete main or historical runs")

    # 候选卡片不带来源、原始样本 ID、索引和历史标签。原始索引只写入独立映射。
    rng = random.Random(20261228)
    order = sorted(selected)
    rng.shuffle(order)
    cards, mapping = [], []
    inputs = list(items.values())
    for i, qid in enumerate(order):
        q = questions[qid]
        choices = sorted(selected[qid])
        rng.shuffle(choices)
        cards.append(
            {
                "card": i,
                "category": q.category,
                "unanswerable": qid.endswith("_abs"),
                "question": q.query,
                "reference": q.reference,
                "options": [inputs[j]["response"] for j in choices],
            }
        )
        mapping.append({"card": i, "items": choices})
    OUT.mkdir(parents=True, exist_ok=False)
    for name, data in (
        ("inputs", inputs),
        ("links", links),
        ("cards", cards),
        ("mapping", mapping),
    ):
        write_jsonl(OUT / f"{name}.jsonl", data)
        print(name, len(data))


@torch.inference_mode()
def judge():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        raise ValueError("use CUDA_VISIBLE_DEVICES=0 on zcy-memory4")
    model_path = Path.home() / "models/Qwen3-4B-Instruct-2507"
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, padding_side="left", local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="flash_attention_2",
        device_map={"": 0},
    ).eval()
    config = GenerationConfig(
        do_sample=False,
        max_new_tokens=10,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    prompts = []
    for r in records("inputs.jsonl"):
        prompt = get_anscheck_prompt(
            r["category"], r["question"], r["reference"], r["response"], r["unanswerable"]
        )
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
        )
        prompts.append((r["item"], ids))
    prompts.sort(key=lambda pair: len(pair[1]))
    write_json(
        OUT / "judge_plan.json",
        {
            "model": model_path.name,
            "n": len(prompts),
            "max_new_tokens": 10,
            "device": torch.cuda.get_device_name(),
            "dtype": "bfloat16",
            "attention": "flash_attention_2",
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    results = []
    for batch in batched(prompts, 64):
        padded = tokenizer.pad(
            {"input_ids": [ids for _, ids in batch]}, padding=True, return_tensors="pt"
        )
        generated = model.generate(**padded.to(model.device), generation_config=config)
        output = generated[:, padded.input_ids.shape[1] :]
        decoded = tokenizer.batch_decode(output, skip_special_tokens=True)
        for (item, _), text in zip(batch, decoded, strict=True):
            results.append({"item": item, "answer": text, "label": "yes" in text.lower()})
        if len(results) % 512 == 0:
            print(f"local judge {len(results)}/{len(prompts)}")
    results.sort(key=lambda r: r["item"])
    write_jsonl(OUT / "local.jsonl", results)
    print(f"local judge complete · {len(results)} decisions")


def agreement(pairs):
    a, b = zip(*pairs, strict=True)
    observed = fmean(x == y for x, y in pairs)
    null = fmean(a) * fmean(b) + (1 - fmean(a)) * (1 - fmean(b))
    return {
        "n": len(pairs),
        "agreement": observed,
        "kappa": (observed - null) / (1 - null) if null < 1 else None,
        "positive_a": fmean(a),
        "positive_b": fmean(b),
    }


def summarize():
    inputs, local = records("inputs.jsonl"), records("local.jsonl")
    links = records("links.jsonl")
    if [r["item"] for r in local] != list(range(len(inputs))):
        raise ValueError("incomplete local judgments")
    blind = {}
    for card, labels in zip(records("mapping.jsonl"), records("labels.jsonl"), strict=True):
        if labels["card"] != card["card"] or set(labels["labels"]) - {"0", "1"}:
            raise ValueError(f"invalid review at card {card['card']}")
        for item, value in zip(card["items"], labels["labels"], strict=True):
            blind[item] = value == "1"

    calibration, study = defaultdict(list), defaultdict(lambda: defaultdict(dict))
    for r in links:
        key, qid, method = r["item"], r["qid"], r["method"]
        current = local[key]["label"]
        if r["history"] is not None:
            target = r["history"]["label"]
            calibration["local_history"].append((current, target))
            if normalize_answer(inputs[key]["response"]) != "no information available":
                calibration["local_history_nontemplate"].append((current, target))
            if r["run"] in HISTORICAL and not qid.endswith("_abs"):
                calibration["blind_history"].append((blind[key], target))
                calibration["local_anchor"].append((current, target))
            continue
        group = study[r["run"]][qid]
        group[method] = current
        if method in ("fine", "full"):
            group["blind_" + method] = blind[key]
            calibration["blind_local_" + r["run"]].append((blind[key], current))

    result = {
        "history_models": sorted({r["history"]["model"] for r in links if r["history"]}),
        "calibration": {name: agreement(pairs) for name, pairs in calibration.items()},
        "blind_unique": len(blind),
        "local_unique": len(local),
        "unusual_outputs": sum(
            r["answer"].strip().lower().rstrip(".!") not in {"yes", "no"} for r in local
        ),
        "runs": {},
    }
    for name, questions in study.items():
        metrics = {
            k: fmean(r[k] for r in questions.values()) for k in next(iter(questions.values()))
        }
        paired_results = {}
        for label in ("", "blind_"):
            delta = [r[label + "fine"] - r[label + "full"] for r in questions.values()]
            paired_results[label + "fine-full"] = paired(list(questions), delta)
        result["runs"][name] = {"rates": metrics, "exploratory": paired_results}
        print(name, {k: round(v, 4) for k, v in metrics.items()})
    write_json(OUT / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("historical_root", type=Path)
    commands.add_parser("judge")
    commands.add_parser("summarize")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.historical_root)
    elif args.action == "judge":
        judge()
    else:
        summarize()


if __name__ == "__main__":
    main()
