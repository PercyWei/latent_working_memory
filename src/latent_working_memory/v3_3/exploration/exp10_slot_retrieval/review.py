"""为 LongMemEval 生成匿名卡片，运行本地辅助判分并核对历史一致度。"""

import argparse
from collections import Counter, defaultdict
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
from .analyze import GUARDS, LME, ROOT, paired, read_run, recall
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
def judge(inputs, directory):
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
    for r in inputs:
        prompt = get_anscheck_prompt(
            r["category"], r["question"], r["reference"], r["response"], r["unanswerable"]
        )
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
        )
        prompts.append((r["item"], ids))
    prompts.sort(key=lambda pair: len(pair[1]))
    write_json(
        directory / "judge_plan.json",
        {
            "model": model_path.name,
            "n": len(prompts),
            "max_new_tokens": 10,
            "do_sample": False,
            "use_model_defaults": False,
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
        # 部分基座的默认采样参数会覆盖 GenerationConfig 中显式写出的 False。
        generated = model.generate(
            **padded.to(model.device), generation_config=config, use_model_defaults=False
        )
        output = generated[:, padded.input_ids.shape[1] :]
        decoded = tokenizer.batch_decode(output, skip_special_tokens=True)
        for (item, _), text in zip(batch, decoded, strict=True):
            results.append({"item": item, "answer": text, "label": "yes" in text.lower()})
        if len(results) % 512 == 0:
            print(f"local judge {len(results)}/{len(prompts)}")
    results.sort(key=lambda r: r["item"])
    write_jsonl(directory / "local.jsonl", results)
    print(f"local judge complete · {len(results)} decisions")
    return results


def judge_budget():
    # 只补判新出现的题面、参考答案及回答组合，保持重复回答的判分相同。
    directory = ROOT / "budget/review"
    directory.mkdir(parents=True, exist_ok=False)
    known = {}
    for r, y in zip(records("inputs.jsonl"), records("local.jsonl"), strict=True):
        if not r["unanswerable"]:
            known[r["category"], r["question"], r["reference"], r["response"]] = y["label"]
    new, index = {}, {}
    for name in LME:
        _, _, main = read_run(name)
        with (ROOT / "budget" / name / "details.jsonl").open() as stream:
            for r, b in zip(main, map(json.loads, stream), strict=True):
                if r["id"] != b["id"]:
                    raise ValueError(f"unmatched budget row {r['id']}")
                for key, y in (b["generation"] | {"full": r["generation"]["full"]}).items():
                    value = (r["category"], r["query"], r["reference"], y["prediction"])
                    if value not in known and value not in new:
                        new[value] = {
                            "item": len(new),
                            "unanswerable": False,
                            "category": r["category"],
                            "question": r["query"],
                            "reference": r["reference"],
                            "response": y["prediction"],
                        }
                    index[name, r["id"], key] = value
    write_jsonl(directory / "inputs.jsonl", list(new.values()))
    output = judge(new.values(), directory)
    for value, r in new.items():
        known[value] = output[r["item"]]["label"]
    study = {name: defaultdict(dict) for name in LME}
    for (name, qid, key), value in index.items():
        study[name][qid][key] = known[value]
    write_json(directory / "labels.json", study)
    summary = {}
    for name, questions in study.items():
        rates = {k: fmean(r[k] for r in questions.values()) for k in next(iter(questions.values()))}
        tests = {}
        for a, b in (
            ("fine16", "full"),
            ("fine16", "bm25_16"),
            ("pooled16", "fine16"),
            ("near16", "fine16"),
            ("fine16", "expanded16"),
            ("expanded16", "fine4"),
            ("white_null16", "full"),
            ("oracle16", "full"),
        ):
            tests[f"{a}-{b}"] = paired(list(questions), [r[a] - r[b] for r in questions.values()])
        summary[name] = {"rates": rates, "exploratory": tests}
        print(name, {k: round(v, 4) for k, v in rates.items()})
    write_json(directory / "summary.json", summary)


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


def unique_evidence():
    """排除任何与其他可答题共用标注会话 ID 的问题。"""
    path = Path("data/benchmarks/longmemeval/longmemeval_s_cleaned.json")
    sources = {
        r["question_id"]: set(r["answer_session_ids"])
        for r in json.loads(path.read_text())
        if not r["question_id"].endswith("_abs")
    }
    counts = Counter(s for sessions in sources.values() for s in sessions)
    return {q for q, ids in sources.items() if all(counts[s] == 1 for s in ids)}


def answer_groups(rows, questions, unique):
    """按选中证据和题型拆分完整与稀疏读出的盲评结果。仅作事后诊断。"""
    groups = defaultdict(list)
    for row in rows:
        item = questions[row["id"]]
        groups[row["category"]].append(item)
        if row["id"] in unique:
            groups["unique_evidence"].append(item)
        blocks = set(row["generation"]["fine"]["blocks"])
        found = [blocks.intersection(indices) for indices in row["overlap"]]
        if not any(found):
            group = "untouched"
        elif all(set(indices) <= blocks for indices in row["overlap"]):
            group = "contained"
        elif set(row["centers"]) <= blocks:
            group = "centers_only"
        else:
            group = "partial"
        groups[group].append(item)
    return {
        key: {
            "n": len(items),
            "full_correct": sum(r["blind_full"] for r in items),
            "fine_correct": sum(r["blind_fine"] for r in items),
            "gains": sum(r["blind_fine"] and not r["blind_full"] for r in items),
            "losses": sum(r["blind_full"] and not r["blind_fine"] for r in items),
        }
        for key, items in groups.items()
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
            group = (
                "local_history_nonempty"
                if inputs[key]["response"].strip()
                else "local_history_empty"
            )
            calibration[group].append((current, target))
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
    unique = unique_evidence()
    for name, questions in study.items():
        metrics = {
            k: fmean(r[k] for r in questions.values()) for k in next(iter(questions.values()))
        }
        paired_results = {}
        for label in ("", "blind_"):
            delta = [r[label + "fine"] - r[label + "full"] for r in questions.values()]
            paired_results[label + "fine-full"] = paired(list(questions), delta)
        result["runs"][name] = {
            "rates": metrics,
            "exploratory": paired_results,
            "blank_responses": sum(
                not inputs[r["item"]]["response"].strip() for r in links if r["run"] == name
            ),
        }
        if name in LME:
            report = result["runs"][name]
            rows = read_run(name)[2]
            report["blind_groups"] = answer_groups(rows, questions, unique)
            subset = [r for r in rows if r["id"] in unique]
            report["unique_evidence_recall4"] = {
                k: fmean(recall(r, k) for r in subset) for k in ("mean", "pooled", "fine", "bm25")
            }
            # 只改变两次复核有分歧的判定。下界一律不利于稀疏读出，上界反之。
            different = [
                questions[r["id"]]
                for r in rows
                if r["generation"]["fine"]["prediction"] != r["generation"]["full"]["prediction"]
            ]
            report["disagreement_range"] = [
                sum(
                    select_a(r["fine"], r["blind_fine"]) - select_b(r["full"], r["blind_full"])
                    for r in different
                )
                / len(rows)
                for select_a, select_b in ((min, max), (max, min))
            ]
        print(name, {k: round(v, 4) for k, v in metrics.items()})
    write_json(OUT / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("historical_root", type=Path)
    commands.add_parser("judge")
    commands.add_parser("judge-budget")
    commands.add_parser("summarize")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.historical_root)
    elif args.action == "judge":
        judge(records("inputs.jsonl"), OUT)
    elif args.action == "judge-budget":
        judge_budget()
    else:
        summarize()


if __name__ == "__main__":
    main()
