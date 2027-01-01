"""用 LongMemEval 官方裁判判分，同一题面、参考答案与原样回答只提交一次。"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
from itertools import islice
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

from benchmarks.chat_api import resolve_credentials
from benchmarks.io import run_lock, write_json
from benchmarks.judge_launch import add_judge_provider_argument
from benchmarks.longmemeval.data import (
    QUESTION_TYPES,
    LongMemEvalInput,
    LongMemEvalSample,
    load_longmemeval,
)
from benchmarks.longmemeval.judge import JUDGE_MODEL, JUDGE_OPTIONS, judge_answer

from . import ROOT
from .analyze import GUARDS, LME, holm, paired
from .review import agreement


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def _key(category, unanswerable, question, reference, response):
    if (
        category not in QUESTION_TYPES
        or not isinstance(unanswerable, bool)
        or not isinstance(question, str)
        or not question.strip()
        or type(reference) not in (str, int)
        or not isinstance(response, str)
    ):
        raise ValueError("invalid LongMemEval judge input")
    return category, unanswerable, question, reference, response


def _label(result):
    if result["model"] != JUDGE_MODEL or not isinstance(result["label"], bool):
        raise ValueError(f"expected a boolean {JUDGE_MODEL} judgment")
    return result["label"]


def _review_inputs(directory):
    return {
        r["item"]: _key(
            r["category"], r["unanswerable"], r["question"], r["reference"], r["response"]
        )
        for r in _rows(directory / "inputs.jsonl")
    }


def _judge(key, provider):
    category, unanswerable, question, reference, response = key
    # 官方接口仅用 ID 中的 _abs 决定是否套用拒答提示，题号不参与去重。
    sample = LongMemEvalSample(
        "item_abs" if unanswerable else "item",
        LongMemEvalInput((), question, ""),
        category,
        reference,
    )
    return _label(judge_answer(sample, response, provider=provider))


def judge_cached(keys, concurrency=24, judge_provider=None, anchors=None):
    """独占目录，主线程逐条追加并刷新。失败后停止派发，仍保存其余在途成功结果。"""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    if JUDGE_MODEL != "gpt-6-luna" or JUDGE_OPTIONS != {
        "reasoning_effort": "none",
        "temperature": 0,
        "max_completion_tokens": 10,
    }:
        raise ValueError("LongMemEval judge settings changed")
    start = perf_counter()
    unique = dict.fromkeys(_key(*key) for key in keys)
    if not unique:
        raise ValueError("no predictions to judge")
    path = ROOT / "official_judge/cache.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = {}
    with run_lock(path.parent), path.open("a", encoding="utf-8", buffering=1) as cache:
        for row in _rows(path):
            key = _key(*row["key"])
            label = _label(row)
            if key in unique:
                if key in labels:
                    raise ValueError("duplicate official judge cache key")
                labels[key] = label

        def save(key, value):
            row = {"key": key, "model": JUDGE_MODEL, "label": value}
            cache.write(json.dumps(row, ensure_ascii=False) + "\n")
            labels[key] = value

        if anchors is not None:
            inputs = _review_inputs(anchors.parent)
            for link in _rows(anchors):
                key = inputs[link["item"]]
                if key in unique and link["history"] is not None:
                    value = _label(link["history"])
                    if key not in labels:
                        save(key, value)
                    elif labels[key] != value:
                        raise ValueError("conflicting historical judgments for the same input")

        pending = [key for key in unique if key not in labels]
        print(f"{JUDGE_MODEL} | unique {len(unique)}, pending {len(pending)} | {path}", flush=True)
        if pending:
            try:
                resolve_credentials(judge_provider)
            except Exception:
                raise RuntimeError("missing or invalid official judge credentials") from None
        todo = iter(pending)
        active = {}
        failed = 0
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            while True:
                if not failed:
                    for key in islice(todo, concurrency - len(active)):
                        active[pool.submit(_judge, key, judge_provider)] = key
                if not active:
                    break
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for task in done:
                    key = active.pop(task)
                    if task.exception() is not None:
                        failed += 1
                        continue
                    save(key, task.result())
                    if len(labels) % 100 == 0:
                        elapsed = perf_counter() - start
                        print(f"judged {len(labels)}/{len(unique)} | {elapsed:.1f}s", flush=True)
        if failed:
            # 网络异常可能包含 URL 或密钥，只报告失败数量，不传递原始异常。
            raise RuntimeError(
                f"official judge API failed for {failed} requests or returned invalid judgments. "
                "Check credentials and service availability, then rerun to resume."
            )
    return labels, len(pending)


def _predictions(node, prefix=""):
    """路径保留完整层级，如 lengths/4096/generation/GL。"""
    for name, child in node.items():
        if name == "generation":
            if not child:
                raise ValueError(f"empty generation at {prefix}")
            for condition, result in child.items():
                yield f"{prefix}generation/{condition}", result["prediction"]
        elif isinstance(child, dict):
            if name in ("lengths", "placements") and (
                not child or any("generation" not in trial for trial in child.values())
            ):
                raise ValueError(f"incomplete generation at {prefix}{name}")
            yield from _predictions(child, f"{prefix}{name}/")


def _metadata(keys, labels, new):
    return {
        "judge_model": JUDGE_MODEL,
        "judge_options": JUDGE_OPTIONS,
        "n_predictions": len(keys),
        "blank_responses": sum(not key[-1].strip() for key in keys),
        "n_unique": len(labels),
        "n_newly_judged": new,
        "n_errors": 0,
        "coverage": len(labels) / len(set(keys)),
    }


def judge_file(details, out, concurrency=24, judge_provider=None, anchors=None):
    start = perf_counter()
    content = details.read_bytes()
    index = {}
    for line in content.splitlines():
        row = json.loads(line)
        qid = row["id"]
        if not isinstance(qid, str) or not qid or qid in index:
            raise ValueError("invalid or duplicate question ID")
        conditions = index[qid] = {}
        for path, response in _predictions(row):
            if path in conditions:
                raise ValueError(f"duplicate condition {qid}/{path}")
            conditions[path] = _key(
                row["category"],
                row.get("unanswerable", "_abs" in qid),
                row["query"],
                row["reference"],
                response,
            )
        if not conditions:
            raise ValueError(f"no predictions for {qid}")
    keys = [key for conditions in index.values() for key in conditions.values()]
    labels, new = judge_cached(keys, concurrency, judge_provider, anchors)
    result = {
        **_metadata(keys, labels, new),
        "details_sha256": hashlib.sha256(content).hexdigest(),
        "labels": {
            qid: {path: labels[key] for path, key in conditions.items()}
            for qid, conditions in index.items()
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    print(
        f"{len(index)} questions, {len(keys)} predictions | {perf_counter() - start:.1f}s | {out}"
    )
    return result


def _existing(allow_missing):
    """预算记录沿用主实验的题面。跨写端、跨预算检查题集、题面、参考答案。"""
    runs, questions, cohorts = {}, {}, {}
    for stage, names in (("eval", LME + GUARDS), ("budget", LME)):
        for name in names:
            run = f"{stage}/{name}"
            directory = ROOT / run
            if allow_missing and not directory.exists():
                print(f"missing {run}", flush=True)
                continue
            rows = list(_rows(directory / "details.jsonl"))
            ids = [r["id"] for r in rows]
            if not ids or len(ids) != len(set(ids)):
                raise ValueError(f"{run}: missing or duplicate questions")
            conditions = set(rows[0]["generation"])
            plan = directory / "plan.json"
            if plan.exists():
                expected = json.loads(plan.read_text())
                if ids != expected["question_ids"] or (
                    stage == "eval" and conditions != set(expected["decode"])
                ):
                    raise ValueError(f"{run}: questions or conditions differ from plan")
            guard = name in GUARDS
            if cohorts.setdefault(guard, set(ids)) != set(ids):
                raise ValueError(f"{run}: question sets differ")
            if stage == "budget" and ids[0] not in questions:
                # --allow-missing 可单独处理预算目录，两份主实验均缺失时从本地基准取题面。
                for s in load_longmemeval("longmemeval_s_cleaned", "data/benchmarks/longmemeval"):
                    questions[s.id] = (s.question_type, s.input.question, str(s.answer))
            index = runs[run] = {}
            for r in rows:
                qid = r["id"]
                if not conditions or set(r["generation"]) != conditions or ("_abs" in qid) != guard:
                    raise ValueError(f"{run}: invalid conditions or split for {qid}")
                if stage == "eval":
                    source = (r["category"], r["query"], r["reference"])
                    if questions.setdefault(qid, source) != source:
                        raise ValueError(f"{run}: question differs for {qid}")
                category, query, reference = questions[qid]
                if r["reference"] != reference:
                    raise ValueError(f"{run}: reference differs for {qid}")
                index[qid] = {
                    name: _key(category, guard, query, reference, y["prediction"])
                    for name, y in r["generation"].items()
                }
    return runs


def _calibration(runs, labels):
    """以去重后的复核条目为单位，与两种已有判分各自在共同覆盖集上比较。"""
    directory = ROOT / "review"
    local, blind = directory / "local.jsonl", directory / "labels.jsonl"
    if not local.exists() and not blind.exists():
        return {}
    inputs = _review_inputs(directory)
    items = set()
    for link in _rows(directory / "links.jsonl"):
        run = f"eval/{link['run']}"
        item = link["item"]
        if run in runs and inputs[item] != runs[run][link["qid"]][link["method"]]:
            raise ValueError(f"review item {item} differs from {run}")
        if inputs[item] in labels:
            items.add(item)
    reviews = {}
    if local.exists():
        reviews["local"] = {r["item"]: r["label"] for r in _rows(local)}
        if set(reviews["local"]) != set(inputs) or any(
            not isinstance(value, bool) for value in reviews["local"].values()
        ):
            raise ValueError("incomplete or invalid local judgments")
    if blind.exists():
        reviews["blind"] = {}
        for card, answers in zip(_rows(directory / "mapping.jsonl"), _rows(blind), strict=True):
            if card["card"] != answers["card"] or set(answers["labels"]) - {"0", "1"}:
                raise ValueError(f"invalid review at card {card['card']}")
            for item, value in zip(card["items"], answers["labels"], strict=True):
                reviews["blind"][item] = value == "1"
    result = {}
    for name, review in reviews.items():
        pairs = [(labels[inputs[i]], review[i]) for i in items.intersection(review)]
        result[name] = agreement(pairs) if pairs else {"n": 0, "agreement": None, "kappa": None}
    return result


def judge_existing(allow_missing=False, concurrency=24, judge_provider=None, anchors=None):
    start = perf_counter()
    runs = _existing(allow_missing)
    keys = [key for rows in runs.values() for row in rows.values() for key in row.values()]
    labels, new = judge_cached(keys, concurrency, judge_provider, anchors)
    report = _metadata(keys, labels, new)
    report["calibration"] = _calibration(runs, labels)
    report["runs"] = {}
    tests = report["tests"] = []
    for run, rows in runs.items():
        stage, name = run.split("/")
        scores = {
            method: [labels[row[method]] for row in rows.values()]
            for method in next(iter(rows.values()))
        }
        blanks = {
            method: sum(not row[method][-1].strip() for row in rows.values()) for method in scores
        }
        report["runs"][run] = {
            "n": len(rows),
            "rates": {method: fmean(values) for method, values in scores.items()},
            "blank_responses": sum(blanks.values()),
            "blank_by_condition": blanks,
        }
        primary = "fine" if stage == "eval" else "fine16"
        if stage == "budget" and f"eval/{name}" in runs:
            main = runs[f"eval/{name}"]
            if "full" in next(iter(main.values())):
                scores["full"] = [labels[main[qid]["full"]] for qid in rows]
        contrasts = [(primary, m) for m in scores if m != primary and primary in scores]
        if {"expanded16", "fine4"} <= scores.keys():
            contrasts.append(("expanded16", "fine4"))
        for a, b in contrasts:
            delta = [u - v for u, v in zip(scores[a], scores[b], strict=True)]
            tests.append({"run": run, "contrast": f"{a}-{b}", **paired(list(rows), delta)})
    holm(tests)
    out = ROOT / "report/official_judge_existing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report)
    print(f"{len(runs)} runs, {len(keys)} predictions | {perf_counter() - start:.1f}s | {out}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    existing = commands.add_parser("judge-existing")
    existing.add_argument("--allow-missing", action="store_true")
    file = commands.add_parser("judge-file")
    file.add_argument("--details", type=Path, required=True)
    file.add_argument("--out", type=Path, required=True)
    file.add_argument(
        "--format",
        choices=("nested_conditions", "auto"),
        default="auto",
        help="自动识别各层级的 generation 字段，当前格式为 nested_conditions",
    )
    for command in (existing, file):
        command.add_argument("--concurrency", type=int, default=24)
        command.add_argument(
            "--anchors", type=Path, help="显式复用 review/links.jsonl 中的历史判定"
        )
        add_judge_provider_argument(command)
    args = parser.parse_args()
    if args.action == "judge-file":
        judge_file(args.details, args.out, args.concurrency, args.judge_provider, args.anchors)
    else:
        judge_existing(args.allow_missing, args.concurrency, args.judge_provider, args.anchors)


if __name__ == "__main__":
    main()
