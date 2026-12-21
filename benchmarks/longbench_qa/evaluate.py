"""按正文调度 LongBench 英文问答，汇总各子集和总体 Answer F1。"""

import json
from pathlib import Path
import time

from benchmarks.documents import group_by_document, shard_groups
from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.judge_launch import add_judge_arguments, run_answer_judge
from benchmarks.output import add_output_arguments, evaluation_directory
from benchmarks.parallel import resolve_generation_devices, run_workers
from benchmarks.progress import QuestionTimer
from benchmarks.vendor.longbench import (
    EVALUATOR_REVISION, QA_SUBSETS, SUBSET_MAX_NEW_TOKENS, SUBSET_TASK_TYPES,
)
from .data import (
    SUBSET_QUESTION_FORMATS, SYSTEM_PROMPT, load_longbench_qa, longbench_qa_data_identity,
    normalize_subsets,
)


def add_evaluation_arguments(parser, output_root, checkpoint_layout=False):
    parser.allow_abbrev = False
    parser.add_argument("--subsets", nargs="+", choices=QA_SUBSETS, default=list(QA_SUBSETS),
                        help="要评估的 LongBench 英文问答子集，默认全部六项")
    parser.add_argument(
        "--benchmark-data", type=Path,
        default=Path(__file__).resolve().parents[2] / "data/benchmarks/longbench_qa",
    )
    add_output_arguments(parser, output_root, checkpoint_layout)
    parser.add_argument("--batch-size-per-gpu", type=int, default=1, help="每卡批处理数，默认 1")
    parser.add_argument("--max-new-tokens", type=int, default=None,
                        help="统一覆盖每题生成上限，默认按子集顺序使用官方预算 128/128/64/32/32/32")
    parser.add_argument("--resume", action="store_true", help="沿用原配置与已评分结果，补齐剩余题目")
    add_judge_arguments(parser)


def summarize_scores(rows, subsets=None):
    if not rows:
        raise ValueError("cannot score an empty LongBench-QA result")
    if subsets is None:
        subsets = {row["dataset"] for row in rows}
    groups = []
    for subset in normalize_subsets(subsets):
        scores = [row["score"] for row in rows if row["dataset"] == subset]
        groups.append({
            "dataset": subset, "task_type": SUBSET_TASK_TYPES[subset], "samples": len(scores),
            "score": sum(scores) / len(scores) if scores else None,
        })
    group_scores = [group["score"] for group in groups if group["samples"]]
    return {
        "metric": "answer_f1", "score": sum(group_scores) / len(group_scores),
        "micro_score": sum(row["score"] for row in rows) / len(rows),
        "aggregation": "macro_by_dataset", "samples": len(rows),
        "missing_predictions": 0, "groups": groups,
    }


def evaluate_samples(directory, samples, devices, batch_size, lock):
    progress = directory / "progress"
    progress.mkdir(exist_ok=True)
    paths = [progress / f"{i}.json" for i in range(len(samples))]
    pending = [i for i, path in enumerate(paths) if not path.is_file()]
    if pending and not devices:
        raise ValueError("LongBench-QA generation requires a visible GPU")
    already_completed = len(samples) - len(pending)
    timer = QuestionTimer(already_completed)
    print(f"LongBench-QA {directory.name} | {already_completed}/{len(samples)} | {directory}",
          flush=True)

    def report_progress(completed=None):
        if completed is None:
            completed = already_completed + sum(paths[i].is_file() for i in pending)
        elapsed = time.monotonic() - timer.started
        print(f"LongBench-QA {directory.name} | {completed}/{len(samples)} | {elapsed:.0f}s | "
              f"{timer.format_rate(completed)}", flush=True)

    shards = shard_groups(group_by_document(pending, lambda i: samples[i].history), len(devices))
    run_workers("benchmarks.longbench_qa.worker", directory, devices, shards, batch_size, lock,
                report_progress)
    rows = []
    for sample, path in zip(samples, paths):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["question_id"] != sample.id:
            raise ValueError(f"{path}: expected a result for {sample.id}")
        rows.append(row)
    if pending:
        report_progress(len(rows))
    return rows


def run_evaluation(args, method, settings, load_adapter, output_name, checkpoint_name=None):
    devices = resolve_generation_devices(args)
    subsets = normalize_subsets(args.subsets)
    budgets = args.max_new_tokens
    if budgets is None:
        budgets = {s: SUBSET_MAX_NEW_TOKENS[s] for s in subsets}
    directory = evaluation_directory(args, "longbench_qa", output_name, checkpoint_name)
    samples = load_longbench_qa(args.benchmark_data, subsets)
    config = {
        "benchmark": "longbench_qa", "split": "test", "subsets": list(subsets), "method": method,
        "settings": {
            **settings, "system_prompt": SYSTEM_PROMPT,
            "question_formats": {s: SUBSET_QUESTION_FORMATS[s] for s in subsets},
            "decoding": "greedy", "max_new_tokens": budgets,
        },
        "adapter": {"module": load_adapter.__module__, "factory": load_adapter.__name__},
        "data": longbench_qa_data_identity(samples, args.benchmark_data, subsets),
        "scoring": {"metric": "answer_f1", "source_commit": EVALUATOR_REVISION},
    }
    if not args.resume:
        directory.mkdir(parents=True, exist_ok=False)
    config_path = directory / "evaluation_config.json"
    with run_lock(directory) as lock:
        if args.resume:
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("saved LongBench-QA settings or data differ")
        else:
            write_json(config_path, config)
        summary_path = directory / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            rows = evaluate_samples(directory, samples, devices, args.batch_size_per_gpu, lock)
            summary = {**config, "metrics": summarize_scores(rows, subsets)}
            write_jsonl(directory / "details.jsonl", rows)
            write_jsonl(directory / "predictions.jsonl", (
                {"question_id": row["question_id"], "predicted_answer": row["predicted_answer"]}
                for row in rows
            ))
            write_json(summary_path, summary)
        for path in (directory / "progress").glob("[0-9]*.json"):
            path.unlink()

    metrics = summary["metrics"]
    print(f"LongBench-QA | Macro F1 {metrics['score']:.2%} | Micro F1 {metrics['micro_score']:.2%} "
          f"({metrics['samples']} questions, {len(subsets)} subsets)", flush=True)
    if args.judge:
        run_answer_judge(directory, args.resume, args.judge_provider)
    return summary
