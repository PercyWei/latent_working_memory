"""按正文调度 BABILong 并汇总任务与长度组合的准确率。"""

import json
from pathlib import Path
from statistics import fmean
import time

from benchmarks.documents import group_by_document, shard_groups
from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.judge_launch import add_judge_arguments, run_answer_judge
from benchmarks.output import add_output_arguments, evaluation_directory
from benchmarks.parallel import resolve_generation_devices, run_workers
from benchmarks.progress import QuestionTimer
from benchmarks.vendor.babilong import (
    DEFAULT_LENGTHS, DEFAULT_TASKS, EVALUATOR_REVISION, SUPPORTED_LENGTHS, SUPPORTED_TASKS,
)
from .data import (
    DEFAULT_MAX_NEW_TOKENS, SYSTEM_PROMPT, babilong_data_identity, load_babilong,
    normalize_lengths, normalize_tasks,
)


def add_evaluation_arguments(parser, output_root, checkpoint_layout=False):
    parser.allow_abbrev = False
    parser.add_argument("--tasks", nargs="+", choices=SUPPORTED_TASKS, default=list(DEFAULT_TASKS),
                        help="要评估的 BABILong 任务，默认 qa1 qa2 qa3")
    parser.add_argument("--lengths", nargs="+", choices=SUPPORTED_LENGTHS,
                        default=list(DEFAULT_LENGTHS), help="上下文长度，默认 0k 8k 16k")
    parser.add_argument(
        "--benchmark-data", type=Path,
        default=Path(__file__).resolve().parents[2] / "data/benchmarks/babilong",
    )
    add_output_arguments(parser, output_root, checkpoint_layout)
    parser.add_argument("--batch-size-per-gpu", type=int, default=1, help="每卡批处理数，默认 1")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
                        help="每题最多生成的新 token 数，默认 20")
    parser.add_argument("--resume", action="store_true", help="核对配置后补齐未评估的问题")
    add_judge_arguments(parser)


def summarize_scores(rows, tasks=None, lengths=None) -> dict:
    if not rows:
        raise ValueError("cannot score an empty BABILong result")
    tasks = normalize_tasks(tasks if tasks is not None else {row["task"] for row in rows})
    lengths = normalize_lengths(lengths if lengths is not None else {row["length"] for row in rows})
    cells = {(task, length): [] for task in tasks for length in lengths}
    for row in rows:
        cells[row["task"], row["length"]].append(row["score"])

    groups = [
        {"task": task, "length": length, "samples": len(scores),
         "score": fmean(scores) if scores else None}
        for (task, length), scores in cells.items()
    ]

    def by_dimension(key, values):
        results = []
        for value in values:
            scores = [g["score"] for g in groups if g[key] == value and g["samples"]]
            samples = [row["score"] for row in rows if row[key] == value]
            results.append({
                key: value, "samples": len(samples), "score": fmean(scores) if scores else None,
                "micro_score": fmean(samples) if samples else None,
            })
        return results

    return {
        "metric": "accuracy", "score": fmean(g["score"] for g in groups if g["samples"]),
        "micro_score": fmean(row["score"] for row in rows), "aggregation": "macro_by_task_length",
        "samples": len(rows), "missing_predictions": 0, "groups": groups,
        "by_task": by_dimension("task", tasks), "by_length": by_dimension("length", lengths),
    }


def evaluate_samples(directory, samples, devices, batch_size, lock):
    progress = directory / "progress"
    progress.mkdir(exist_ok=True)
    paths = [progress / f"{i}.json" for i in range(len(samples))]
    pending = [i for i, path in enumerate(paths) if not path.is_file()]
    if pending and not devices:
        raise ValueError("BABILong generation requires a visible GPU")
    already_completed = len(samples) - len(pending)
    timer = QuestionTimer(already_completed)
    print(f"BABILong {directory.name} | {already_completed}/{len(samples)} | {directory}",
          flush=True)

    def report_progress(completed=None):
        if completed is None:
            completed = already_completed + sum(paths[i].is_file() for i in pending)
        elapsed = time.monotonic() - timer.started
        print(f"BABILong {directory.name} | {completed}/{len(samples)} | {elapsed:.0f}s | "
              f"{timer.format_rate(completed)}", flush=True)

    shards = shard_groups(group_by_document(pending, lambda i: samples[i].history), len(devices))
    run_workers("benchmarks.babilong.worker", directory, devices, shards, batch_size, lock,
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
    tasks, lengths = normalize_tasks(args.tasks), normalize_lengths(args.lengths)
    directory = evaluation_directory(args, "babilong", output_name, checkpoint_name)
    samples = load_babilong(args.benchmark_data, tasks, lengths)
    config = {
        "benchmark": "babilong", "split": "test", "tasks": list(tasks), "lengths": list(lengths),
        "method": method,
        "settings": {
            **settings, "system_prompt": SYSTEM_PROMPT, "prompt_mode": "zero_shot",
            "decoding": "greedy", "max_new_tokens": args.max_new_tokens,
        },
        "adapter": {"module": load_adapter.__module__, "factory": load_adapter.__name__},
        "data": babilong_data_identity(samples, args.benchmark_data, tasks, lengths),
        "scoring": {"metric": "accuracy", "source_commit": EVALUATOR_REVISION},
    }
    if not args.resume:
        directory.mkdir(parents=True, exist_ok=False)
    config_path = directory / "evaluation_config.json"
    with run_lock(directory) as lock:
        if args.resume:
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("saved BABILong settings or data differ")
        else:
            write_json(config_path, config)
        summary_path = directory / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            rows = evaluate_samples(directory, samples, devices, args.batch_size_per_gpu, lock)
            summary = {**config, "metrics": summarize_scores(rows, tasks, lengths)}
            write_jsonl(directory / "details.jsonl", rows)
            write_jsonl(directory / "predictions.jsonl", (
                {"question_id": row["question_id"], "predicted_answer": row["predicted_answer"]}
                for row in rows
            ))
            write_json(summary_path, summary)
        for path in (directory / "progress").glob("[0-9]*.json"):
            path.unlink()

    metrics = summary["metrics"]
    print(f"BABILong | Macro accuracy {metrics['score']:.2%} | "
          f"Micro accuracy {metrics['micro_score']:.2%} ({metrics['samples']} questions)",
          flush=True)
    if args.judge:
        run_answer_judge(directory, args.resume, args.judge_provider)
    return summary
