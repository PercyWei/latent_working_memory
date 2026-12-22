"""调度 MuSiQue-Ans dev 问答，汇总官方 Answer F1 与 EM。"""

import json
from pathlib import Path
import time

from benchmarks.documents import (
    coverage, finish_qa_results, format_percent, mean_score, shard_groups,
)
from benchmarks.io import run_lock, write_json
from benchmarks.judge_launch import add_judge_arguments, run_answer_judge
from benchmarks.output import add_output_arguments, evaluation_directory
from benchmarks.parallel import resolve_generation_devices, run_workers
from benchmarks.progress import QuestionTimer
from benchmarks.vendor.musique import EVALUATOR_REVISION
from .data import (
    INPUT_VARIANTS, QUESTION_FORMAT, SPLIT_FILES, SYSTEM_PROMPT, load_musique,
    musique_data_identity,
)


def add_evaluation_arguments(parser, output_root, checkpoint_layout=False):
    parser.allow_abbrev = False
    parser.add_argument("--split", choices=SPLIT_FILES, default="dev", help="MuSiQue-Ans 划分，默认 dev")
    parser.add_argument("--input-variant", choices=INPUT_VARIANTS, default="official",
                        help="按官方顺序输入全部候选（默认），或读取固定的扩长正文")
    parser.add_argument("--benchmark-data", type=Path,
                        default=Path(__file__).resolve().parents[2] / "data/benchmarks/musique")
    add_output_arguments(parser, output_root, checkpoint_layout)
    parser.add_argument("--batch-size-per-gpu", type=int, default=1, help="每卡批处理数，默认 1")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="每题生成预算，默认 %(default)s")
    parser.add_argument("--resume", action="store_true", help="沿用原配置和已评分的逐题结果，补齐剩余题目")
    add_judge_arguments(parser)


def evaluate_samples(directory, samples, devices, batch_size, lock):
    progress = directory / "progress"
    progress.mkdir(exist_ok=True)
    paths = [progress / f"{i}.json" for i in range(len(samples))]
    pending = [i for i, path in enumerate(paths) if not path.is_file()]
    if pending and not devices:
        raise ValueError("MuSiQue generation requires a visible GPU")
    already_completed = len(samples) - len(pending)
    timer = QuestionTimer(already_completed)
    print(f"MuSiQue {directory.name} | {already_completed}/{len(samples)} | {directory}", flush=True)

    def report_progress(completed=None):
        if completed is None:
            completed = already_completed + sum(paths[i].is_file() for i in pending)
        elapsed = time.monotonic() - timer.started
        print(f"MuSiQue {directory.name} | {completed}/{len(samples)} | {elapsed:.0f}s | "
              f"{timer.format_rate(completed)}", flush=True)

    shards = shard_groups([[i] for i in pending], len(devices))
    run_workers("benchmarks.musique.worker", directory, devices, shards, batch_size, lock, report_progress)
    rows = []
    for sample, path in zip(samples, paths):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["question_id"] != sample.id:
            raise ValueError(f"{path}: expected a result for {sample.id}")
        rows.append(row)
    if pending:
        report_progress(len(rows))
    return rows


def summarize_scores(rows):
    counts = coverage(rows)
    empty_score = None if counts["skipped_samples"] else 0.0
    groups = []
    for hops in (2, 3, 4):
        group = [row for row in rows if row["hops"] == hops]
        groups.append({
            "hops": hops, **coverage(group),
            "score": mean_score(group) if group else empty_score,
            "exact_match": mean_score(group, "exact_match") if group else empty_score,
        })
    return {
        "metric": "answer_f1", "score": mean_score(rows),
        "exact_match": mean_score(rows, "exact_match"),
        **counts, "missing_predictions": counts["skipped_samples"], "groups": groups,
    }


def run_evaluation(args, method, settings, load_adapter, output_name, checkpoint_name=None,
                   summarize_method=None):
    task = f"musique/{args.split}" + ("/ext" if args.input_variant == "ext" else "")
    directory = evaluation_directory(args, task, output_name, checkpoint_name)
    devices = resolve_generation_devices(args)
    samples = load_musique(args.split, args.benchmark_data, args.input_variant)
    settings = {**settings, "input_variant": args.input_variant}
    config = {
        "benchmark": "musique", "split": args.split, "method": method,
        "settings": {**settings, "system_prompt": SYSTEM_PROMPT, "question_format": QUESTION_FORMAT,
                     "decoding": "greedy", "max_new_tokens": args.max_new_tokens},
        "adapter": {"module": load_adapter.__module__, "factory": load_adapter.__name__},
        "data": musique_data_identity(samples, args.benchmark_data, args.split, settings),
        "scoring": {"metric": "answer_f1", "source_commit": EVALUATOR_REVISION},
    }
    if not args.resume:
        directory.mkdir(parents=True, exist_ok=False)
    config_path = directory / "evaluation_config.json"
    with run_lock(directory) as lock:
        if args.resume:
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("saved MuSiQue settings or data differ")
        else:
            write_json(config_path, config)
        summary = finish_qa_results(
            directory, config,
            lambda: evaluate_samples(directory, samples, devices, args.batch_size_per_gpu, lock),
            summarize_scores,
            (s.id for s in samples), summarize_method,
        )
        for path in (directory / "progress").glob("[0-9]*.json"):
            path.unlink()

    metrics = summary["metrics"]
    print(f"MuSiQue {args.split} | Answer F1 {format_percent(metrics['score'])} | "
          f"EM {format_percent(metrics['exact_match'])} "
          f"({metrics['answered_samples']}/{metrics['samples']} answered)", flush=True)
    if args.judge:
        run_answer_judge(directory, args.resume, args.judge_provider)
    return summary
