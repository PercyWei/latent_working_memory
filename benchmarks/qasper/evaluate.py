"""按论文调度 QASPER 问答，并汇总逐题计算的官方 Answer F1。"""

import json
from pathlib import Path
import time

from benchmarks.documents import (
    coverage, finish_qa_results, format_percent, group_by_document, mean_score,
    shard_groups,
)
from benchmarks.io import run_lock, write_json
from benchmarks.judge_launch import add_judge_arguments, run_answer_judge
from benchmarks.output import add_output_arguments, evaluation_directory
from benchmarks.parallel import resolve_generation_devices, run_workers
from benchmarks.progress import QuestionTimer
from benchmarks.vendor.qasper import ANSWER_TYPES, EVALUATOR_REVISION
from .data import (
    ANSWERABILITY_GROUPS, QUESTION_FORMAT, SPLIT_FILES, SYSTEM_PROMPT, answerability_group,
    load_qasper, qasper_data_identity,
)


def add_evaluation_arguments(parser, output_root, checkpoint_layout=False):
    parser.allow_abbrev = False
    parser.add_argument("--split", choices=SPLIT_FILES, default="test", help="QASPER 划分，默认 test")
    parser.add_argument("--benchmark-data", type=Path,
                        default=Path(__file__).resolve().parents[2] / "data/benchmarks/qasper")
    add_output_arguments(parser, output_root, checkpoint_layout)
    parser.add_argument("--batch-size-per-gpu", type=int, default=1, help="每卡批处理数，默认 1")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="每题生成预算，默认 128")
    parser.add_argument("--resume", action="store_true", help="沿用原配置和已评分的逐题结果，补齐剩余题目")
    add_judge_arguments(parser)


def evaluate_papers(directory, papers, devices, batch_size, lock):
    progress = directory / "progress"
    progress.mkdir(exist_ok=True)
    paths = [[progress / f"{i}-{j}.json" for j in range(len(paper.questions))]
             for i, paper in enumerate(papers)]
    total = sum(map(len, paths))

    pending_papers, pending_paths = [], []
    for i, paper_paths in enumerate(paths):
        missing = [path for path in paper_paths if not path.is_file()]
        if missing:
            pending_papers.append(i)
            pending_paths.extend(missing)
    if pending_papers and not devices:
        raise ValueError("QASPER generation requires a visible GPU")
    already_completed = total - len(pending_paths)
    timer = QuestionTimer(already_completed)
    print(f"QASPER {directory.name} | {already_completed}/{total} | {directory}", flush=True)

    def report_progress(completed=None):
        if completed is None:
            completed = already_completed + sum(path.is_file() for path in pending_paths)
        elapsed = time.monotonic() - timer.started
        print(f"QASPER {directory.name} | {completed}/{total} | {elapsed:.0f}s | {timer.format_rate(completed)}",
              flush=True)

    shards = shard_groups(group_by_document(pending_papers, lambda i: papers[i].history), len(devices))
    run_workers("benchmarks.qasper.worker", directory, devices, shards, batch_size, lock, report_progress)
    rows = []
    for paper, paper_paths in zip(papers, paths):
        for question, path in zip(paper.questions, paper_paths):
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["question_id"] != question.id or row["paper_id"] != paper.id:
                raise ValueError(f"{path}: expected a result for {question.id} in {paper.id}")
            rows.append(row)
    if pending_paths:
        report_progress(len(rows))
    return rows


def answer_type_groups(rows):
    empty_score = None if any(row.get("status") == "skipped" for row in rows) else 0.0
    groups = []
    for kind in ANSWER_TYPES:
        group = [row for row in rows if row["answer_type"] == kind]
        groups.append({"answer_type": kind, **coverage(group),
                       "score": mean_score(group) if group else empty_score})
    return groups


def answerability_groups(rows):
    groups = {kind: [] for kind in ANSWERABILITY_GROUPS}
    for row in rows:
        kind = row.get("answerability") or answerability_group(row["references"])
        groups[kind].append(row)
    return [
        {"answerability": kind, **coverage(group), "score": mean_score(group)}
        for kind, group in groups.items()
    ]


def summarize_scores(rows):
    counts = coverage(rows)
    return {
        "metric": "answer_f1", "score": mean_score(rows), **counts,
        "missing_predictions": counts["skipped_samples"], "groups": answer_type_groups(rows),
        "by_answerability": answerability_groups(rows),
    }


def run_evaluation(args, method, settings, load_adapter, output_name, checkpoint_name=None,
                   summarize_method=None):
    directory = evaluation_directory(args, f"qasper/{args.split}", output_name, checkpoint_name)
    devices = resolve_generation_devices(args)
    papers = load_qasper(args.split, args.benchmark_data)
    config = {
        "benchmark": "qasper", "split": args.split, "method": method,
        "settings": {**settings, "system_prompt": SYSTEM_PROMPT, "question_format": QUESTION_FORMAT,
                     "decoding": "greedy", "max_new_tokens": args.max_new_tokens},
        "adapter": {"module": load_adapter.__module__, "factory": load_adapter.__name__},
        "data": qasper_data_identity(papers, args.benchmark_data, args.split),
        "scoring": {"metric": "answer_f1", "source_commit": EVALUATOR_REVISION},
    }
    if not args.resume:
        directory.mkdir(parents=True, exist_ok=False)
    config_path = directory / "evaluation_config.json"
    with run_lock(directory) as lock:
        if args.resume:
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("saved QASPER settings or data differ")
        else:
            write_json(config_path, config)
        summary = finish_qa_results(
            directory, config,
            lambda: evaluate_papers(directory, papers, devices, args.batch_size_per_gpu, lock),
            summarize_scores,
            (paper.id for paper in papers for _ in paper.questions), summarize_method,
        )
        for path in (directory / "progress").glob("[0-9]*-[0-9]*.json"):
            path.unlink()

    metrics = summary["metrics"]
    print(f"QASPER {args.split} | Answer F1 {format_percent(metrics['score'])} "
          f"({metrics['answered_samples']}/{metrics['samples']} answered)", flush=True)
    if args.judge:
        run_answer_judge(directory, args.resume, args.judge_provider)
    return summary
