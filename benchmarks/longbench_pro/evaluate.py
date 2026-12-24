"""按正文调度 LongBench Pro 多卡生成，释放生成进程后启动独立评分。"""

import json
from pathlib import Path
import subprocess

from benchmarks.documents import group_by_document, shard_groups
from benchmarks.generation import (
    GENERATION_STATS, load_scored_summary, read_generation, write_generation,
)
from benchmarks.io import run_lock, write_json
from benchmarks.output import add_output_arguments, evaluation_directory
from benchmarks.parallel import resolve_generation_devices, run_workers
from benchmarks.progress import QuestionTimer
from benchmarks.vendor.longbench_pro import (
    CONTEXTUAL_REQUIREMENTS, DEFAULT_CONTEXTUAL_REQUIREMENTS, DEFAULT_LANGUAGES,
    DEFAULT_TOKEN_LENGTHS, EVALUATOR_REVISION, LANGUAGES, PRIMARY_TASKS, TASK_METRIC_CONFIG,
    TOKEN_LENGTHS,
)
from .data import (
    DEFAULT_MAX_NEW_TOKENS, QUESTION_SEPARATOR, SYSTEM_PROMPT, load_longbench_pro,
    longbench_pro_data_identity, normalize_contextual_requirements, normalize_languages,
    normalize_primary_tasks, normalize_token_lengths,
)
from .embedding import require_embedding_model_path, resolve_default_embedding_model_path


ROOT = Path(__file__).resolve().parents[2]


def add_evaluation_arguments(parser, output_root, checkpoint_layout=False,
                             scoring_embedding_prefix="embedding"):
    parser.allow_abbrev = False
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES,
                        default=list(DEFAULT_LANGUAGES))
    parser.add_argument("--token-lengths", nargs="+", choices=TOKEN_LENGTHS,
                        default=list(DEFAULT_TOKEN_LENGTHS))
    parser.add_argument("--contextual-requirements", nargs="+", choices=CONTEXTUAL_REQUIREMENTS,
                        default=list(DEFAULT_CONTEXTUAL_REQUIREMENTS))
    parser.add_argument("--primary-tasks", nargs="+", choices=PRIMARY_TASKS,
                        help="一级任务全名，默认全部任务")
    parser.add_argument("--benchmark-data", type=Path,
                        default=ROOT / "data/benchmarks/longbench_pro")
    add_output_arguments(parser, output_root, checkpoint_layout)
    parser.add_argument("--batch-size-per-gpu", type=int, default=1, help="每卡并行回答题数")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument(f"--{scoring_embedding_prefix}-model-path", dest="embedding_model_path", type=Path,
                        default=resolve_default_embedding_model_path())
    parser.add_argument(f"--{scoring_embedding_prefix}-batch-size", dest="embedding_batch_size",
                        type=int, default=8)
    parser.add_argument("--skip-scoring", action="store_true", help="只生成回答，稍后独立评分")
    parser.add_argument("--resume", action="store_true", help="沿用原配置，补齐生成或评分")


def _clear_progress(progress):
    for path in progress.glob("[0-9]*.json"):
        path.unlink()


def generate_predictions(directory, samples, devices, batch_size, lock):
    progress = directory / "progress"
    progress.mkdir(exist_ok=True)
    paths = [progress / f"{i}.json" for i in range(len(samples))]
    pending = [i for i, path in enumerate(paths) if not path.is_file()]
    if pending and not devices:
        raise ValueError("LongBench Pro generation requires a visible GPU")
    already_completed = len(samples) - len(pending)
    timer = QuestionTimer(already_completed)
    print(f"LongBench Pro | {already_completed}/{len(samples)} | {directory}", flush=True)

    def report_progress(completed=None):
        if completed is None:
            completed = already_completed + sum(paths[i].is_file() for i in pending)
        print(f"LongBench Pro | {completed}/{len(samples)} | {timer.format_rate(completed)}",
              flush=True)

    groups = group_by_document(pending, lambda i: samples[i].context)
    shards = shard_groups(groups, len(devices))
    run_workers("benchmarks.longbench_pro.worker", directory, devices, shards, batch_size, lock,
                report_progress)
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    write_generation(directory, samples, rows, "prediction")
    if pending:
        report_progress(len(rows))
    _clear_progress(progress)


def launch_scoring(
    directory, resume, embedding_model_path=None, embedding_batch_size=8, data_dir=None,
):
    command = [
        "uv", "run", "--frozen", "python", "-m", "benchmarks.longbench_pro.score",
        "--run-dir", str(Path(directory).expanduser().resolve()),
        "--embedding-batch-size", str(embedding_batch_size),
    ]
    if embedding_model_path is not None:
        model = Path(embedding_model_path).expanduser().resolve()
        command.extend(["--embedding-model-path", str(model)])
    if data_dir is not None:
        command.extend(["--benchmark-data", str(Path(data_dir).expanduser().resolve())])
    if resume:
        command.append("--resume")
    print(f"LongBench Pro | scoring | {directory}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def run_evaluation(
    args, method, settings, load_adapter, output_name, checkpoint_name=None, summarize_method=None,
):
    devices = resolve_generation_devices(args)
    selection = (
        normalize_languages(args.languages), normalize_token_lengths(args.token_lengths),
        normalize_contextual_requirements(args.contextual_requirements),
        normalize_primary_tasks(args.primary_tasks),
    )
    samples = load_longbench_pro(args.benchmark_data, *selection)
    directory = evaluation_directory(args, "longbench_pro", output_name, checkpoint_name)
    predictions = directory / "predictions.jsonl"
    if not args.skip_scoring:
        if args.embedding_batch_size < 1:
            raise ValueError("--embedding-batch-size must be positive")
        # 已完成生成时，独立评分器只为实际作答的摘要题加载嵌入模型。
        if not predictions.exists() and any(
            TASK_METRIC_CONFIG[s.secondary_task] == "Summary" for s in samples
        ):
            require_embedding_model_path(args.embedding_model_path)

    data = longbench_pro_data_identity(samples, args.benchmark_data, *selection)
    config = {
        "benchmark": "longbench_pro", "split": "test", "subset_scope": data["subset_scope"],
        "evaluation_mode": "single_greedy", "prompt_mode": "nonthinking", "method": method,
        "settings": {
            **settings, "system_prompt": SYSTEM_PROMPT, "question_separator": QUESTION_SEPARATOR,
            "decoding": "greedy", "max_new_tokens": args.max_new_tokens,
        },
        "adapter": {"module": load_adapter.__module__, "factory": load_adapter.__name__},
        "generation_stats": GENERATION_STATS,
        "data": data, "scoring": {"metric": "official_score", "source_commit": EVALUATOR_REVISION},
    }
    if not args.resume:
        directory.mkdir(parents=True, exist_ok=False)
    config_path = directory / "evaluation_config.json"
    with run_lock(directory) as lock:
        if args.resume:
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("saved LongBench Pro settings or data differ")
        else:
            write_json(config_path, config)
        if predictions.exists():
            # 上次可能在原子合并完成后、清理逐题文件前中断。
            read_generation(directory, samples, "prediction", config)
            _clear_progress(directory / "progress")
        else:
            generate_predictions(directory, samples, devices, args.batch_size_per_gpu, lock)

    if args.skip_scoring:
        return {**config, "predictions": str(predictions)}
    launch_scoring(directory, args.resume, args.embedding_model_path, args.embedding_batch_size,
                   args.benchmark_data)
    with run_lock(directory):
        return load_scored_summary(directory, summarize_method)
