"""独立计算 LongBench Pro 单次生成的官方分数和 pass@1。"""

import argparse
import json
from pathlib import Path

from benchmarks.documents import coverage, document_id, format_percent, mean_score
from benchmarks.generation import load_scored_summary, read_generation, write_scored_summary
from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.vendor.longbench_pro import (
    DIFFICULTIES, EVALUATOR_REVISION, TASK_METRIC_CONFIG, is_passed, score_prediction,
)
from .data import (
    load_planned_samples, normalize_contextual_requirements, normalize_languages,
    normalize_primary_tasks, normalize_token_lengths,
)
from .embedding import load_embedding_scorer, resolve_default_embedding_model_path


def _statistics(rows):
    counts = coverage(rows)
    answered = counts["answered_samples"]
    passed = sum(
        is_passed(row["primary_task"], row["score"])
        for row in rows if row.get("status") != "skipped"
    )
    return {
        **counts, "score": mean_score(rows), "pass_at_1": passed / answered if answered else None,
    }


def summarize_scores(
    rows, languages=None, token_lengths=None, contextual_requirements=None, primary_tasks=None,
) -> dict:
    if not rows:
        raise ValueError("cannot score an empty LongBench Pro result")

    def selected(field, values, normalize):
        return normalize(values if values is not None else {row[field] for row in rows})

    requirements = selected(
        "contextual_requirement", contextual_requirements, normalize_contextual_requirements,
    )
    lengths = selected("token_length", token_lengths, normalize_token_lengths)
    tasks = selected("primary_task", primary_tasks, normalize_primary_tasks)
    secondary = {row["secondary_task"] for row in rows}
    difficulties = {row["difficulty"] for row in rows}
    choices = {
        "contextual_requirement": requirements,
        "token_length": lengths,
        "primary_task": tasks,
        "secondary_task": [task for task in TASK_METRIC_CONFIG if task in secondary],
        "difficulty": [level for level in DIFFICULTIES if level in difficulties],
        "language": selected("language", languages, normalize_languages),
    }
    dimensions = {}
    for field, values in choices.items():
        groups = []
        for value in values:
            group = {field: value, **_statistics([r for r in rows if r[field] == value])}
            if field == "secondary_task":
                group["metric_name"] = TASK_METRIC_CONFIG[value]
            groups.append(group)
        dimensions[field] = groups

    def by_length(field):
        return [
            {field: value, "token_length": length, **_statistics([
                r for r in rows if r[field] == value and r["token_length"] == length
            ])}
            for value in choices[field] for length in lengths
        ]

    overall = _statistics(rows)
    return {
        "metric": "official_score", **overall,
        "missing_predictions": overall["skipped_samples"],
        "failed_samples": sum(
            not row["scoring_succeeded"] for row in rows if row.get("status") != "skipped"
        ),
        "groups": dimensions["contextual_requirement"], "dimensions": dimensions,
        "by_requirement_and_length": by_length("contextual_requirement"),
        "by_task_and_length": by_length("primary_task"),
    }


def score_run(
    run_dir, resume=False, data_dir=None, embedding_model_path=None, embedding_batch_size=8,
    device=None, embedding_scorer=None, summarize_method=None,
) -> dict:
    if embedding_batch_size < 1:
        raise ValueError("--embedding-batch-size must be positive")
    directory = Path(run_dir).expanduser().resolve()
    with run_lock(directory):
        scoring_path = directory / "scoring_config.json"
        summary_path = directory / "summary.json"
        started = scoring_path.exists() or summary_path.exists()
        if started and not resume:
            raise FileExistsError(f"scoring already started in {directory}, use --resume")
        config = json.loads((directory / "evaluation_config.json").read_text(encoding="utf-8"))
        if config["benchmark"] != "longbench_pro":
            raise ValueError(f"expected a LongBench Pro run, got {config['benchmark']}")
        data = config["data"]
        samples = load_planned_samples(data, data_dir)
        predictions, digests = read_generation(directory, samples, "prediction", config)
        needs_embedding = any(
            row.get("status") != "skipped" and TASK_METRIC_CONFIG[s.secondary_task] == "Summary"
            for s, row in zip(samples, predictions, strict=True)
        )
        model = None
        if needs_embedding:
            path = Path(embedding_model_path or resolve_default_embedding_model_path())
            path = path.expanduser().resolve()
            model = {"path": str(path), "name": path.name}
        scoring = {
            "benchmark": "longbench_pro", "evaluator_revision": EVALUATOR_REVISION,
            "data_fingerprint": data["fingerprint"], **digests,
            "needs_embedding": needs_embedding, "embedding_model": model,
            "summary_weights": {"semantic": 0.5, "rouge_l": 0.5},
        }
        if started:
            if not scoring_path.is_file() or json.loads(scoring_path.read_text("utf-8")) != scoring:
                raise ValueError("saved LongBench Pro scoring settings, predictions or data differ")
            if summary_path.exists():
                return load_scored_summary(directory, summarize_method)

        if needs_embedding and embedding_scorer is None:
            embedding_scorer = load_embedding_scorer(
                path, device=device, batch_size=embedding_batch_size,
            )
        write_json(scoring_path, scoring)
        rows = []
        for sample, row in zip(samples, predictions, strict=True):
            if row.get("status") == "skipped":
                succeeded = score = passed = None
            else:
                succeeded, score = score_prediction(
                    sample.secondary_task, sample.answers, row["prediction"],
                    is_zh=sample.language == "Chinese", embedding_scorer=embedding_scorer,
                )
                passed = is_passed(sample.primary_task, score)
            rows.append({
                **row, "document_id": document_id(sample.context), "language": sample.language,
                "token_length": sample.token_length, "primary_task": sample.primary_task,
                "secondary_task": sample.secondary_task, "difficulty": sample.difficulty,
                "contextual_requirement": sample.contextual_requirement,
                "question": sample.question_nonthinking, "answers": list(sample.answers),
                "metric_name": TASK_METRIC_CONFIG[sample.secondary_task],
                "scoring_succeeded": succeeded, "score": score, "passed": passed,
            })
        metrics = summarize_scores(
            rows, data["languages"], data["token_lengths"],
            data["contextual_requirements"], data["primary_tasks"],
        )
        summary = {**config, "scoring_config": scoring, "metrics": metrics}
        write_jsonl(directory / "details.jsonl", rows)
        return write_scored_summary(directory, summary, rows, summarize_method)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, required=True, help="已完成生成的运行目录")
    parser.add_argument("--benchmark-data", type=Path, help="跨机器评分时指定本地数据目录")
    parser.add_argument("--embedding-model-path", type=Path,
                        default=resolve_default_embedding_model_path())
    parser.add_argument("--embedding-batch-size", type=int, default=8)
    parser.add_argument("--device", help="嵌入模型设备，默认使用首张可见 GPU，无 CUDA 时用 CPU")
    parser.add_argument("--resume", action="store_true", help="核对评分配置并复用已完成的汇总")
    args = parser.parse_args(argv)
    metrics = score_run(
        args.run_dir, args.resume, args.benchmark_data, args.embedding_model_path,
        args.embedding_batch_size, args.device,
    )["metrics"]
    print(f"LongBench Pro | score {format_percent(metrics['score'])} | "
          f"pass@1 {format_percent(metrics['pass_at_1'])} | "
          f"answered {metrics['answered_samples']}/{metrics['samples']}", flush=True)


if __name__ == "__main__":
    main()
