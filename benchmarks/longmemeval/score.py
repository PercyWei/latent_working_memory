"""使用 LongMemEval 官方提示词评判已生成的回答，按题保存评分。"""

import argparse
import json
from pathlib import Path

from benchmarks.chat_api import resolve_credentials
from benchmarks.data import load_samples
from benchmarks.documents import document_id, format_percent
from benchmarks.generation import load_scored_summary, read_generation, write_scored_summary
from benchmarks.io import run_lock, write_json
from benchmarks.judge_launch import add_judge_provider_argument
from benchmarks.judge_pool import DEFAULT_CONCURRENCY, load_judgments, score_pending
from benchmarks.protocol import data_identity
from .data import LONGMEMEVAL_FILES, format_history
from .judge import JUDGE_MODEL, JUDGE_OPTIONS, JUDGE_REVISION, judge_answer, summarize_scores


def score_run(
    run_dir, resume=False, data_dir=None, concurrency=DEFAULT_CONCURRENCY, judge_provider=None,
    summarize_method=None,
):
    """评分一份已完成生成的 S 或 Oracle 运行；续评只提交尚未得到判定的回答。"""
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    directory = Path(run_dir).expanduser().resolve()
    with run_lock(directory):
        config = json.loads((directory / "evaluation_config.json").read_text(encoding="utf-8"))
        benchmark = config["benchmark"]
        if benchmark not in LONGMEMEVAL_FILES:
            raise ValueError(f"unsupported LongMemEval setting: {benchmark}")
        if data_dir is None:
            data_dir = config["data"]["directory"]
        samples = load_samples(benchmark, data_dir)
        actual_data = data_identity(samples, data_dir, benchmark)
        if actual_data != {**config["data"], "directory": actual_data["directory"]}:
            raise ValueError("data differ from the saved generation run")

        predictions, digests = read_generation(directory, samples, "hypothesis", config)
        scoring = {
            "model": JUDGE_MODEL, **JUDGE_OPTIONS, "source_commit": JUDGE_REVISION,
            "benchmark": benchmark, "data_fingerprint": config["data"]["fingerprint"],
            **digests,
        }
        scoring_path = directory / "scoring_config.json"
        details_path = directory / "details.jsonl"
        rows = {}
        summary_path = directory / "summary.json"
        if scoring_path.exists() or summary_path.exists():
            if not resume:
                raise FileExistsError(f"scoring already started in {directory}; use --resume")
            if not scoring_path.is_file() or json.loads(scoring_path.read_text("utf-8")) != scoring:
                raise ValueError("saved judge settings, predictions or data differ")
            if summary_path.exists():
                return load_scored_summary(directory, summarize_method)
            rows = load_judgments(details_path, (sample.id for sample in samples))

        def record(index, provider=None, label=None):
            sample = samples[index]
            return {
                **predictions[index], "document_id": document_id(format_history(sample.input)),
                "metadata": {
                    "question_type": sample.question_type, "question": sample.input.question,
                    "question_date": sample.input.question_date,
                },
                "reference": sample.answer, "judge_provider": provider, "autoeval_label": label,
            }

        skipped = {
            i: record(i) for i, row in enumerate(predictions) if row.get("status") == "skipped"
        }
        for i in rows.keys() - skipped.keys():
            row = rows[i]
            expected = record(i, row["judge_provider"], row["autoeval_label"])
            if row != expected:
                raise ValueError(f"{details_path}: saved judgment differs for {row['question_id']}")
        if judge_provider is not None and len(rows.keys() | skipped.keys()) < len(samples):
            resolve_credentials(judge_provider)
        if not scoring_path.exists():
            write_json(scoring_path, scoring)

        def judge_row(index):
            label = judge_answer(
                samples[index], predictions[index]["hypothesis"], provider=judge_provider,
            )
            return record(index, judge_provider or "default", label)

        score_pending(len(samples), rows, details_path, benchmark, concurrency, judge_row, skipped)
        records = [rows[i] for i in range(len(samples))]
        summary = {**config, "judge": scoring, "metrics": summarize_scores(records)}
        return write_scored_summary(directory, summary, records, summarize_method)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_judge_provider_argument(parser)
    parser.add_argument("--run-dir", required=True, type=Path,
                        help="包含 evaluation_config.json 和 predictions.jsonl 的设置目录")
    parser.add_argument("--benchmark-data", type=Path,
                        help="在另一台机器评分时指定同一份数据的本地目录")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                        help="并发裁判请求数，默认 %(default)s")
    parser.add_argument("--resume", action="store_true", help="沿用本次裁判配置和已保存的逐题判定")
    args = parser.parse_args()
    metrics = score_run(
        args.run_dir, args.resume, args.benchmark_data, args.concurrency,
        judge_provider=args.judge_provider,
    )["metrics"]
    print(f"Overall Accuracy {format_percent(metrics['score'])} | "
          f"answered {metrics['answered_samples']}/{metrics['samples']}")


if __name__ == "__main__":
    main()
