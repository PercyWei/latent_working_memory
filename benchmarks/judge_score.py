"""为已完成的 LoCoMo、QASPER、MuSiQue-Ans、LongBench-QA 或 BABILong 运行补评 Judge Accuracy。"""

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.answer_judge import JUDGE_MODEL, JUDGE_OPTIONS, judge_answer, judge_system_prompt
from benchmarks.babilong.evaluate import summarize_scores as summarize_babilong
from benchmarks.chat_api import resolve_credentials
from benchmarks.documents import coverage, format_percent, mean_score
from benchmarks.io import run_lock, write_json
from benchmarks.judge_launch import add_judge_provider_argument
from benchmarks.judge_pool import DEFAULT_CONCURRENCY, load_judgments, score_pending
from benchmarks.qasper.evaluate import answerability_groups


GROUP_FIELDS = {
    "locomo": "category", "qasper": "answer_type", "musique": "hops", "longbench_qa": "dataset",
}


def score_run(run_dir, resume=False, concurrency=DEFAULT_CONCURRENCY, judge_provider=None):
    """使用现有逐题产物评分，保留原有官方评分文件。"""
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    directory = Path(run_dir).expanduser().resolve()
    with run_lock(directory):
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        benchmark = summary["benchmark"]
        if benchmark not in GROUP_FIELDS and benchmark != "babilong":
            raise ValueError(f"Judge Accuracy is not supported for {benchmark}")
        metrics = summary["metrics"]
        expected_metric = {"locomo": "f1", "babilong": "accuracy"}.get(benchmark, "answer_f1")
        if metrics["metric"] != expected_metric:
            raise ValueError(f"{directory}: expected completed lexical scores")

        content = (directory / "details.jsonl").read_bytes()
        details = [json.loads(line) for line in content.splitlines()]
        id_field = "id" if benchmark == "locomo" else "question_id"
        question_ids = [row[id_field] for row in details]
        total = len(details)
        if not total or total != metrics["samples"] or total != summary["data"]["samples"]:
            raise ValueError(f"{directory}: details do not cover the evaluated question set")
        if any(not isinstance(qid, str) or not qid.strip() for qid in question_ids) or len(set(question_ids)) != total:
            raise ValueError(f"{directory}: details contain invalid or duplicate question IDs")

        if benchmark == "babilong":
            cells = {(group["task"], group["length"]) for group in metrics["groups"]}
            missing_group = any((row["task"], row["length"]) not in cells for row in details)
        else:
            group_field = GROUP_FIELDS[benchmark]
            groups = {group[group_field]: [] for group in metrics["groups"]}
            group_values = [
                (row["metadata"] if benchmark == "locomo" else row)[group_field] for row in details
            ]
            missing_group = any(group not in groups for group in group_values)
        if missing_group:
            raise ValueError(f"{directory}: details contain a group missing from summary.json")

        system_prompt = judge_system_prompt(benchmark)
        config = {
            "benchmark": benchmark, "model": JUDGE_MODEL, **JUDGE_OPTIONS, "system_prompt": system_prompt,
            "data_fingerprint": summary["data"]["fingerprint"],
            "details_sha256": hashlib.sha256(content).hexdigest(),
        }
        config_path = directory / "judge_config.json"
        details_path = directory / "judge_details.jsonl"
        summary_path = directory / "judge_summary.json"
        rows = {}
        if config_path.exists():
            if not resume:
                raise FileExistsError(f"judge scoring already started in {directory}; use --resume")
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("saved judge settings, evaluated data or details differ")
            rows = load_judgments(details_path, question_ids)
        elif details_path.exists() or summary_path.exists():
            raise FileNotFoundError(f"existing judge results require {config_path}")

        skipped = {
            i: {
                "question_id": question_ids[i], "status": "skipped",
                "skip_reason": row["skip_reason"], "correct": None,
            }
            for i, row in enumerate(details) if row.get("status") == "skipped"
        }
        if judge_provider is not None and len(rows.keys() | skipped.keys()) < total:
            resolve_credentials(judge_provider)
        if not config_path.exists():
            write_json(config_path, config)

        def judge_row(index):
            judgment = judge_answer(benchmark, details[index], system_prompt, provider=judge_provider)
            return {
                "question_id": question_ids[index], "judge_provider": judge_provider or "default",
                **judgment,
            }

        score_pending(total, rows, details_path, benchmark, concurrency, judge_row, skipped)
        scored_rows = [{**row, "score": rows[i]["correct"]} for i, row in enumerate(details)]
        if benchmark == "babilong":
            scores = summarize_babilong(
                scored_rows, tasks=summary["tasks"], lengths=summary["lengths"]
            )
            scores["metric"] = "judge_accuracy"
            del scores["missing_predictions"]
        else:
            for row, group in zip(scored_rows, group_values, strict=True):
                groups[group].append(row)
            group_rows = [
                {group_field: group, **coverage(values), "score": mean_score(values)}
                for group, values in groups.items()
            ]
            micro_score = mean_score(scored_rows)
            scores = {
                "metric": "judge_accuracy", "score": micro_score,
                **coverage(scored_rows), "groups": group_rows,
            }
            if benchmark == "qasper":
                scores["by_answerability"] = answerability_groups(scored_rows)
            elif benchmark == "longbench_qa":
                covered = [group for group in group_rows if group["answered_samples"]]
                scores.update(score=mean_score(covered), micro_score=micro_score,
                              aggregation="macro_by_dataset")
        result = {**config, "metrics": scores}
        write_json(summary_path, result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_judge_provider_argument(parser)
    parser.add_argument("--run-dir", required=True, type=Path,
                        help="包含 summary.json 和 details.jsonl 的结果目录")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                        help="并发裁判请求数，默认 %(default)s")
    parser.add_argument("--resume", action="store_true", help="沿用本次裁判配置，只补评缺少判定的题目")
    args = parser.parse_args(argv)
    scores = score_run(args.run_dir, args.resume, args.concurrency, judge_provider=args.judge_provider)["metrics"]
    print(f"Judge Accuracy {format_percent(scores['score'])} "
          f"({scores['answered_samples']}/{scores['samples']} answered)", flush=True)


if __name__ == "__main__":
    main()
