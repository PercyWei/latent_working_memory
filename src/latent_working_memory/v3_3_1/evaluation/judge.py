"""为已完成的 QA 评估计算 Judge Accuracy。"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from benchmarks.answer_judge import JUDGE_MODEL, JUDGE_OPTIONS, judge_answer, judge_system_prompt
from benchmarks.judge_pool import DEFAULT_CONCURRENCY, score_pending
from latent_working_memory.v3_1_1.io import write_json
from latent_working_memory.v4_1.execution import evaluation_lock


VIEW_ORDER = ("zero_expand", "gold_expand")
JUDGE_BENCHMARK = "musique"


def _load_judgments(path, details, views):
    rows = {}
    if not path.exists():
        return rows
    previous_index = -1
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            index = row.get("index")
            if type(index) is not int or not previous_index < index < len(details):
                raise ValueError(f"{path}:{line_number}: invalid or out-of-order index")
            if any(row.get(key) != details[index][key] for key in ("id", "source")):
                raise ValueError(f"{path}:{line_number}: judgment does not match the evaluated question")
            for view in views:
                reason = row.get(f"{view}_judge_reason")
                if type(row.get(f"{view}_judge_correct")) is not bool or not isinstance(reason, str) or not reason.strip():
                    raise ValueError(f"{path}:{line_number}: invalid judgment for {view}")
            rows[index] = row
            previous_index = index
    return rows


def _summarize(rows, views):
    return {
        "samples": len(rows),
        **{f"{view}_judge_acc": sum(row[f"{view}_judge_correct"] for row in rows) / len(rows) for view in views},
    }


def score_qa_run(run_dir, *, resume=False, overwrite=False, concurrency=DEFAULT_CONCURRENCY) -> dict:
    """使用已保存的 QA 预测评分，支持补评中断的裁判任务。"""
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if resume and overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")

    directory = Path(run_dir).expanduser().resolve()
    with evaluation_lock(directory.parent, directory.name, "judge"):
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        if summary.get("task") != "qa":
            raise ValueError(f"{directory}: expected a QA evaluation summary")
        content = (directory / "details.jsonl").read_bytes()
        details_sha256 = hashlib.sha256(content).hexdigest()
        details = [json.loads(line) for line in content.splitlines()]
        total = len(details)
        if not total or total != summary["overall"]["samples"]:
            raise ValueError(f"{directory}: details do not cover the evaluated question set")
        if any(type(row.get("index")) is not int or row["index"] != index for index, row in enumerate(details)):
            raise ValueError(f"{directory}: details must contain consecutive indices starting at zero")
        if len({(row["source"], row["id"]) for row in details}) != total:
            raise ValueError(f"{directory}: details contain duplicate (source, id) pairs")

        views = VIEW_ORDER if any("gold_expand_prediction" in row for row in details) else VIEW_ORDER[:1]
        for view in views:
            if any(f"{view}_prediction" not in row for row in details):
                raise ValueError(f"{directory}: details lack {view}_prediction for one or more questions")
        system_prompt = judge_system_prompt(JUDGE_BENCHMARK)
        config = {
            "task": "qa", "benchmark": JUDGE_BENCHMARK, "views": list(views),
            "model": JUDGE_MODEL, **JUDGE_OPTIONS, "system_prompt": system_prompt,
            "details_sha256": details_sha256,
        }
        config_path = directory / "judge_config.json"
        details_path = directory / "judge_details.jsonl"
        summary_path = directory / "judge_summary.json"
        if overwrite:
            for path in (config_path, details_path, summary_path):
                path.unlink(missing_ok=True)
        rows = {}
        if config_path.exists():
            if not resume:
                raise FileExistsError(f"judge scoring already started in {directory}; use --resume or --overwrite")
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("saved judge settings or details_sha256 differ")
            rows = _load_judgments(details_path, details, views)
        else:
            if details_path.exists() or summary_path.exists():
                raise FileNotFoundError(f"existing judge results require {config_path}")
            write_json(config_path, config)

        def judge_row(index):
            detail = details[index]
            row = {key: detail[key] for key in ("index", "id", "source")}
            judgments = {}
            for view in views:
                prediction = detail[f"{view}_prediction"]
                if prediction not in judgments:
                    judgments[prediction] = judge_answer(JUDGE_BENCHMARK, {
                        "question_id": detail["id"], "question": detail["question"],
                        "references": detail["references"], "predicted_answer": prediction,
                    }, system_prompt)
                judgment = judgments[prediction]
                row[f"{view}_judge_correct"] = judgment["correct"]
                row[f"{view}_judge_reason"] = judgment["reason"]
            return row

        score_pending(total, rows, details_path, f"v3_3_1:{directory.name}", concurrency, judge_row)
        by_source = defaultdict(list)
        by_hops = defaultdict(list)
        for row in rows.values():
            by_source[row["source"]].append(row)
            if match := re.match(r"^([234])hop", row["id"]):
                by_hops[match[1]].append(row)
        result = {
            **config, "overall": _summarize(rows.values(), views),
            "by_source": {source: _summarize(group, views) for source, group in sorted(by_source.items())},
        }
        if sum(map(len, by_hops.values())) == total:
            result["by_hops"] = {hops: _summarize(group, views) for hops, group in sorted(by_hops.items())}
        write_json(summary_path, result)
        return result


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")

    directory = args.run_dir.expanduser().resolve()
    summary = score_qa_run(directory, resume=args.resume, overwrite=args.overwrite, concurrency=args.concurrency)
    overall = summary["overall"]
    for view in summary["views"]:
        print(f"{view} Judge Accuracy {overall[f'{view}_judge_acc']:.2%} ({overall['samples']} questions)", flush=True)
    return directory / "judge_summary.json"


if __name__ == "__main__":
    main()
