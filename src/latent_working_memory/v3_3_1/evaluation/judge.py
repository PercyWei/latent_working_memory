"""为已完成的 QA 评估计算 Judge Accuracy。"""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

from benchmarks.answer_judge import JUDGE_MODEL, JUDGE_OPTIONS, judge_answer, judge_system_prompt
from benchmarks.chat_api import resolve_credentials
from benchmarks.judge_launch import add_judge_provider_argument
from benchmarks.judge_pool import DEFAULT_CONCURRENCY, score_pending
from latent_working_memory.v3_1_1.io import write_json
from latent_working_memory.v4_1.execution import evaluation_lock

from ..scoring import summarize_qa_groups
from .halting_grid import print_grid, round_views, summarize_grid


VIEW_ORDER = ("zero_expand", "gold_expand", "adaptive_expand")


def _question_views(config, detail):
    if config["task"] == "qa_halting_grid":
        return round_views(len(detail["expansions"]) + 1)
    if "evidence_sets" in detail and not detail["evidence_sets"]:
        return [view for view in config["views"] if view != "gold_expand"]
    return config["views"]


def _load_judgments(path, details, config):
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
            for view in _question_views(config, details[index]):
                reason = row.get(f"{view}_judge_reason")
                if type(row.get(f"{view}_judge_correct")) is not bool or not isinstance(reason, str) or not reason.strip():
                    raise ValueError(f"{path}:{line_number}: invalid judgment for {view}")
            rows[index] = row
            previous_index = index
    return rows


def _question_key(detail):
    return detail["source"], detail["id"], detail["question"], tuple(detail["references"])


def _cached_judgments(directories, config):
    """仅复用评分协议、题目、参考答案和预测文本完全一致的裁判结果。"""
    cached = {}
    for directory in directories:
        previous = json.loads((directory / "judge_summary.json").read_text(encoding="utf-8"))
        if any(previous[key] != config[key] for key in ("benchmark", "model", "system_prompt", *JUDGE_OPTIONS)):
            raise ValueError(f"{directory}: incompatible Judge settings")
        content = (directory / "details.jsonl").read_bytes()
        if hashlib.sha256(content).hexdigest() != previous["details_sha256"]:
            raise ValueError(f"{directory}: Judge inputs have changed")
        details = [json.loads(line) for line in content.splitlines()]
        rows = _load_judgments(directory / "judge_details.jsonl", details, previous)
        if len(rows) != len(details):
            raise ValueError(f"{directory}: incomplete Judge results")
        for index, row in rows.items():
            detail = details[index]
            judgments = cached.setdefault(_question_key(detail), {})
            for view in _question_views(previous, detail):
                judgments.setdefault(detail[f"{view}_prediction"], {
                    "correct": row[f"{view}_judge_correct"], "reason": row[f"{view}_judge_reason"],
                })
    return cached


def _summarize(rows, views, compare_halting):
    summary = {"samples": len(rows)}
    for view in views:
        key = f"{view}_judge_correct"
        scores = [row[key] for row in rows if key in row]
        summary[f"{view}_judge_acc"] = sum(scores) / len(scores) if scores else None
        if view == "gold_expand" and "group" in rows[0]:
            summary["gold_expand_samples"] = len(scores)
    if compare_halting:
        for view in views:
            if view == "adaptive_expand":
                continue
            key = f"{view}_judge_correct"
            changes = [row[key] - row["adaptive_expand_judge_correct"] for row in rows]
            summary[f"{view}_judge_gains"] = changes.count(1)
            summary[f"{view}_judge_losses"] = changes.count(-1)
    return summary


def _print_halting_comparison(qa, judge, views):
    print(f"[qa-halting] {judge['samples']} questions, gains/losses vs adaptive_expand")
    for view in views:
        changes = ""
        if view != "adaptive_expand":
            changes = f" (+{judge[f'{view}_judge_gains']}/-{judge[f'{view}_judge_losses']})"
        coverage = qa[f"{view}_all_evidence_recall"]
        print(
            f"{view:16} Judge={judge[f'{view}_judge_acc']:.2%}{changes} "
            f"EM={qa[f'{view}_em']:.2%} F1={qa[f'{view}_f1']:.2%} "
            f"rounds={qa[f'{view}_avg_rounds']:.2f} ECR={qa[f'{view}_ecr']:.2f}"
            + (f" all_evidence={coverage:.2%}" if coverage is not None else ""),
            flush=True,
        )


def score_qa_run(
    run_dir, *, resume=False, overwrite=False, concurrency=DEFAULT_CONCURRENCY, reuse_from=(), judge_provider=None,
) -> dict:
    """使用已保存的 QA 预测评分，支持补评中断的裁判任务。"""
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if resume and overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")

    if judge_provider is not None:
        resolve_credentials(judge_provider)
    directory = Path(run_dir).expanduser().resolve()
    with evaluation_lock(directory.parent, directory.name, "judge"):
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        if summary.get("task") not in ("qa", "qa_halting", "qa_halting_grid"):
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

        compare_halting = summary["task"] == "qa_halting"
        grid = summary["task"] == "qa_halting_grid"
        if grid:
            views = round_views(summary["config"]["expansion"]["max_rounds"])
        elif compare_halting:
            views = tuple(summary["inputs"]["ignore_halt_rounds"])
        elif any("adaptive_expand_prediction" in row for row in details):
            views = VIEW_ORDER
        elif any("gold_expand_prediction" in row for row in details):
            views = VIEW_ORDER[:2]
        else:
            views = VIEW_ORDER[:1]
        benchmark = summary.get("benchmark", "musique")
        system_prompt = judge_system_prompt(benchmark)
        config = {
            "task": summary["task"], "benchmark": benchmark, "views": list(views),
            "model": JUDGE_MODEL, **JUDGE_OPTIONS, "system_prompt": system_prompt,
            "details_sha256": details_sha256,
        }
        for row in details:
            for view in _question_views(config, row):
                if f"{view}_prediction" not in row:
                    raise ValueError(f"{directory}: details lack {view}_prediction for one or more questions")
        sources = [Path(path).expanduser().resolve() for path in reuse_from]
        if sources:
            if not grid:
                raise ValueError("--reuse-judge-from requires a halting grid evaluation")
            if directory in sources:
                raise ValueError("use --resume to continue scoring the same directory")
            config["reuse_from"] = list(map(str, sources))
        cached = _cached_judgments(sources, config)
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
            rows = _load_judgments(details_path, details, config)
        else:
            if details_path.exists() or summary_path.exists():
                raise FileNotFoundError(f"existing judge results require {config_path}")
            write_json(config_path, config)

        def judge_row(index):
            detail = details[index]
            row = {key: detail[key] for key in ("index", "id", "source")}
            judgments = cached.get(_question_key(detail), {}).copy() if cached else {}
            previous_count = len(judgments)
            for view in _question_views(config, detail):
                prediction = detail[f"{view}_prediction"]
                if prediction not in judgments:
                    if benchmark == "locomo":
                        item = {
                            "id": detail["id"], "references": detail["references"], "prediction": prediction,
                            "metadata": {"question": detail["question"], "category_name": detail["group"]},
                        }
                    else:
                        item = {
                            "question_id": detail["id"], "question": detail["question"],
                            "references": detail["references"], "predicted_answer": prediction,
                        }
                    judgments[prediction] = judge_answer(benchmark, item, system_prompt, provider=judge_provider)
                    row["judge_provider"] = judge_provider or "default"
                judgment = judgments[prediction]
                row[f"{view}_judge_correct"] = judgment["correct"]
                row[f"{view}_judge_reason"] = judgment["reason"]
            if grid:
                row["judge_requests"] = len(judgments) - previous_count
            return row

        score_pending(total, rows, details_path, f"v3_3_1:{directory.name}", concurrency, judge_row)
        if grid:
            result = {**config, **summarize_grid(details, summary, rows)}
            result["judge_requests"] = sum(row["judge_requests"] for row in rows.values())
            print(f"[qa-halting-grid] judge_requests={result['judge_requests']}")
            print_grid(result["overall"])
        else:
            summarize = partial(_summarize, views=views, compare_halting=compare_halting)
            graded = [{**detail, **rows[i]} for i, detail in enumerate(details)]
            result = {**config, **summarize_qa_groups(graded, summarize)}
        write_json(summary_path, result)
        if compare_halting:
            _print_halting_comparison(summary["overall"], result["overall"], views)
        return result


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_judge_provider_argument(parser)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--reuse-judge-from", type=Path, nargs="+", default=(), help="联合诊断可复用的已评分 QA 目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")

    directory = args.run_dir.expanduser().resolve()
    summary = score_qa_run(
        directory, resume=args.resume, overwrite=args.overwrite, concurrency=args.concurrency,
        reuse_from=args.reuse_judge_from, judge_provider=args.judge_provider,
    )
    if summary["task"] == "qa":
        overall = summary["overall"]
        for view in summary["views"]:
            score = overall[f"{view}_judge_acc"]
            if score is not None:
                count = overall.get(f"{view}_samples", overall["samples"])
                print(f"{view} Judge Accuracy {score:.2%} ({count} questions)", flush=True)
    return directory / "judge_summary.json"


if __name__ == "__main__":
    main()
