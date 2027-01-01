"""按题目与预测文本复用判定，独立计算两项探针的 Judge Accuracy。"""

import argparse
import json
import logging
from pathlib import Path

from benchmarks.answer_judge import JUDGE_MODEL, JUDGE_OPTIONS, judge_answer, judge_system_prompt
from benchmarks.chat_api import resolve_credentials
from benchmarks.io import write_json, write_jsonl
from benchmarks.judge_launch import add_judge_provider_argument
from benchmarks.judge_pool import score_pending
from benchmarks.qa_extension import read_qa_rows
from latent_working_memory.v4_1.execution import evaluation_lock

from ...evaluation.qa_sources import ScoredRun, _load_judgments, _question_key, matching_judgments
from ._common import TASK_VIEWS, protect_output, read_details, stratified_summary


def _probe_inputs(directory, summary):
    task, benchmark = summary["task"], summary["benchmark"]
    details, digest = read_details(directory, summary)
    config = {
        "task": task, "benchmark": benchmark, "views": list(TASK_VIEWS[task]),
        "model": JUDGE_MODEL, "system_prompt": judge_system_prompt(benchmark), **JUDGE_OPTIONS,
        "details_sha256": digest,
    }
    return details, config


def _scored_probe(directory, summary, details, config):
    judge = json.loads((directory / "judge_summary.json").read_text())
    if any(judge[k] != v for k, v in config.items()):
        raise ValueError(f"{directory}: incompatible Judge protocol or details_sha256")
    labels = _load_judgments(directory / "judge_details.jsonl", details, judge)
    if len(labels) != len(details):
        raise ValueError(f"{directory}: incomplete Judge results")
    return ScoredRun(directory, summary, judge, details, labels)


def _cached_runs(directories, benchmark):
    for directory in directories:
        try:
            summary = json.loads((directory / "summary.json").read_text())
            if summary.get("task") in TASK_VIEWS:
                if summary["benchmark"] != benchmark:
                    raise ValueError("incompatible benchmark")
                yield _scored_probe(directory, summary, *_probe_inputs(directory, summary))
            else:
                # QA 和 Vanilla 共用官方读取路径，包括数据指纹、预测摘要、提示词和选项校验。
                yield ScoredRun.load(directory, benchmark)
        except (OSError, KeyError, TypeError, ValueError) as error:
            logging.warning("Skipping Judge cache %s: %s", directory, error)


def _judge_item(benchmark, row, prediction):
    if benchmark == "locomo":
        return {
            "id": row["id"], "references": row["references"], "prediction": prediction,
            "metadata": {"question": row["question"], "category_name": row["group"]},
        }
    item = {
        "question_id": row["id"], "question": row["question"], "references": row["references"],
        "predicted_answer": prediction,
    }
    if benchmark == "longbench_qa":
        item["dataset"] = row["dataset"]
    return item


def score_run(run_dir, reuse_from=(), concurrency=32, judge_provider=None, force=False):
    """按唯一请求增量保存，完成后再按原题序还原各视图。"""
    if concurrency < 1:
        raise ValueError("--concurrency must be positive")
    directory = Path(run_dir).expanduser().resolve()
    summary = json.loads((directory / "summary.json").read_text())
    task = summary.get("task")
    if task not in TASK_VIEWS:
        raise ValueError(f"{directory}: expected a loop or reader probe")
    sources = [summary["source"]]
    if "exp1_dir" in summary:
        sources.append(summary["exp1_dir"])
    sources.extend(reuse_from)
    directories = list(dict.fromkeys(Path(p).expanduser().resolve() for p in sources))
    protect_output(directory, directories)
    with evaluation_lock(directory / "probe", "probe", "run"):
        details, config = _probe_inputs(directory, summary)
        benchmark, views = config["benchmark"], config["views"]
        config_path = directory / "judge_config.json"
        pending_path = directory / "judge_pending.jsonl"
        output = directory / "judge_details.jsonl"
        result_path = directory / "judge_summary.json"
        if force:
            for path in (result_path, output, pending_path, config_path):
                path.unlink(missing_ok=True)
        if result_path.exists():
            result = _scored_probe(directory, summary, details, config).judge
            print(f"[judge] {directory} complete, samples={len(details)}", flush=True)
            return result
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError("Judge protocol or details_sha256 changed, use --force")
        elif pending_path.exists():
            raise ValueError("missing judge_config.json for pending judgments")
        else:
            write_json(config_path, config)

        # 位置由已校验的 details.jsonl 和 views 唯一确定。同题同答案只占一个位置。
        keys = [_question_key(row) for row in details]
        questions = dict(zip(keys, details, strict=True))
        pairs = list(dict.fromkeys(
            (key, row[f"{view}_prediction"]) for key, row in zip(keys, details, strict=True) for view in views
        ))
        positions = {pair: i for i, pair in enumerate(pairs)}
        labels = {r["index"]: r for r in read_qa_rows(pending_path)} if pending_path.exists() else {}
        needed = {pair for i, pair in enumerate(pairs) if i not in labels}
        found, conflicts = matching_judgments(needed, _cached_runs(directories, benchmark))
        for pair in found.keys() - conflicts:
            i = positions[pair]
            labels[i] = {"index": i, **found[pair]}
        calls = len(pairs) - len(labels)
        stats = {
            "unique_pairs": len(pairs), "cache_hits": len(labels), "api_calls": calls,
            "conflicts": len(conflicts),
        }
        print(f"[judge] {directory} samples={len(details)} {stats}", flush=True)

        def request(i):
            key, prediction = pairs[i]
            item = _judge_item(benchmark, questions[key], prediction)
            label = judge_answer(benchmark, item, config["system_prompt"], provider=judge_provider)
            return {"index": i, "judge_provider": judge_provider or "default", **label}

        if calls:
            resolve_credentials(judge_provider)
            score_pending(len(pairs), labels, pending_path, benchmark, concurrency, request)
        judgments = []
        for key, row in zip(keys, details, strict=True):
            graded = {k: row[k] for k in ("index", "id", "source")}
            for view in views:
                label = labels[positions[key, row[f"{view}_prediction"]]]
                graded[f"{view}_judge_correct"] = label["correct"]
                graded[f"{view}_judge_reason"] = label["reason"]
                if "source" in label:
                    graded[f"{view}_reused_from"] = label["source"]
                else:
                    graded[f"{view}_judge_provider"] = label["judge_provider"]
            judgments.append(graded)
        rows = [row | label for row, label in zip(details, judgments, strict=True)]
        result = {
            **config, **stratified_summary(rows, task, benchmark, judge=True),
            "judge_cache": stats, "judge_requests": calls, "reuse_from": list(map(str, directories)),
        }
        write_jsonl(output, judgments)
        write_json(result_path, result)
        pending_path.unlink(missing_ok=True)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reuse-judge-from", type=Path, nargs="+", action="extend", default=[])
    parser.add_argument("--concurrency", type=int, default=32, help="并发裁判请求数，默认 %(default)s")
    parser.add_argument("--force", action="store_true", help="重做本目录的判定，仍允许复用外部判定")
    add_judge_provider_argument(parser)
    args = parser.parse_args(argv)
    score_run(args.run_dir, args.reuse_judge_from, args.concurrency, args.judge_provider, args.force)
    return args.run_dir / "judge_summary.json"


if __name__ == "__main__":
    main()
