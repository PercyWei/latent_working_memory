"""对 P0 阅读器和预算扫描的所有视图按题目与预测去重，复用同协议的 Judge 判定。"""

import argparse
import json
import logging
from pathlib import Path
import time

from benchmarks.answer_judge import JUDGE_MODEL, JUDGE_OPTIONS, judge_answer, judge_system_prompt
from benchmarks.chat_api import resolve_credentials
from benchmarks.io import write_json, write_jsonl
from benchmarks.judge_launch import add_judge_provider_argument
from benchmarks.judge_pool import score_pending
from benchmarks.qa_extension import read_qa_rows
from latent_working_memory.v4_1.execution import evaluation_lock

from ...evaluation.qa_sources import ScoredRun, _question_key, matching_judgments
from ..loop_and_reader_probe._common import TASK_VIEWS, protect_output, read_details
from ..loop_and_reader_probe.judge import _judge_item, _scored_probe
from . import PROBE_ROOT, TASKS, diagnostic_summary


def _probe_inputs(directory, summary):
    details, digest = read_details(directory, summary)
    benchmark = summary["benchmark"]
    return details, {
        "task": summary["task"], "benchmark": benchmark, "details_sha256": digest,
        "model": JUDGE_MODEL, "system_prompt": judge_system_prompt(benchmark), **JUDGE_OPTIONS,
    }


def _cached_runs(directories, benchmark):
    for directory in directories:
        try:
            summary = json.loads((directory / "summary.json").read_text())
            task = summary.get("task")
            if task in TASK_VIEWS or task in TASKS:
                if summary["benchmark"] != benchmark:
                    raise ValueError("incompatible benchmark")
                # 每个缓存的视图均由它自己的 judge_summary.json 指定。
                run = _scored_probe(directory, summary, *_probe_inputs(directory, summary))
                if any(f"{v}_prediction" not in row for row in run.details for v in run.judge["views"]):
                    raise ValueError("missing prediction for cached Judge view")
                yield run
            else:
                yield ScoredRun.load(directory, benchmark)
        except (OSError, KeyError, TypeError, ValueError) as error:
            logging.warning("Skipping Judge cache %s: %s", directory, error)


def score_run(run_dir, reuse_from=(), concurrency=32, judge_provider=None, force=False):
    started = time.monotonic()
    if concurrency < 1:
        raise ValueError("--concurrency must be positive")
    directory = Path(run_dir).expanduser().resolve()
    protect_output(directory, [PROBE_ROOT])
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("task") not in TASKS:
        raise ValueError(f"{directory}: expected a P0 reader or budget probe")
    sources = [summary["source"], *reuse_from]
    directories = list(dict.fromkeys(Path(p).expanduser().resolve() for p in sources))
    protect_output(directory, directories)
    benchmark, views = summary["benchmark"], summary["views"]
    if not views or len(set(views)) != len(views):
        raise ValueError("expected distinct, non-empty views")
    with evaluation_lock(directory / "probe", "probe", "run"):
        details, config = _probe_inputs(directory, summary)
        config["views"] = views
        config_path = directory / "judge_config.json"
        pending_path = directory / "judge_pending.jsonl"
        output = directory / "judge_details.jsonl"
        result_path = directory / "judge_summary.json"
        if force:
            for path in (result_path, output, pending_path, config_path):
                path.unlink(missing_ok=True)
        prefix = f"[judge] {benchmark} {directory} samples={len(details)}"
        if result_path.exists():
            result = _scored_probe(directory, summary, details, config).judge
            print(f"{prefix} complete elapsed={time.monotonic()-started:.1f}s", flush=True)
            return result
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError("Judge protocol, views or details_sha256 changed, use --force")
        elif pending_path.exists():
            raise ValueError("missing judge_config.json for pending judgments")
        else:
            write_json(config_path, config)

        # 已校验的文件摘要和视图顺序固定每个唯一请求的位置，续跑时只补缺失项。
        keys = [_question_key(row) for row in details]
        questions = dict(zip(keys, details, strict=True))
        pairs = list(dict.fromkeys(
            (key, row[f"{v}_prediction"])
            for key, row in zip(keys, details, strict=True) for v in views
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
        print(f"{prefix} {stats}", flush=True)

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
            **config, **diagnostic_summary(rows, views, benchmark, judge=True),
            "judge_cache": stats, "judge_requests": calls, "reuse_from": list(map(str, directories)),
        }
        write_jsonl(output, judgments)
        write_json(result_path, result)
        pending_path.unlink(missing_ok=True)
        print(f"[judge] {result_path} elapsed={time.monotonic()-started:.1f}s", flush=True)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reuse-judge-from", type=Path, nargs="+", action="extend", default=[])
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--force", action="store_true", help="重做本目录的判定，仍允许复用外部判定")
    add_judge_provider_argument(parser)
    args = parser.parse_args(argv)
    score_run(args.run_dir, args.reuse_judge_from, args.concurrency, args.judge_provider, args.force)
    return args.run_dir / "judge_summary.json"


if __name__ == "__main__":
    main()
