"""为已完成的 QA 评估计算 Judge Accuracy。"""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

from benchmarks.answer_judge import JUDGE_MODEL, JUDGE_OPTIONS, judge_answer, judge_system_prompt
from benchmarks.chat_api import resolve_credentials
from benchmarks.io import write_jsonl
from benchmarks.judge_launch import add_judge_provider_argument
from benchmarks.judge_pool import DEFAULT_CONCURRENCY, score_pending
from latent_working_memory.v3_1_1.io import write_json
from latent_working_memory.v4_1.execution import evaluation_lock

from ..scoring import (
    ANSWER_VIEWS, AUTO_P1_VIEWS, PREFILL_VIEWS, ROUTER_CAP_VIEWS, SINK_PREFILL_VIEWS,
    summarize_answer_ablation, summarize_auto_p1, summarize_block_prefill, summarize_qa_groups,
    summarize_router_cap, summarize_sink_prefill,
)
from .dat_scoring import summarize_dat
from .halting_grid import print_grid, round_views, summarize_grid
from .qa_sources import (
    FIXED_VIEWS, ScoredRun, _load_judgments, _question_key, _question_views, attach_answer_judgments,
    dat_views, matching_judgments,
)


VIEW_ORDER = ("zero_expand", "gold_expand", "adaptive_expand")
_ABLATIONS = {
    "qa_block_prefill": (PREFILL_VIEWS, summarize_block_prefill, "block-prefill", "by_evidence_blocks"),
    "qa_sink_prefill": (SINK_PREFILL_VIEWS, summarize_sink_prefill, "sink-prefill", "by_evidence_blocks"),
    "qa_auto_p1": (AUTO_P1_VIEWS, summarize_auto_p1, "auto-p1", "by_extra_bucket"),
    "qa_router_cap": (ROUTER_CAP_VIEWS, summarize_router_cap, "router-cap", None),
    "qa_answer_ablation": (ANSWER_VIEWS, summarize_answer_ablation, "answer-ablation", "by_expansion"),
}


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


def _equal_ecr_comparison(summary, graded, overall):
    matched = {
        "judge_acc": overall["adaptive_expand_judge_acc"],
        **{k.removeprefix("adaptive_expand_"): v for k, v in summary["overall"].items()
           if k.startswith("adaptive_expand_")},
    }
    baselines = summary["baselines"]
    source, reference = ("stage_c1", "matched_c1") if "stage_c1" in baselines else ("stage_b", "matched_b")
    scores = {
        "full_context": baselines["full_context"], source: baselines[source],
        reference: matched, "stage_c": baselines["stage_c"],
    }
    changes = {}
    for stage in (source, "stage_c"):
        delta = [row[f"{stage}_correct"] - row["adaptive_expand_judge_correct"] for row in graded]
        changes[stage] = {"gains": delta.count(1), "losses": delta.count(-1), "delta": sum(delta) / len(delta)}
        if source == "stage_c1":
            f1 = [row[f"{stage}_f1"] - row["adaptive_expand_f1"] for row in graded]
            changes[stage].update(
                f1_delta=sum(f1) / len(f1), f1_gains=sum(x > 0 for x in f1), f1_losses=sum(x < 0 for x in f1),
            )
    print("method          Judge      F1    ECR   rounds  all evidence   M9 halt R0–R3   end R4")
    for name, row in scores.items():
        stats = row.get("by_round", [])
        rates = " ".join("-" if r["halt_rate"] is None else f"{r['halt_rate']:.1%}"
                         for r in stats[:-1])
        rounds = f"{row['avg_rounds']:.2f}" if "avg_rounds" in row else "-"
        coverage = row.get("all_evidence_recall")
        recall = "-" if coverage is None else f"{coverage:.2%}"
        end = f"{stats[-1]['stop_fraction']:.1%}" if stats else "-"
        print(f"{name:14} {row['judge_acc']:7.2%} {row['f1']:7.2%} {row['ecr']:6.3f} "
              f"{rounds:>7} {recall:>10}      {rates or '-':22} {end:>6}")
    for stage, change in changes.items():
        print(f"{stage} vs {reference} Judge {change['delta']:+.2%} (+{change['gains']}/-{change['losses']})")
    return {"scores": scores, f"vs_{reference}": changes}


def score_qa_run(
    run_dir, *, resume=False, overwrite=False, concurrency=DEFAULT_CONCURRENCY, reuse_from=(), judge_provider=None,
) -> dict:
    """使用已保存的 QA 预测评分，支持补评中断的裁判任务。"""
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if resume and overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")

    directory = Path(run_dir).expanduser().resolve()
    with evaluation_lock(directory.parent, directory.name, "judge"):
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        task = summary.get("task")
        dat = task == "qa_dat"
        ablation = _ABLATIONS.get(task)
        if not (ablation or dat) and task not in ("qa", "qa_halting", "qa_halting_grid", "qa_equal_ecr"):
            raise ValueError(f"{directory}: expected a QA evaluation summary")
        matched = task == "qa_equal_ecr"
        if not (matched or ablation or dat) and judge_provider is not None:
            resolve_credentials(judge_provider)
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

        compare_halting = task == "qa_halting"
        grid = task == "qa_halting_grid"
        if dat:
            views = dat_views(summary["conditions"])
            if views != summary["views"]:
                raise ValueError(f"{directory}: DAT conditions and views differ")
        elif ablation:
            views, summarize, tag, group_key = ablation
        elif matched:
            views = ("adaptive_expand",)
        elif grid:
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
            "task": task, "benchmark": benchmark, "views": list(views),
            "model": JUDGE_MODEL, **JUDGE_OPTIONS, "system_prompt": system_prompt,
            "details_sha256": details_sha256,
        }
        if matched or ablation or dat:
            if summary["judge_protocol"] != {k: config[k] for k in ("model", "system_prompt", *JUDGE_OPTIONS)}:
                raise ValueError("Judge settings changed since replay")
        for row in details:
            if dat and not ({"zero_expand", "replay"} <= row["expanded"].keys() <= set(summary["conditions"])
                            and ("gold_expand" in row["expanded"]) == bool(row["evidence_chunks"])):
                raise ValueError(f"{directory}: invalid DAT conditions for {row['id']}")
            if ablation and not all(v in row["cached_judgments"] for v in FIXED_VIEWS[views]):
                raise ValueError(f"{directory}: missing saved reference judgments for {FIXED_VIEWS[views]}")
            for view in _question_views(config, row):
                if f"{view}_prediction" not in row:
                    raise ValueError(f"{directory}: details lack {view}_prediction for one or more questions")
        sources = [Path(path).expanduser().resolve() for path in reuse_from]
        if sources:
            if not (grid or ablation or dat or task == "qa"):
                raise ValueError("--reuse-judge-from requires QA, DAT, a halting grid or a paired ablation")
            if directory in sources:
                raise ValueError("use --resume to continue scoring the same directory")
            config["reuse_from"] = list(map(str, sources))
        cached = _cached_judgments(sources, config) if grid else {}
        reuse_qa = dat or (bool(sources) and task == "qa")
        if reuse_qa:
            pending = set()
            for row in details:
                key = _question_key(row)
                pending.update((key, row[f"{v}_prediction"]) for v in _question_views(config, row))
            found, conflicts = matching_judgments(pending, (ScoredRun.load(d, benchmark) for d in sources))
            for (key, prediction), judgment in found.items():
                if (key, prediction) not in conflicts:
                    cached.setdefault(key, {})[prediction] = judgment
            judge_cache = {"reused": len(found) - len(conflicts), "conflicts": len(conflicts),
                           "requests": len(pending) - len(found) + len(conflicts)}
            print(f"[qa] Judge {judge_cache}", flush=True)
        if ablation:
            judge_cache = summary["judge_cache"]
            if sources:
                judge_cache = attach_answer_judgments(details, (ScoredRun.load(d, benchmark) for d in sources), views)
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

        if matched:
            for index, detail in enumerate(details):
                judgment = detail.get("cached_judge")
                if judgment is not None and index not in rows:
                    rows[index] = {
                        **{k: detail[k] for k in ("index", "id", "source")},
                        "adaptive_expand_judge_correct": judgment["correct"],
                        "adaptive_expand_judge_reason": judgment["reason"],
                        "reused_from": judgment["source"],
                    }

        def judge_row(index):
            detail = details[index]
            row = {key: detail[key] for key in ("index", "id", "source")}
            judgments = cached.get(_question_key(detail), {}).copy() if cached else {}
            previous_count = len(judgments)
            for view in _question_views(config, detail):
                if ablation and view in detail["cached_judgments"]:
                    saved = detail["cached_judgments"][view]
                    row[f"{view}_judge_correct"] = saved["correct"]
                    row[f"{view}_judge_reason"] = saved["reason"]
                    row[f"{view}_reused_from"] = saved["source"]
                    continue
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
                if reuse_qa and "source" in judgment:
                    row[f"{view}_reused_from"] = judgment["source"]
                row[f"{view}_judge_correct"] = judgment["correct"]
                row[f"{view}_judge_reason"] = judgment["reason"]
            if grid or ablation or reuse_qa:
                row["judge_requests"] = len(judgments) - previous_count
            return row

        if ablation or reuse_qa:
            for index, detail in enumerate(details):
                if index in rows:
                    continue
                if ablation:
                    ready = all(v in detail["cached_judgments"] for v in views)
                else:
                    known = cached.get(_question_key(detail), {})
                    ready = all(detail[f"{v}_prediction"] in known for v in _question_views(config, detail))
                if ready:
                    rows[index] = judge_row(index)
        if matched or ablation or reuse_qa:
            write_jsonl(details_path, (rows[i] for i in sorted(rows)))
            if len(rows) < total and judge_provider is not None:
                resolve_credentials(judge_provider)

        score_pending(total, rows, details_path, f"v3_3_1:{directory.name}", concurrency, judge_row)
        if ablation:
            graded = [{**detail, **rows[i]} for i, detail in enumerate(details)]
            result = {**config, **summarize(graded, judged=True)}
            result["judge_cache"] = judge_cache
            result["judge_requests"] = sum(row["judge_requests"] for row in rows.values())
            groups = result[group_key] if group_key else {}
            for label, stats in (("overall", result["overall"]), *groups.items()):
                print(f"[{tag}] {label} n={stats['samples']} Judge "
                      + " ".join(f"{v}={stats['scores'][v]['judge_acc']:.2%}" for v in views), flush=True)
        elif grid:
            result = {**config, **summarize_grid(details, summary, rows)}
            result["judge_requests"] = sum(row["judge_requests"] for row in rows.values())
            print(f"[qa-halting-grid] judge_requests={result['judge_requests']}")
            print_grid(result["overall"])
        else:
            graded = [{**detail, **rows[i]} for i, detail in enumerate(details)]
            if dat:
                result = {**config, **summarize_dat(graded, summary["conditions"], judged=True)}
                for condition, stats in result["overall"]["conditions"].items():
                    if stats["samples"]:
                        print(f"[qa-dat] {condition} n={stats['samples']} Judge " + " ".join(
                            f"{s}={score['judge_acc']:.2%}" for s, score in stats["scores"].items()
                        ), flush=True)
            else:
                summarize = partial(_summarize, views=views, compare_halting=compare_halting)
                result = {**config, **summarize_qa_groups(graded, summarize)}
            if reuse_qa:
                result["judge_cache"] = judge_cache
                result["judge_requests"] = sum(row["judge_requests"] for row in rows.values())
            if matched:
                result["judge_cache"] = summary["judge_cache"]
                result["comparison"] = _equal_ecr_comparison(summary, graded, result["overall"])
        write_json(summary_path, result)
        if compare_halting:
            _print_halting_comparison(summary["overall"], result["overall"], views)
        return result


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_judge_provider_argument(parser)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--reuse-judge-from", type=Path, nargs="+", default=(), help="独立 QA、DAT、停机联合诊断、作答或预填对照可复用的已评分目录")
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
