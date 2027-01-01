"""P0 诊断共用的逐题重放、断点和动态视图统计。"""

import os
from pathlib import Path
import sys
import time
import traceback

import torch
import torch.distributed as dist

from benchmarks.io import write_json, write_jsonl
from latent_working_memory.v4_1.execution import evaluation_lock

from ...evaluation._common import mean, run_on_devices
from ...evaluation.diagnostics.qa_replay import collect_replay, publish_replay
from ...evaluation.qa_metrics import macro_qa_summary
from ...scoring import summarize_qa_groups
from ..loop_and_reader_probe._common import (
    EVIDENCE_METRICS, load_source, protect_output, question_row,
)


P0_ROOT = Path("artifacts/v3-3-1/exploration/20261231_p0_diagnostics")
PROBE_ROOT = P0_ROOT.parent / "20261230_loop_and_reader_probe"
TASKS = ("probe_reader_no_coarse", "probe_budget_k_scan")


def diagnostic_summary(rows, views, benchmark, judge=False):
    """按 #23 原轨迹分层，保证各阅读器和固定 K 之间的分母一致。"""
    def strata(group):
        result = {}
        for name, subset in (
            ("all", group),
            ("non_all_expanded", [r for r in group if r["k_expanded"] < r["num_chunks"]]),
            ("all_expanded", [r for r in group if r["k_expanded"] == r["num_chunks"]]),
        ):
            stats = dict(samples=len(subset), count=len(subset), total=len(group), ratio=len(subset) / len(group))
            for view in views:
                if judge:
                    stats[f"{view}_judge_acc"] = mean(subset, f"{view}_judge_correct")
                else:
                    for metric in ("f1", "em", "ecr", *EVIDENCE_METRICS):
                        key = f"{view}_{metric}"
                        if key in group[0]:
                            stats[key] = mean(subset, key)
            result[name] = stats
        return result

    overall = strata(rows)
    result = {"overall": overall["all"], "strata": overall}
    if benchmark == "longbench_qa":
        groups = summarize_qa_groups(rows, lambda group: group)["by_group"]
        by_group = {key: strata(group) for key, group in groups.items()}
        macro = {}
        for name in overall:
            values = {key: group[name] for key, group in by_group.items()}
            macro[name] = macro_qa_summary(values, views, judge=judge)
            macro[name]["ratio"] = mean(values.values(), "ratio")
        result["by_group"] = {key: {**s["all"], "strata": s} for key, s in by_group.items()}
        result["macro"] = {**macro["all"], "strata": macro}
    return result


def run_diagnostic(args, task, module_name, argv, passes, extra, validate=None):
    """各阅读器独立恢复，K 扫描共用一个批次计划。仅主进程校验断点和发布结果。"""
    started = time.monotonic()
    directory = args.run_dir.expanduser().resolve()
    source = args.source.expanduser().resolve()
    summary, details, digest = load_source(source)
    if summary["task"] != "qa" or summary["checkpoint"]["stage"] != "stage_b":
        raise ValueError("expected a Stage B QA evaluation")
    inputs = [source, PROBE_ROOT, summary["checkpoint"]["path"], summary["inputs"]["data"]]
    inputs.extend(extra[k] for k in ("stage_a_checkpoint", "rankings") if k in extra)
    protect_output(directory, inputs)
    if validate is not None:
        validate(details)

    views = extra.get("views", list(passes))
    plan = {
        "task": task, "source": str(source), "source_sha256": digest, "views": views,
        **{k: summary[k] for k in ("benchmark", "inputs", "checkpoint", "config")},
        **{k: v for k, v in extra.items() if k != "raw_batch_size"},
    }
    scan = task == "probe_budget_k_scan"
    paths = {
        name: directory if scan else directory / f"batches_r{name.removeprefix('run')}"
        for name in passes
    }

    def dispatch(job, device):
        distributed = dist.is_initialized() and dist.get_world_size() > 1
        if distributed:
            message = [job]
            dist.broadcast_object_list(message, src=0)
            job = message[0]
        if job is None:
            return False
        name, pending = job
        saved = 0
        with torch.inference_mode():
            for batch in passes[name](args, summary, details, set(pending), device):
                write_jsonl(paths[name] / "batches" / f"{batch[0]['index']}.jsonl", batch)
                saved += len(batch)
                if (not distributed or dist.get_rank() == 0) and (
                    saved == len(batch) or saved // 100 > (saved - len(batch)) // 100
                ):
                    print(f"[{task}] {name} rank=0 saved={saved} elapsed={time.monotonic()-started:.1f}s",
                          flush=True)
        if distributed:
            dist.barrier()
        return True

    def primary(device):
        print(f"[{task}] {summary['inputs']['dataset_id']} {source} -> {directory}", flush=True)
        completed = directory / "summary.json"
        if completed.exists():
            if not args.resume:
                raise FileExistsError(f"probe output exists: {directory}")
            previous, _, _ = load_source(directory)
            if any(previous.get(k) != v for k, v in plan.items()):
                raise ValueError("source or plan changed since replay")
            print(f"[{task}] already complete samples={len(details)} elapsed={time.monotonic()-started:.1f}s",
                  flush=True)
            return
        allowed = {".locks"}
        if args.resume:
            allowed.update({"details.jsonl", "details.jsonl.tmp", "summary.json.tmp"})
            allowed.update({"plan.json", "plan.json.tmp", "batches"} if scan else
                           {path.name for path in paths.values()})
        if any(p.name not in allowed for p in directory.iterdir()):
            raise FileExistsError(f"choose an empty probe directory or --resume: {directory}")

        rows = [question_row(detail) for detail in details]
        for name, path in paths.items():
            path.mkdir(exist_ok=True)
            batch_size = args.raw_batch_size if name.endswith("_native_raw") else args.batch_size
            step = {**plan, "selection": name, "batch_size": batch_size}
            resume = args.resume and (path / "plan.json").is_file()
            if not resume and any((path / "batches").glob("*.jsonl")):
                raise ValueError(f"missing replay plan in {path}")
            updates = collect_replay(
                path, step, set(range(len(details))), resume,
                lambda: dispatch((name, step["pending"]), device), summary,
            )
            for i, row in enumerate(rows):
                row.update(updates[i])
        result = {
            **plan, **extra, "batch_size": args.batch_size,
            **diagnostic_summary(rows, views, summary["benchmark"]),
        }
        if scan:
            publish_replay(directory, rows, result)
        else:
            write_jsonl(directory / "details.jsonl", rows)
            write_json(completed, result)
            for path in paths.values():
                batches = path / "batches"
                for pattern in ("[0-9]*.jsonl", "[0-9]*.jsonl.tmp"):
                    for file in batches.glob(pattern):
                        file.unlink()
                batches.rmdir()
                (path / "plan.json").unlink()
                path.rmdir()
        print(f"[{task}] samples={len(rows)} elapsed={time.monotonic()-started:.1f}s", flush=True)

    def evaluate(device):
        try:
            if dist.is_initialized() and dist.get_rank() != 0:
                while dispatch(None, device):
                    pass
            else:
                with evaluation_lock(directory / "probe", "probe", "run"):
                    primary(device)
                    dispatch(None, device)
        except BaseException:
            if dist.is_initialized():
                # 对端可能仍在 barrier，避免 run_on_devices 销毁进程组时互锁。
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
                os._exit(1)
            raise

    run_on_devices(args.device, module_name, sys.argv[1:] if argv is None else list(argv), evaluate)
    return directory
