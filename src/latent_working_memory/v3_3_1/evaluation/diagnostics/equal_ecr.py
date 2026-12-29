"""第三版等 ECR 对照。固定 Stage C，按各题实际上下文长度调整 B 或 C-1 的 M9 阈值。"""

import argparse
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from itertools import groupby
import json
import math
from operator import gt, lt
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from benchmarks.answer_judge import JUDGE_OPTIONS
from benchmarks.io import write_json, write_jsonl
from benchmarks.qa_extension import read_qa_rows
from latent_working_memory.v4_1.execution import evaluation_lock

from ...scoring import summarize_qa_groups
from .._common import gather_ordered_rows, resolve_checkpoint, run_on_devices
from ..qa_documents import DOCUMENT_FILES, document_sample_batches
from ..qa_metrics import add_expansion_metrics, qa_ecr, score_prediction, summarize_qa
from ..qa_sources import ScoredRun
from .equal_ecr_sources import attach_judgments, validate_pair
from .qa_replay import check_sample, checkpoint_config, extend_stopped_batch, musique_replay_batches, replay_batches


TOLERANCE = 0.005


def _inputs(args):
    name = "stage_c1" if hasattr(args, "stage_c1") else "stage_b"
    source = Path(getattr(args, name))
    benchmark = json.loads((source / "summary.json").read_text())["benchmark"]
    if benchmark == "longbench_qa":
        raise ValueError("equal ECR replay does not support LongBench-QA")
    runs = [
        ScoredRun.load(path, benchmark)
        for path in (source, args.stage_c, args.full_context, *args.reuse_judge_from)
    ]
    validate_pair(*runs[:3], name)
    return runs


def _prefix_events(candidate, config, baseline):
    """对每个可提前停机的状态记录 (概率, 题号, 轮次, 精确 ECR)。"""
    args = argparse.Namespace(benchmark=candidate.summary["benchmark"], **candidate.summary["inputs"])
    path = Path(args.data)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, local_files_only=True)
    if args.benchmark in DOCUMENT_FILES:
        work = document_sample_batches(args, path, config, tokenizer, 0, 1)
    else:
        work = musique_replay_batches(args, path, config, tokenizer)
    seen = set()
    for batch in work:
        for i, row, sample in batch:
            detail = candidate.details[i]
            check_sample(detail, row, sample)
            trace = detail["adaptive_expand_expansions"]
            probs = detail["adaptive_expand_halt_probs"]
            selected = set()
            for r, added in enumerate(trace):
                if not 0 <= probs[r] < baseline or not added or selected.intersection(added):
                    raise ValueError(f"inconsistent original trace: {detail['id']} R{r}")
                yield probs[r], i, r, qa_ecr(sample, selected, config)
                selected.update(added)
            if (i in seen or not math.isclose(qa_ecr(sample, selected, config), detail["adaptive_expand_ecr"])
                    or not math.isclose(qa_ecr(sample, set(), config), detail["zero_expand_ecr"])):
                raise ValueError(f"original ECR or question index mismatch: {detail['id']}")
            seen.add(i)
            if len(seen) % 500 == 0:
                print(f"[equal-ecr] matched input {len(seen)}/{len(candidate.details)}", flush=True)
    if len(seen) != len(candidate.details):
        raise ValueError("input does not cover the original questions")


def match_threshold(details, events, baseline, target):
    """从原阈值向目标方向扫描全部断点，同一概率同时生效。延长时断点为沿途最大停机概率。"""
    rounds = [len(row["adaptive_expand_expansions"]) for row in details]
    ecr = [row["adaptive_expand_ecr"] for row in details]
    total = math.fsum(ecr)
    initial = total / len(details)
    if abs(initial / target - 1) <= TOLERANCE:
        return baseline, initial, []
    extend = initial > target
    further = gt if extend else lt
    best = abs(initial - target)
    threshold = baseline
    ordered = sorted(events, reverse=not extend)
    for probability, group in groupby(ordered, key=lambda event: event[0]):
        for _, i, r, value in group:
            if further(r, rounds[i]):
                total += value - ecr[i]
                rounds[i], ecr[i] = r, value
        gap = abs(total / len(details) - target)
        if gap < best:
            best, threshold = gap, probability
    if best / target > TOLERANCE:
        raise ValueError(f"no threshold within {TOLERANCE:.1%} of target {target:.6f}, closest gap {best:.6f}")
    changes = {}
    for probability, i, r, value in ordered:
        if further(probability, threshold):
            break
        if i not in changes or further(r, changes[i]["round"]):
            changes[i] = {"index": i, "round": r, "ecr": value}
    if extend:
        # M9 在 p >= threshold 时停机。用严格大于断点的下一个 FP32 值使该组继续。
        threshold = torch.nextafter(torch.tensor(threshold, dtype=torch.float32), torch.tensor(1.0)).item()
    matched = initial + math.fsum(
        entry["ecr"] - details[i]["adaptive_expand_ecr"] for i, entry in changes.items()
    ) / len(details)
    return threshold, matched, sorted(changes.values(), key=lambda change: change["index"])


def _plan(args):
    runs = _inputs(args)
    candidate, c, fc = runs[:3]
    config = checkpoint_config(candidate.summary)
    joint = checkpoint_config(c.summary)
    init = joint.training.run.init_checkpoint
    name = "stage_c1" if config.stage == "stage_c" else "stage_b"
    if name == "stage_c1":
        training = config.training
        aligned = replace(
            training, run=replace(training.run, run_id=joint.training.run.run_id),
            objective=replace(training.objective, attribution_control="dense_hard"),
            swanlab=joint.training.swanlab,
        )
        if (not init or training.objective.attribution_control != "c1_frozen_comp"
                or replace(config, training=aligned) != joint
                or candidate.summary["checkpoint"]["step"] != c.summary["checkpoint"]["step"]):
            raise ValueError("C-1 and C must share the Stage B checkpoint, training settings and step")
    elif not init or resolve_checkpoint(init) != Path(candidate.summary["checkpoint"]["path"]).resolve():
        raise ValueError("Stage C was not initialized from this Stage B checkpoint")
    baseline = config.model.expansion.halt_threshold
    target = c.summary["overall"]["adaptive_expand_ecr"]
    original = candidate.summary["overall"]["adaptive_expand_ecr"]
    if original / target - 1 > TOLERANCE:
        # 提高阈值需要 M9 停机点之后的选块与概率，留给 GPU 重放阶段计算。
        threshold = matched = changes = None
    else:
        threshold, matched, changes = match_threshold(
            candidate.details, _prefix_events(candidate, config, baseline), baseline, target,
        )
    plan = {
        "benchmark": candidate.summary["benchmark"], "samples": len(candidate.details),
        name: str(candidate.directory), "stage_c": str(c.directory), "full_context": str(fc.directory),
        "reuse_judge_from": [str(run.directory) for run in runs[3:]],
        "details_sha256": [run.judge["details_sha256"] for run in runs],
        "original_threshold": baseline, "threshold": threshold, "relative_tolerance": TOLERANCE,
        "original_ecr": original, "target_ecr": target,
        "matched_ecr": matched, "changes": changes,
    }
    write_json(args.run_dir / "plan.json", plan)
    if changes is None:
        print(f"[equal-ecr] original={original:.5f} target={target:.5f} extend during replay -> {args.run_dir}")
        return
    print(f"[equal-ecr] threshold={threshold:.7g} target={target:.5f} matched={matched:.5f} "
          f"replay={len(changes)}/{len(candidate.details)} -> {args.run_dir}", flush=True)


def _extension_events(trajectories):
    """要到达 Rr，阈值必须严格高于 R0 到 R(r-1) 的所有停机概率。"""
    for i, row in trajectories.items():
        start = len(row["expansions"]) - len(row["extra_ecr"])
        for r, ecr in enumerate(row["extra_ecr"], start + 1):
            yield max(row["halt_probs"][:r]), i, r, ecr


def _trajectory(change, detail):
    r = change["round"]
    if r > len(detail["adaptive_expand_expansions"]):
        return change
    return {
        "expansions": detail["adaptive_expand_expansions"][:r],
        "halt_probs": detail["adaptive_expand_halt_probs"][:r + 1],
        "stop_reason": "m9", "ecr": change["ecr"],
    }


def _extend_shard(directory, plan, summary, details, rank, device):
    indices = {
        i for i, row in enumerate(details)
        if row["adaptive_expand_stop_reason"] == "m9" and row["adaptive_expand_halt_probs"][-1] < 1
    }
    result = []
    for model, _, batch, memories in replay_batches(summary, details, indices, plan["replay_batch_size"], device):
        result.extend(extend_stopped_batch(model, batch, memories, details))
        del memories
        if rank == 0:
            print(f"[equal-ecr] rank=0 extended={len(result)}", flush=True)
    merged = gather_ordered_rows(result)
    if rank != 0:
        return
    if [row["index"] for row in merged] != sorted(indices):
        raise ValueError("incomplete or duplicate extensions")
    trajectories = {row["index"]: row for row in merged}
    threshold, matched, changes = match_threshold(
        details, _extension_events(trajectories), plan["original_threshold"], plan["target_ecr"],
    )
    for change in changes:
        row = trajectories[change["index"]]
        r = change["round"]
        change.update(
            expansions=row["expansions"][:r], halt_probs=row["halt_probs"][:r + 1],
            stop_reason="m9" if r < len(row["expansions"]) else row["stop_reason"],
        )
    plan.update(threshold=threshold, matched_ecr=matched, changes=changes, extended=len(merged))
    write_json(directory / "plan.json", plan)
    print(f"[equal-ecr] threshold={threshold:.9g} matched={matched:.5f} replay={len(changes)}/{len(details)}")


@torch.inference_mode()
def _replay_shard(directory, plan, device):
    rank = dist.get_rank() if dist.is_initialized() else 0
    source = Path(plan["stage_c1"] if "stage_c1" in plan else plan["stage_b"])
    summary = json.loads((source / "summary.json").read_text())
    details = list(read_qa_rows(source / "details.jsonl"))
    if plan["changes"] is None:
        return _extend_shard(directory, plan, summary, details, rank, device)
    changes = {v["index"]: v for v in plan["changes"]}
    work = replay_batches(summary, details, changes, plan["replay_batch_size"], device)
    result = []
    for model, tokenizer, batch, memories in work:
        samples = [sample for _, _, sample in batch]
        traces = [_trajectory(changes[i], details[i])["expansions"] for i, _, _ in batch]
        answers = model.replay_prefix_batch(memories, samples, traces, summary["inputs"]["max_new_tokens"])
        del memories
        for (i, row, _), (answer, ecr) in zip(batch, answers, strict=True):
            if not math.isclose(ecr, changes[i]["ecr"]):
                raise ValueError(f"{row['id']}: replayed KV width differs from plan")
            scores = score_prediction(
                tokenizer, details[i]["references"], *answer, model._stop_token_ids(), "adaptive_expand",
                source=row["source"], category=row.get("category"),
            )
            result.append({"index": i, **scores})
        if rank == 0:
            print(f"[equal-ecr] rank=0 replayed={len(result)}", flush=True)
    merged = gather_ordered_rows(result)
    if rank == 0:
        if [r["index"] for r in merged] != sorted(changes):
            raise ValueError("incomplete or duplicate replay rows")
        write_jsonl(directory / "replayed.jsonl", merged)


def _merge(directory, plan, runs, config):
    candidate, c, fc, *extra = runs
    name = "stage_c1" if "stage_c1" in plan else "stage_b"
    details = [dict(row) for row in candidate.details]
    if plan["changes"]:
        updates = read_qa_rows(directory / "replayed.jsonl")
        for change, update in zip(plan["changes"], updates, strict=True):
            i = change["index"]
            row = details[i]
            if update["index"] != i:
                raise ValueError("replayed indices do not match plan")
            row.update(update)
            add_expansion_metrics(row, "adaptive_expand", _trajectory(change, row))
    cache = attach_judgments(details, candidate, c, fc, extra, name)
    summarize = partial(summarize_qa, config=config, views=("adaptive_expand",))
    groups = summarize_qa_groups(details, summarize)
    if not math.isclose(groups["overall"]["adaptive_expand_ecr"], plan["matched_ecr"]):
        raise ValueError("replayed ECR does not match plan")
    summary = {
        "task": "qa_equal_ecr", "benchmark": plan["benchmark"], "checkpoint": candidate.summary["checkpoint"],
        "inputs": candidate.summary["inputs"], "config": {
            **candidate.summary["config"],
            "expansion": {**candidate.summary["config"]["expansion"], "halt_threshold": plan["threshold"]},
        },
        "match": {k: v for k, v in plan.items() if k != "changes"},
        "replayed": len(plan["changes"]), "judge_cache": cache,
        "judge_protocol": {k: candidate.judge[k] for k in ("model", "system_prompt", *JUDGE_OPTIONS)},
        "baselines": {"full_context": fc.metrics(), name: candidate.metrics(), "stage_c": c.metrics()},
        **groups,
    }
    write_jsonl(directory / "details.jsonl", details)
    write_json(directory / "summary.json", summary)
    print(f"[equal-ecr] replayed={summary['replayed']} Judge {cache} -> {directory}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    plan_parser = actions.add_parser("plan", help="在 CPU 上核对配对并规划等 ECR 对照")
    source = plan_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--stage-b", type=Path, default=argparse.SUPPRESS)
    source.add_argument("--stage-c1", type=Path, default=argparse.SUPPRESS)
    plan_parser.add_argument("--stage-c", type=Path, required=True)
    plan_parser.add_argument("--full-context", type=Path, required=True)
    plan_parser.add_argument("--reuse-judge-from", type=Path, nargs="+", default=[])
    replay = actions.add_parser("replay", help="按需延长停机轨迹，仅在变更后的停机轮重新作答")
    replay.add_argument("--batch-size", type=int, help="每卡批量，默认沿用待匹配组")
    replay.add_argument("--device", default="cuda")
    for action in (plan_parser, replay):
        action.add_argument("--run-dir", type=Path, required=True, help="独立诊断目录")
    args = parser.parse_args(argv)
    directory = args.run_dir.expanduser().resolve()
    if args.action == "plan":
        args.run_dir = directory
        directory.mkdir(parents=True, exist_ok=True)
        for key in ("stage_c1" if hasattr(args, "stage_c1") else "stage_b", "stage_c", "full_context"):
            setattr(args, key, getattr(args, key).expanduser().resolve())
        args.reuse_judge_from = [p.expanduser().resolve() for p in args.reuse_judge_from]
        with evaluation_lock(directory.parent, directory.name, "equal_ecr"):
            if any(directory.iterdir()):
                parser.error("choose a new, empty diagnostic directory")
            _plan(args)
        return directory
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    worker = os.environ.get("_LWM_EVAL_LOCKED") == "1"
    with nullcontext() if worker else evaluation_lock(directory.parent, directory.name, "equal_ecr"):
        if (directory / "summary.json").exists():
            raise FileExistsError(f"replay already completed in {directory}")
        plan = json.loads((directory / "plan.json").read_text())
        if not worker:
            runs = _inputs(argparse.Namespace(**plan))
            if [run.judge["details_sha256"] for run in runs] != plan["details_sha256"]:
                raise ValueError("source predictions changed after planning")
            config = checkpoint_config(runs[0].summary)
        while plan["changes"] is None or (plan["changes"] and not (directory / "replayed.jsonl").exists()):
            if not worker:
                plan["replay_batch_size"] = args.batch_size or runs[0].summary["inputs"]["batch_size"]
                write_json(directory / "plan.json", plan)
            run_on_devices(
                args.device, f"{__package__}.equal_ecr", sys.argv[1:] if argv is None else argv,
                partial(_replay_shard, directory, plan),
            )
            if worker:
                return directory
            plan = json.loads((directory / "plan.json").read_text())
        if not worker:
            _merge(directory, plan, runs, config)
    return directory


if __name__ == "__main__":
    main()
