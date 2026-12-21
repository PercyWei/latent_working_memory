"""第三版 B/C 等 ECR 对照。CPU 选阈值，仅重放提前停机的 Stage B 轨迹。"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from itertools import groupby, islice
import json
import math
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from benchmarks.answer_judge import JUDGE_OPTIONS
from benchmarks.io import write_json, write_jsonl
from latent_working_memory.v4_1.execution import evaluation_lock

from ..config import config_from_dict
from ..preparation.records import read_rows
from ..scoring import summarize_qa_groups
from ._common import gather_ordered_rows, load_eval_model, resolve_checkpoint, run_on_devices
from .equal_ecr_sources import ScoredRun, attach_judgments, validate_pair
from .qa import _qa_ecr, _score_prediction, _summarize_qa, add_expansion_metrics, musique_batches
from .qa_documents import DOCUMENT_FILES, document_batches, document_sample_batches


TOLERANCE = 0.005


def _inputs(args):
    benchmark = json.loads((Path(args.stage_b) / "summary.json").read_text())["benchmark"]
    runs = [
        ScoredRun.load(path, benchmark)
        for path in (args.stage_b, args.stage_c, args.full_context, *args.reuse_judge_from)
    ]
    validate_pair(*runs[:3])
    return runs


def _checkpoint_config(summary):
    checkpoint = summary["checkpoint"]
    state = torch.load(checkpoint["path"], map_location="cpu", weights_only=False, mmap=True)
    config = config_from_dict(state["config"])
    saved = summary["config"]
    if (state["step"] != checkpoint["step"] or config.stage != checkpoint["stage"]
            or config.seed != saved["seed"] or config.model_name_or_path != saved["model_name_or_path"]
            or any(asdict(getattr(config.model, k)) != saved[k] for k in ("encoding", "wrapping", "expansion"))):
        raise ValueError(f"checkpoint and evaluation config differ: {checkpoint['path']}")
    return config


def _musique_batches(args, path, config, tokenizer, indices=None, rank=0, world=1):
    # 扩长版排段使用 seed + 原始行号，不能在筛题或分卡后重新编号。
    items = enumerate(islice(read_rows(path), args.max_samples))
    if indices is not None:
        items = ((i, row) for i, row in items if i in indices)
    return musique_batches(islice(items, rank, None, world), args, tokenizer, config)


def _check_sample(detail, row, sample):
    references = row["references"] if "references" in row else [row["answer"], *row.get("answer_aliases", [])]
    fields = ("id", "source", "question")
    if "document_id" in detail:
        fields += ("document_id", "group")
    if (any(detail[k] != row[k] for k in fields)
            or detail["references"] != list(references) or detail["num_chunks"] != len(sample["chunks"])
            or detail["evidence_sets"] != sample["evidence_sets"]):
        raise ValueError(f"input changed for {detail['id']}")


def _prefix_events(b, config, baseline):
    """对每个可提前停机的状态记录 (概率, 题号, 轮次, 精确 ECR)。"""
    args = argparse.Namespace(benchmark=b.summary["benchmark"], **b.summary["inputs"])
    path = Path(args.data)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, local_files_only=True)
    if args.benchmark in DOCUMENT_FILES:
        work = document_sample_batches(args, path, config, tokenizer, 0, 1)
    else:
        work = _musique_batches(args, path, config, tokenizer)
    seen = set()
    for batch in work:
        for i, row, sample in batch:
            detail = b.details[i]
            _check_sample(detail, row, sample)
            trace = detail["adaptive_expand_expansions"]
            probs = detail["adaptive_expand_halt_probs"]
            selected = set()
            for r, added in enumerate(trace):
                if not 0 <= probs[r] < baseline or not added or selected.intersection(added):
                    raise ValueError(f"inconsistent original trace: {detail['id']} R{r}")
                yield probs[r], i, r, _qa_ecr(sample, selected, config)
                selected.update(added)
            if (i in seen or not math.isclose(_qa_ecr(sample, selected, config), detail["adaptive_expand_ecr"])
                    or not math.isclose(_qa_ecr(sample, set(), config), detail["zero_expand_ecr"])):
                raise ValueError(f"original ECR or question index mismatch: {detail['id']}")
            seen.add(i)
            if len(seen) % 500 == 0:
                print(f"[equal-ecr] matched input {len(seen)}/{len(b.details)}", flush=True)
    if len(seen) != len(b.details):
        raise ValueError("input does not cover the original questions")


def match_threshold(details, events, baseline, target):
    """阈值从高到低扫过全部断点，同一概率同时生效，取每题首次命中的轮次。"""
    rounds = [len(row["adaptive_expand_expansions"]) for row in details]
    ecr = [row["adaptive_expand_ecr"] for row in details]
    total = math.fsum(ecr)
    initial = total / len(details)
    if abs(initial / target - 1) <= TOLERANCE:
        return baseline, initial, []
    if initial > target:
        raise ValueError("target ECR is lower than Stage B; saved prefixes cannot extend trajectories")
    best = abs(initial - target)
    threshold = baseline
    ordered = sorted(events, reverse=True)
    for probability, group in groupby(ordered, key=lambda event: event[0]):
        for _, i, r, value in group:
            if r < rounds[i]:
                total += value - ecr[i]
                rounds[i], ecr[i] = r, value
        gap = abs(total / len(details) - target)
        if gap < best:
            best, threshold = gap, probability
    if best / target > TOLERANCE:
        raise ValueError(f"no threshold within {TOLERANCE:.1%} of target {target:.6f}, closest gap {best:.6f}")
    changes = {}
    for probability, i, r, value in ordered:
        if probability < threshold:
            break
        if i not in changes or r < changes[i]["round"]:
            changes[i] = {"index": i, "round": r, "ecr": value}
    matched = initial + math.fsum(
        entry["ecr"] - details[i]["adaptive_expand_ecr"] for i, entry in changes.items()
    ) / len(details)
    return threshold, matched, sorted(changes.values(), key=lambda change: change["index"])


def _plan(args):
    runs = _inputs(args)
    b, c, fc = runs[:3]
    config = _checkpoint_config(b.summary)
    joint = _checkpoint_config(c.summary)
    init = joint.training.run.init_checkpoint
    if not init or resolve_checkpoint(init) != Path(b.summary["checkpoint"]["path"]).resolve():
        raise ValueError("Stage C was not initialized from this Stage B checkpoint")
    baseline = config.model.expansion.halt_threshold
    target = c.summary["overall"]["adaptive_expand_ecr"]
    threshold, matched, changes = match_threshold(b.details, _prefix_events(b, config, baseline), baseline, target)
    plan = {
        "benchmark": b.summary["benchmark"], "samples": len(b.details),
        "stage_b": str(b.directory), "stage_c": str(c.directory), "full_context": str(fc.directory),
        "reuse_judge_from": [str(run.directory) for run in runs[3:]],
        "details_sha256": [run.judge["details_sha256"] for run in runs],
        "original_threshold": baseline, "threshold": threshold, "relative_tolerance": TOLERANCE,
        "original_ecr": b.summary["overall"]["adaptive_expand_ecr"], "target_ecr": target,
        "matched_ecr": matched, "changes": changes,
    }
    write_json(args.run_dir / "plan.json", plan)
    print(f"[equal-ecr] threshold={threshold:.7g} target={target:.5f} matched={matched:.5f} "
          f"replay={len(changes)}/{len(b.details)} -> {args.run_dir}", flush=True)


@torch.inference_mode()
def _replay_shard(directory, plan, device):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    changes = {v["index"]: v for v in plan["changes"]}
    b = Path(plan["stage_b"])
    summary = json.loads((b / "summary.json").read_text())
    details = list(read_rows(b / "details.jsonl"))
    args = argparse.Namespace(benchmark=summary["benchmark"], **summary["inputs"])
    args.batch_size = plan["replay_batch_size"]
    checkpoint = summary["checkpoint"]
    model, tokenizer, config, step = load_eval_model(checkpoint["path"], device, ("stage_b",))
    if step != checkpoint["step"]:
        raise ValueError("Stage B checkpoint step changed")
    path = Path(args.data)
    if args.benchmark in DOCUMENT_FILES:
        work = document_batches(args, path, model, tokenizer, rank, world, changes)
    else:
        work = (
            (batch, None)
            for batch in _musique_batches(args, path, config, tokenizer, changes, rank, world)
        )
    result = []
    for batch, memories in work:
        samples, traces = [], []
        for i, row, sample in batch:
            _check_sample(details[i], row, sample)
            samples.append(sample)
            traces.append(details[i]["adaptive_expand_expansions"][:changes[i]["round"]])
        if memories is None:
            coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
            memories = model.prefill_memory_batch(samples, coarse)
            del coarse
        answers = model.replay_prefix_batch(memories, samples, traces, args.max_new_tokens)
        del memories
        for (i, row, _), (answer, ecr) in zip(batch, answers, strict=True):
            if not math.isclose(ecr, changes[i]["ecr"]):
                raise ValueError(f"{row['id']}: replayed KV width differs from CPU plan")
            scores = _score_prediction(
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
    b, c, fc, *extra = runs
    details = [dict(row) for row in b.details]
    if plan["changes"]:
        for change, update in zip(plan["changes"], read_rows(directory / "replayed.jsonl"), strict=True):
            i, r = change["index"], change["round"]
            row = details[i]
            if update["index"] != i:
                raise ValueError("replayed indices do not match plan")
            row.update(update)
            add_expansion_metrics(row, "adaptive_expand", {
                "expansions": row["adaptive_expand_expansions"][:r],
                "halt_probs": row["adaptive_expand_halt_probs"][:r + 1],
                "stop_reason": "m9", "ecr": change["ecr"],
            })
    cache = attach_judgments(details, b, c, fc, extra)
    summarize = partial(_summarize_qa, config=config, views=("adaptive_expand",))
    groups = summarize_qa_groups(details, summarize)
    if not math.isclose(groups["overall"]["adaptive_expand_ecr"], plan["matched_ecr"]):
        raise ValueError("replayed ECR does not match plan")
    summary = {
        "task": "qa_equal_ecr", "benchmark": plan["benchmark"], "checkpoint": b.summary["checkpoint"],
        "inputs": b.summary["inputs"], "config": {
            **b.summary["config"],
            "expansion": {**b.summary["config"]["expansion"], "halt_threshold": plan["threshold"]},
        },
        "match": {k: v for k, v in plan.items() if k != "changes"},
        "replayed": len(plan["changes"]), "judge_cache": cache,
        "judge_protocol": {k: b.judge[k] for k in ("model", "system_prompt", *JUDGE_OPTIONS)},
        "baselines": {"full_context": fc.metrics(), "stage_b": b.metrics(), "stage_c": c.metrics()},
        **groups,
    }
    write_jsonl(directory / "details.jsonl", details)
    write_json(directory / "summary.json", summary)
    print(f"[equal-ecr] replayed={summary['replayed']} Judge {cache} -> {directory}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    plan_parser = actions.add_parser("plan", help="在 CPU 上选择等 ECR 阈值")
    plan_parser.add_argument("--stage-b", type=Path, required=True)
    plan_parser.add_argument("--stage-c", type=Path, required=True)
    plan_parser.add_argument("--full-context", type=Path, required=True)
    plan_parser.add_argument("--reuse-judge-from", type=Path, nargs="+", default=[])
    replay = actions.add_parser("replay", help="只重放提前停机的前缀，合并已有答案和判定")
    replay.add_argument("--batch-size", type=int, help="每卡批量，默认沿用 Stage B")
    replay.add_argument("--device", default="cuda")
    for action in (plan_parser, replay):
        action.add_argument("--run-dir", type=Path, required=True, help="独立诊断目录")
    args = parser.parse_args(argv)
    directory = args.run_dir.expanduser().resolve()
    if args.action == "plan":
        args.run_dir = directory
        directory.mkdir(parents=True, exist_ok=True)
        for key in ("stage_b", "stage_c", "full_context"):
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
            config = _checkpoint_config(runs[0].summary)
        if plan["changes"] and not (directory / "replayed.jsonl").exists():
            if not worker:
                plan["replay_batch_size"] = args.batch_size or runs[0].summary["inputs"]["batch_size"]
                write_json(directory / "plan.json", plan)
            run_on_devices(
                args.device, f"{__package__}.equal_ecr", sys.argv[1:] if argv is None else argv,
                partial(_replay_shard, directory, plan),
            )
        if not worker:
            _merge(directory, plan, runs, config)
    return directory


if __name__ == "__main__":
    main()
