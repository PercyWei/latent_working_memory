"""固定第三版 Stage B/C 已收齐证据的轨迹，分离额外原文块与 latent 对作答的影响。"""

import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
import sys

import torch

from benchmarks.answer_judge import JUDGE_OPTIONS
from benchmarks.io import write_json, write_jsonl
from latent_working_memory.v4_1.execution import evaluation_lock

from ..preparation.records import read_rows
from ..scoring import summarize_answer_ablation
from ._common import run_on_devices
from .qa import _qa_ecr, _score_prediction
from .qa_replay import checkpoint_config, replay_batches
from .qa_sources import ScoredRun, _question_key, attach_answer_judgments


def _sources(directory):
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("task") not in ("qa", "qa_equal_ecr"):
        raise ValueError("expected a QA or equal ECR source")
    benchmark = summary["benchmark"]
    stage = summary["checkpoint"]["stage"]
    cfg = summary["config"]
    if (stage not in ("stage_b", "stage_c")
            or cfg.get("halt_supervision") != "continuous_gain"
            or (stage == "stage_c" and cfg["attribution_control"] != "dense_hard")):
        raise ValueError("expected third-generation Stage B or Stage C Dense Hard QA")
    source = ScoredRun.load(directory, benchmark)
    if summary["task"] == "qa":
        return source, source

    # 等 ECR 的 B 只保存自主展开判定。D 必须来自它所用的原 B。
    match = summary["match"]
    original = ScoredRun.load(match["stage_b"], benchmark)
    if (stage != "stage_b" or original.summary["task"] != "qa"
            or original.judge["details_sha256"] != match["details_sha256"][0]
            or original.summary["checkpoint"] != summary["checkpoint"]
            or original.summary["inputs"] != summary["inputs"]):
        raise ValueError("equal ECR source differs from original Stage B")
    for row, base in zip(source.details, original.details, strict=True):
        trace = row["adaptive_expand_expansions"]
        if (_question_key(row) != _question_key(base)
                or row["evidence_chunks"] != base["evidence_chunks"]
                or trace != base["adaptive_expand_expansions"][:len(trace)]):
            raise ValueError(f"mismatched Stage B trajectory for {row['id']}")
    return source, original


def _select(details):
    """D 使用原评估实际展开的 evidence_chunks，不能换成另一份 QASPER 标注。"""
    counts = dict(total=len(details), unannotated=0, uncovered=0, other_reference_only=0, exact=0, with_extra=0)
    selected = {}
    for i, row in enumerate(details):
        if row["index"] != i:
            raise ValueError("expected original QA indices")
        gold = set(row["evidence_chunks"])
        if not gold:
            counts["unannotated"] += 1
            continue
        trace = row["adaptive_expand_expansions"]
        expanded = {j for step in trace for j in step}
        if (len(expanded) != sum(map(len, trace)) or any(not step for step in trace)
                or any(j < 0 or j >= row["num_chunks"] for j in expanded)):
            raise ValueError(f"invalid trajectory for {row['id']}")
        if not gold <= expanded:
            counts["other_reference_only" if row["adaptive_expand_all_evidence_recall"] else "uncovered"] += 1
            continue
        selected[i] = sorted(expanded - gold)
        counts["with_extra" if selected[i] else "exact"] += 1
    if not selected:
        raise ValueError(f"no trajectories cover the reference view: {counts}")
    return selected, counts


@torch.inference_mode()
def _replay(directory, device):
    plan = json.loads((directory / "plan.json").read_text())
    source = Path(plan["source"])
    summary = json.loads((source / "summary.json").read_text())
    details = list(read_rows(source / "details.jsonl"))
    work = replay_batches(summary, details, set(plan["pending"]), plan["batch_size"], device)
    for model, tokenizer, batch, memories in work:
        samples = [sample for _, _, sample in batch]
        traces = [details[i]["adaptive_expand_expansions"] for i, _, _ in batch]
        answers = model.answer_ablation_batch(memories, samples, traces, summary["inputs"]["max_new_tokens"])
        del memories
        results = []
        for (i, row, sample), (b, c) in zip(batch, answers, strict=True):
            base = details[i]
            expanded = {j for step in base["adaptive_expand_expansions"] for j in step}
            if (not math.isclose(_qa_ecr(sample, expanded, model.config), base["adaptive_expand_ecr"])
                    or not math.isclose(_qa_ecr(sample, set(sample["evidence"]), model.config), base["gold_expand_ecr"])):
                raise ValueError(f"QA context width changed for {row['id']}")
            score = partial(_score_prediction, tokenizer, base["references"],
                            source=row["source"], category=row.get("category"))
            eos = model._stop_token_ids()
            results.append({"index": i, **score(*b, eos, "B"), **score(*c, eos, "C")})
        # 各卡的原题号互斥。只有两种作答均成功后才提交整个批次。
        write_jsonl(directory / "batches" / f"{batch[0][0]}.jsonl", results)
        print(f"[answer-ablation] rank={os.getenv('RANK', '0')} saved={len(results)} first={batch[0][0]}", flush=True)


def _completed(directory):
    records = {}
    for path in (directory / "batches").glob("[0-9]*.jsonl"):
        for update in read_rows(path):
            i = update.pop("index")
            if i in records:
                raise ValueError(f"duplicate replay index {i}")
            records[i] = update
    return records


def _copy_answer(target, dst, row, src):
    for metric in ("prediction", "f1", "em", "answer_type", "confidence", "margin"):
        key = f"{src}_{metric}"
        if key in row:
            target[f"{dst}_{metric}"] = row[key]


def _paired_rows(source, original, selected, updates):
    details = []
    for i, extras in selected.items():
        base = source.details[i]
        data = {k: base[k] for k in ("id", "source", "question", "references", "document_id", "group",
                                     "num_chunks", "evidence_chunks", "evidence_sets") if k in base}
        data.update(index=len(details), source_index=i, extra_chunks=extras,
                    expansions=base["adaptive_expand_expansions"], stop_reason=base["adaptive_expand_stop_reason"])
        cache = {}
        for view, run, key in (("A", source, "adaptive_expand"), ("D", original, "gold_expand")):
            _copy_answer(data, view, run.details[i], key)
            label = run.judgments[i]
            cache[view] = {"source": str(run.directory), "correct": label[f"{key}_judge_correct"],
                           "reason": label[f"{key}_judge_reason"]}
        data["A_ecr"] = data["B_ecr"] = base["adaptive_expand_ecr"]
        data["C_ecr"] = data["D_ecr"] = base["gold_expand_ecr"]
        if extras:
            data.update(updates[i])
        else:
            _copy_answer(data, "B", data, "D")
            _copy_answer(data, "C", data, "A")
            cache.update(B=cache["D"], C=cache["A"])
        data["cached_judgments"] = cache
        details.append(data)
    return details


def _judge_sources(source, original, extra_dirs):
    yield original
    if source is not original:
        yield source
    for directory in extra_dirs:
        yield ScoredRun.load(directory, source.summary["benchmark"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, required=True, help="已评分的第三版 QA 或等 ECR Stage B 目录")
    parser.add_argument("--run-dir", type=Path, required=True, help="独立诊断目录")
    parser.add_argument("--reuse-judge-from", type=Path, nargs="+", default=[], help="其他同协议的已评分目录")
    parser.add_argument("--batch-size", type=int, help="每卡批量，默认沿用原评估")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="沿用相同来源下已完成的批次")
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    directory = args.run_dir.expanduser().resolve()
    replay = partial(run_on_devices, args.device, f"{__package__}.answer_ablation",
                     sys.argv[1:] if argv is None else argv, partial(_replay, directory))
    if os.environ.get("_LWM_EVAL_LOCKED") == "1":
        replay()
        return directory

    directory.mkdir(parents=True, exist_ok=True)
    with evaluation_lock(directory.parent, directory.name, "answer_ablation"):
        if (directory / "summary.json").exists() or (not args.resume and any(directory.iterdir())):
            raise FileExistsError(f"choose an empty directory or resume an incomplete replay: {directory}")
        source, original = _sources(args.source.expanduser().resolve())
        selected, counts = _select(source.details)
        summary = source.summary
        extra_dirs = [path.expanduser().resolve() for path in args.reuse_judge_from]
        plan = {
            "source": str(source.directory), "source_sha256": source.judge["details_sha256"],
            "gold_source": str(original.directory), "gold_sha256": original.judge["details_sha256"],
            "checkpoint": summary["checkpoint"], "benchmark": summary["benchmark"], "selection": counts,
            "inputs": summary["inputs"], "config": summary["config"],
            "reuse_judge_from": list(map(str, extra_dirs)),
        }
        plan_path = directory / "plan.json"
        if args.resume:
            previous = json.loads(plan_path.read_text())
            if any(previous[k] != v for k, v in plan.items()):
                raise ValueError("source or plan changed since replay")
        (directory / "batches").mkdir(exist_ok=True)
        saved = _completed(directory)
        required = {i for i, extra in selected.items() if extra}
        if not saved.keys() <= required:
            raise ValueError("unexpected replay indices")
        plan["pending"] = sorted(required - saved.keys())
        plan["batch_size"] = args.batch_size or summary["inputs"]["batch_size"]
        write_json(plan_path, plan)
        print(f"[answer-ablation] {counts} pending={len(plan['pending'])}", flush=True)
        if plan["pending"]:
            checkpoint_config(original.summary)
            replay()
            saved = _completed(directory)
        if saved.keys() != required:
            raise ValueError("incomplete replay")
        details = _paired_rows(source, original, selected, saved)
        cache = attach_answer_judgments(details, _judge_sources(source, original, extra_dirs))
        result = {
            "task": "qa_answer_ablation", **{k: v for k, v in plan.items() if k != "pending"},
            "judge_cache": cache,
            "judge_protocol": {k: source.judge[k] for k in ("model", "system_prompt", *JUDGE_OPTIONS)},
            **summarize_answer_ablation(details),
        }
        write_jsonl(directory / "details.jsonl", details)
        write_json(directory / "summary.json", result)
        for path in (directory / "batches").glob("[0-9]*.jsonl"):
            path.unlink()
        for path in (directory / "batches").glob("[0-9]*.jsonl.tmp"):
            path.unlink()
        (directory / "batches").rmdir()
        print(f"[answer-ablation] paired={len(details)} Judge {cache} -> {directory}", flush=True)
    return directory


if __name__ == "__main__":
    main()
