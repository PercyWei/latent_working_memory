"""第三版 Stage A 的 DAT 同题对照，使用正式 Stage B 的评估设置和自主展开轨迹。"""

import argparse
from dataclasses import asdict
from functools import partial
from itertools import chain
import json
import os
from pathlib import Path
import random
import sys

import torch

from benchmarks.answer_judge import JUDGE_OPTIONS
from benchmarks.io import write_jsonl
from benchmarks.qa_extension import read_qa_rows
from latent_working_memory.v4_1.execution import evaluation_lock

from ...config import config_from_dict
from ...training.sampling import dat_bm25_extras, dat_extra_limit
from .._common import resolve_checkpoint, run_on_devices
from ..qa_metrics import qa_ecr, score_prediction
from ..qa_sources import ScoredRun, dat_views
from .dat_scoring import STRATEGIES, summarize_dat
from .qa_replay import checkpoint_config, collect_replay, copy_answer, paired_question, publish_replay, replay_batches


_BASE = ("zero_expand", "gold_expand", "replay")
_FIXED = (2, 4, 8)


def _source(directory):
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("benchmark") == "longbench_qa":
        raise ValueError("DAT replay does not support LongBench-QA")
    if (summary.get("task") != "qa" or summary["checkpoint"]["stage"] != "stage_b"
            or summary["config"].get("halt_supervision") != "continuous_gain"
            or summary["inputs"]["read_mode"] != "block_prefill"):
        raise ValueError("expected a third-generation Stage B continuous-gain QA evaluation")
    source = ScoredRun.load(directory, summary["benchmark"])
    for i, row in enumerate(source.details):
        steps = row["adaptive_expand_expansions"]
        expanded = list(chain.from_iterable(steps))
        if (row["index"] != i or bool(row["evidence_chunks"]) != ("gold_expand_prediction" in row)
                or not all(steps) or len(set(expanded)) != len(expanded)
                or any(not 0 <= j < row["num_chunks"] for j in expanded)):
            raise ValueError(f"invalid Stage B input or trajectory for {row['id']}")
    return source


def _plan(args, source):
    summary = source.summary
    ref = checkpoint_config(summary)
    if not ref.training.continuous_gain or summary["checkpoint"]["step"] != ref.training.loop.total_steps:
        raise ValueError("expected the final continuous-gain Stage B checkpoint")
    checkpoints = {}
    for strategy in STRATEGIES:
        path = resolve_checkpoint(getattr(args, strategy))
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        config = config_from_dict(state["config"])
        if (config.stage != "stage_a" or config.training.objective.dat_strategy != strategy
                or state["step"] != config.training.loop.total_steps):
            raise ValueError(f"expected the final {strategy} Stage A checkpoint: {path}")
        if (config.seed != ref.seed or config.model_name_or_path != ref.model_name_or_path
                or config.model.encoding != ref.model.encoding or config.model.wrapping != ref.model.wrapping
                or config.model.lora != ref.model.lora):
            raise ValueError(f"Stage A and Stage B reader settings differ: {path}")
        if config.model.fine_prefill_answer != ref.model.fine_prefill_answer:
            raise ValueError(f"Stage A and Stage B fine_prefill_answer differ: {path}")
        checkpoints[strategy] = {"stage": config.stage, "path": str(path), "step": state["step"]}
    conditions = list(_BASE)
    if args.fixed_interference:
        conditions.extend(f"{kind}_{k}" for k in _FIXED for kind in ("random", "bm25"))
    total = len(source.details)
    annotated = sum(bool(row["evidence_chunks"]) for row in source.details)
    return {
        "task": "qa_dat", "source": str(source.directory), "source_sha256": source.judge["details_sha256"],
        "source_checkpoint": summary["checkpoint"], "source_expansion": summary["config"]["expansion"],
        "checkpoints": checkpoints,
        "benchmark": summary["benchmark"], "inputs": summary["inputs"], "compute": asdict(ref.compute),
        "config": {k: summary["config"][k] for k in (
            "model_name_or_path", "encoding", "wrapping", "seed", "dtype", "attention_implementation",
        )},
        "selection": {"total": total, "annotated": annotated, "unannotated": total - annotated},
        "conditions": conditions, "views": dat_views(conditions),
        "judge_protocol": {k: source.judge[k] for k in ("model", "system_prompt", *JUDGE_OPTIONS)},
    }


def _conditions(row, conditions):
    gold = row["evidence_chunks"]
    if not gold:
        return ["zero_expand", "replay"]
    limit = dat_extra_limit(row["num_chunks"], len(gold))
    return [c for c in conditions if c in _BASE or int(c.split("_")[1]) <= limit]


def _expanded(row, sample, tokenizer, plan):
    # 种子只依赖原题号。分卡、恢复和模型切换都不改变同一题的干扰块。
    seed = plan["config"]["seed"] + row["index"]
    gold = set(row["evidence_chunks"])
    choices = {"zero_expand": []}
    if gold:
        choices["gold_expand"] = sorted(gold)
    choices["replay"] = sorted(chain.from_iterable(row["adaptive_expand_expansions"]))
    for condition in _conditions(row, plan["conditions"]):
        if condition in choices:
            continue
        kind, k = condition.split("_")
        k = int(k)
        other = sorted(set(range(row["num_chunks"])) - gold)
        rng = random.Random(seed)
        if kind == "random":
            extra = rng.sample(other, k)
        else:
            extra = dat_bm25_extras(sample["chunks"], other, row["question"], tokenizer, k, rng)
        choices[condition] = sorted(gold.union(extra))
    return choices


def _evaluate_batch(plan, strategy, offset, details, selections, model, tokenizer, batch, memories):
    results, inputs = [], []
    for i, _, sample in batch:
        if i not in selections:
            selections[i] = _expanded(details[i], sample, tokenizer, plan)
        choices = selections[i]
        results.append({
            "index": offset + i, "expanded": choices,
            "expanded_tokens": {
                c: sum(len(sample["chunks"][j].token_ids) for j in ids) for c, ids in choices.items()
            },
        })
        inputs.append({key: sample[key] for key in ("chunks", "system_ids", "question_ids")})
    eos = model._stop_token_ids()
    seen = [{} for _ in batch]
    for condition in plan["conditions"]:
        view = f"{strategy}_{condition}"
        active, expanded = [], []
        for k, (i, row, sample) in enumerate(batch):
            result = results[k]
            if condition not in result["expanded"]:
                continue
            blocks = tuple(result["expanded"][condition])
            ecr = qa_ecr(sample, set(blocks), model.config)
            original = "adaptive_expand" if condition == "replay" else condition
            if condition in _BASE and ecr != details[i][f"{original}_ecr"]:
                raise ValueError(f"{row['id']}: {condition} ECR differs from Stage B")
            result[f"{view}_ecr"] = ecr
            # 同题回放可能恰好等于零展开或纯真值。同模型相同输入只解码一次。
            if blocks in seen[k]:
                copy_answer(result, view, result, seen[k][blocks])
            else:
                seen[k][blocks] = view
                active.append(k)
                expanded.append(set(blocks))
        if not active:
            continue
        answers = model.generate_from_memories(
            [memories[k] for k in active], [inputs[k] for k in active],
            plan["inputs"]["max_new_tokens"], expanded_sets=expanded,
        )
        for k, answer in zip(active, answers, strict=True):
            i, row, _ = batch[k]
            results[k].update(score_prediction(
                tokenizer, details[i]["references"], *answer, eos, view,
                source=row["source"], category=row.get("category"),
            ))
    return results


def _replay_strategy(directory, device, plan, details, selections, strategy, offset, indices):
    summary = {**plan, "checkpoint": plan["checkpoints"][strategy]}
    work = replay_batches(summary, details, indices, plan["inputs"]["batch_size"], device)
    for model, tokenizer, batch, memories in work:
        results = _evaluate_batch(plan, strategy, offset, details, selections, model, tokenizer, batch, memories)
        del memories
        first = results[0]["index"]
        write_jsonl(directory / "batches" / f"{first}.jsonl", results)
        print(f"[dat] rank={os.getenv('RANK', '0')} {strategy} saved={len(batch)} first={batch[0][0]}", flush=True)


@torch.inference_mode()
def _replay(directory, device):
    plan = json.loads((directory / "plan.json").read_text())
    details = list(read_qa_rows(Path(plan["source"]) / "details.jsonl"))
    selections = {}
    # 每个模型占用独立的一段进度编号。依次加载权重，保留原始题号用于分卡和扩长排段。
    for j, strategy in enumerate(STRATEGIES):
        offset = j * len(details)
        indices = {i - offset for i in plan["pending"] if offset <= i < offset + len(details)}
        if indices:
            _replay_strategy(directory, device, plan, details, selections, strategy, offset, indices)


def _paired_rows(source, plan, saved):
    details = []
    for i, base in enumerate(source.details):
        row = paired_question(base, i)
        row["expansions"] = base["adaptive_expand_expansions"]
        conditions = _conditions(base, plan["conditions"])
        for j, strategy in enumerate(STRATEGIES):
            update = saved[i + j * len(source.details)]
            if (update["expanded"].keys() != set(conditions) or any(
                f"{strategy}_{c}_prediction" not in update for c in conditions
            )):
                raise ValueError(f"incomplete DAT conditions for {base['id']}")
            if j and (row["expanded"] != update["expanded"] or row["expanded_tokens"] != update["expanded_tokens"]
                      or any(row[f"baseline_{c}_ecr"] != update[f"{strategy}_{c}_ecr"] for c in conditions)):
                raise ValueError(f"unpaired Stage A inputs for {base['id']}")
            row.update(update)
        details.append(row)
    return details


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, required=True, help="连续收益 Stage B 已评分的正式 QA 目录")
    for strategy in STRATEGIES:
        parser.add_argument(f"--{strategy}", type=Path, required=True, help=f"{strategy} Stage A 最终 checkpoint 或运行目录")
    parser.add_argument("--run-dir", type=Path, required=True, help="单套 benchmark 的联合评估目录")
    parser.add_argument("--fixed-interference", action="store_true", help="增加真值加 2、4、8 块的随机和 BM25 对照")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="复用已完成的模型和整批结果")
    args = parser.parse_args(argv)
    directory = args.run_dir.expanduser().resolve()
    replay = partial(run_on_devices, args.device, f"{__package__}.dat",
                     sys.argv[1:] if argv is None else argv, partial(_replay, directory))
    if os.environ.get("_LWM_EVAL_LOCKED") == "1":
        replay()
        return directory

    directory.mkdir(parents=True, exist_ok=True)
    with evaluation_lock(directory.parent, directory.name, "dat"):
        if (directory / "summary.json").exists() or (not args.resume and any(directory.iterdir())):
            raise FileExistsError(f"choose an empty directory or resume an incomplete replay: {directory}")
        source = _source(args.source.expanduser().resolve())
        plan = _plan(args, source)
        required = set(range(len(STRATEGIES) * len(source.details)))
        saved = collect_replay(directory, plan, required, args.resume, replay, source.summary)
        details = _paired_rows(source, plan, saved)
        result = {**{k: v for k, v in plan.items() if k != "pending"}, **summarize_dat(details, plan["conditions"])}
        publish_replay(directory, details, result)
        print(f"[dat] paired={len(details)} conditions={len(plan['conditions'])} -> {directory}", flush=True)
    return directory


if __name__ == "__main__":
    main()
