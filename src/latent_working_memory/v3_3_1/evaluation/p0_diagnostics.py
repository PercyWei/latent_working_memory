"""在第三版 Stage B 已评分的 QA 上诊断系统前缀、终轮细块预填与每轮路由上限。"""

import argparse
from dataclasses import replace
from functools import partial
from itertools import accumulate, chain
import json
import math
import os
from pathlib import Path
import sys

import torch

from benchmarks.answer_judge import JUDGE_OPTIONS
from benchmarks.io import write_jsonl
from benchmarks.qa_extension import read_qa_rows
from latent_working_memory.v4_1.execution import evaluation_lock

from ..modules import InnerAttentionRouter
from ..scoring import (
    AUTO_P1_VIEWS, ROUTER_CAP_VIEWS, SINK_PREFILL_VIEWS,
    summarize_auto_p1, summarize_router_cap, summarize_sink_prefill,
)
from ._common import mean, run_on_devices
from .prefill_attention import prefill_answers
from .qa import _score_prediction, add_expansion_metrics
from .qa_replay import collect_replay, copy_answer, paired_question, publish_replay, replay_batches
from .qa_sources import ScoredRun, attach_answer_judgments


_MODES = {
    "sink_prefill": (SINK_PREFILL_VIEWS, "gold_expand", summarize_sink_prefill),
    "auto_p1": (AUTO_P1_VIEWS, "adaptive_expand", summarize_auto_p1),
    "router_cap": (ROUTER_CAP_VIEWS, "adaptive_expand", summarize_router_cap),
}


def _source(directory, mode):
    summary = json.loads((directory / "summary.json").read_text())
    if (summary.get("task") != "qa" or summary["checkpoint"]["stage"] != "stage_b"
            or summary["config"].get("halt_supervision") != "continuous_gain"
            or not summary["config"]["wrapping"]["wrap_fine"]
            or summary["inputs"]["read_mode"] != "block_prefill"):
        raise ValueError("expected a Stage B continuous-gain QA evaluation with wrapped fine blocks")
    source = ScoredRun.load(directory, summary["benchmark"])
    selected = {}
    for i, row in enumerate(source.details):
        if row["index"] != i:
            raise ValueError(f"invalid original QA index for {row['id']}")
        if mode == "router_cap":
            selected[i] = {}
            continue
        gold = set(row["evidence_chunks"])
        if mode == "sink_prefill":
            if bool(gold) != ("gold_expand_prediction" in row):
                raise ValueError(f"invalid gold view for {row['id']}")
            if not gold:
                continue
        expanded = set(chain.from_iterable(row["adaptive_expand_expansions"]))
        covered = gold <= expanded if gold else None
        selected[i] = {"covered": covered}
        if mode == "auto_p1":
            extra = len(expanded - gold) if gold else None
            if not gold:
                bucket = "unannotated"
            elif not covered:
                bucket = "uncovered"
            else:
                bucket = "0" if extra == 0 else "1-2" if extra <= 2 else "3+"
            selected[i].update(expanded_count=len(expanded), extra_count=extra, extra_bucket=bucket)
    if not selected or (mode == "sink_prefill" and len(selected) != summary["overall"]["gold_expand_samples"]):
        raise ValueError(f"expected a complete nonempty set of questions for {mode}")
    return source, selected


def _prefill_batch(mode, model, tokenizer, batch, memories, details, max_new_tokens):
    samples = [sample for _, _, sample in batch]
    if mode == "auto_p1":
        traces = [details[i]["adaptive_expand_expansions"] for i, _, _ in batch]
        prefixes, expanded = model._replay_prefixes(memories, samples, traces)
        for memory in memories:
            memory.expanded_kv.clear()
        predictions = prefill_answers(
            model, memories, samples, ("P1",), max_new_tokens, expanded_sets=expanded, prompts=prefixes,
        )
    else:
        predictions = prefill_answers(model, memories, samples, SINK_PREFILL_VIEWS[1:], max_new_tokens)

    results = [{"index": i} for i, _, _ in batch]
    full = [sum(len(c.token_ids) for c in sample["chunks"]) for sample in samples]
    eos = model._stop_token_ids()
    baseline = _MODES[mode][1]
    for view, answers, lengths in predictions:
        if mode == "auto_p1":
            view = "A1"
        for (i, row, _), result, count, answer, length in zip(batch, results, full, answers, lengths, strict=True):
            # 预填长度已含 system 和 mem_start，mem_end 位于作答前缀中。
            ecr = count / (length + int(model.m4.wrap_memory))
            if not math.isclose(ecr, details[i][f"{baseline}_ecr"]):
                raise ValueError(f"{row['id']}: unexpected context width for {view}")
            result[f"{view}_ecr"] = ecr
            result.update(_score_prediction(
                tokenizer, details[i]["references"], *answer, eos, view,
                source=row["source"], category=row.get("category"),
            ))
    return results


def _router_batch(model, tokenizer, batch, memories, details, max_new_tokens):
    config = model.config
    samples = [sample for _, _, sample in batch]
    eos = model._stop_token_ids()
    results = []
    try:
        prefixes = [model._latent_prefix(model._question(s["question_ids"]), None) for s in samples]
        _, scores, halt_probs, _ = model._decision_batch(memories, [set() for _ in samples], prefixes)
        for (i, _, sample), score, prob in zip(batch, scores, halt_probs, strict=True):
            result = {
                "index": i, "evidence_chunks": details[i]["evidence_chunks"], "evidence_sets": sample["evidence_sets"],
                "r0_scores": score.float().cpu().softmax(0).tolist(), "r0_halt_prob": prob.item(),
            }
            if "evidence_hops" in sample:
                result["evidence_hops"] = [list(h) for h in sample["evidence_hops"]]
            # 参数随原题 0 一起原子落盘，汇总前中断也无需重新加载模型。
            if i == 0:
                result["router_params"] = {
                    "m8_temperature": model.m8.log_temperature.detach().exp().item(),
                    "m8_bias": model.m8.bias.detach().item(),
                } if isinstance(model.m8, InnerAttentionRouter) else None
            results.append(result)

        for cap in (2, 1):
            view = f"cap{cap}"
            expansion = replace(config.model.expansion, max_expand_per_round=cap)
            model.config = replace(config, model=replace(config.model, expansion=expansion))
            # 每次从空集合起步，_prefill_views 在首轮清理上一次的细块，保留粗 KV。
            predictions = model.read_loop_batch(memories, samples, max_new_tokens)
            for (i, row, _), result, res in zip(batch, results, predictions, strict=True):
                result.update(_score_prediction(
                    tokenizer, details[i]["references"], res["token_ids"], res["logps"], res["margins"],
                    eos, view, source=row["source"], category=row.get("category"),
                ))
                add_expansion_metrics(result, view, res)
    finally:
        model.config = config
    return results


@torch.inference_mode()
def _replay(directory, device):
    plan = json.loads((directory / "plan.json").read_text())
    mode = plan["mode"]
    details = list(read_qa_rows(Path(plan["source"]) / "details.jsonl"))
    evaluate = _router_batch if mode == "router_cap" else partial(_prefill_batch, mode)
    work = replay_batches(plan, details, set(plan["pending"]), plan["batch_size"], device)
    for model, tokenizer, batch, memories in work:
        results = evaluate(model, tokenizer, batch, memories, details, plan["inputs"]["max_new_tokens"])
        del memories
        first = batch[0][0]
        write_jsonl(directory / "batches" / f"{first}.jsonl", results)
        print(f"[p0-{mode}] rank={os.getenv('RANK', '0')} saved={len(results)} first={first}", flush=True)


def _paired_rows(source, mode, selected, updates):
    views, baseline, _ = _MODES[mode]
    anchor = views[0]
    details = []
    for i, fields in selected.items():
        base = source.details[i]
        row = paired_question(base, len(details))
        row.update(fields)
        copy_answer(row, anchor, base, baseline)
        row[f"{anchor}_ecr"] = base[f"{baseline}_ecr"]
        label = source.judgments[i]
        row["cached_judgments"] = {anchor: {
            "source": str(source.directory), "correct": label[f"{baseline}_judge_correct"],
            "reason": label[f"{baseline}_judge_reason"],
        }}
        if mode == "router_cap":
            for key in ("expansions", "evidence_recall", "evidence_precision", "all_evidence_recall",
                        "halt_probs", "stop_reason"):
                row[f"cap3_{key}"] = base[f"adaptive_expand_{key}"]
        if mode == "auto_p1" and row["expanded_count"] <= 1:
            copy_answer(row, "A1", row, "A0")
            row["A1_ecr"] = row["A0_ecr"]
            row["cached_judgments"]["A1"] = row["cached_judgments"]["A0"]
        else:
            row.update(updates[i])
        details.append(row)
    return details


def _router_r0(rows):
    """按文档顺序稳定打破平分。分布和选块数统计全部题，证据指标只统计有标注题。"""
    stats = []
    simulations = {tau: [] for tau in (0.2, 0.3, 0.5, 0.7)}
    for row in rows:
        probs = row["r0_scores"]
        n = len(probs)
        order = sorted(range(n), key=probs.__getitem__, reverse=True)
        ranked = [probs[j] for j in order]
        cap = min(3, math.ceil(0.2 * n))
        k = next((i for i, mass in enumerate(accumulate(ranked), 1) if mass >= 0.8), n)
        entropy = -sum(p * math.log(p) for p in probs if p)
        metrics = {
            **{f"top{i}_prob": ranked[i - 1] if n >= i else 0.0 for i in (1, 2, 3)},
            "entropy": entropy, "norm_entropy": entropy / math.log(n) if n > 1 else None,
            "k_cum08_mean": k, "cap3_hit_rate": k >= cap,
        }
        gold = set(row["evidence_chunks"])
        if gold:
            for i in (1, 2, 3):
                hits = len(gold.intersection(order[:i]))
                metrics[f"recall_at_{i}"] = hits / len(gold)
                if i != 2:
                    metrics[f"hit_at_{i}"] = bool(hits)
            metrics["mrr"] = next(1 / rank for rank, j in enumerate(order, 1) if j in gold)
            hops = row.get("evidence_hops")
            if hops and hops[0]:
                first = set(hops[0])
                for i in (1, 3):
                    metrics[f"hop1_recall_at_{i}"] = len(first.intersection(order[:i])) / len(first)
        stats.append(metrics)
        for tau, values in simulations.items():
            selected = [j for j in order[:cap] if probs[j] >= tau * ranked[0]]
            sim = {"avg_selected": len(selected)}
            if gold:
                hits = len(gold.intersection(selected))
                sim.update(gold_recall=hits / len(gold), precision=hits / len(selected), any_gold_hit=bool(hits))
            values.append(sim)

    keys = (
        "top1_prob", "top2_prob", "top3_prob", "entropy", "norm_entropy", "k_cum08_mean", "cap3_hit_rate",
        "recall_at_1", "recall_at_2", "recall_at_3", "hit_at_1", "hit_at_3", "mrr",
        "hop1_recall_at_1", "hop1_recall_at_3",
    )
    return {
        "samples": sum(bool(r["evidence_chunks"]) for r in rows), "all_samples": len(rows),
        **{key: mean(stats, key) for key in keys},
        "relative_threshold_sim": {
            str(tau): {key: mean(values, key) for key in ("avg_selected", "gold_recall", "precision", "any_gold_hit")}
            for tau, values in simulations.items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=_MODES, required=True)
    parser.add_argument("--source", type=Path, required=True, help="已评分的第三版 Stage B 正式 QA 目录")
    parser.add_argument("--run-dir", type=Path, required=True, help="独立诊断目录")
    parser.add_argument("--reuse-judge-from", type=Path, nargs="+", default=[], help="其他同协议已评分目录")
    parser.add_argument("--batch-size", type=int, help="每卡批量，默认沿用原评估")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="复用已完成的整批结果")
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    directory = args.run_dir.expanduser().resolve()
    replay = partial(run_on_devices, args.device, f"{__package__}.p0_diagnostics",
                     sys.argv[1:] if argv is None else argv, partial(_replay, directory))
    if os.environ.get("_LWM_EVAL_LOCKED") == "1":
        replay()
        return directory

    mode = args.mode
    views, _, summarize = _MODES[mode]
    directory.mkdir(parents=True, exist_ok=True)
    with evaluation_lock(directory.parent, directory.name, "p0_diagnostics"):
        if (directory / "summary.json").exists() or (not args.resume and any(directory.iterdir())):
            raise FileExistsError(f"choose an empty directory or resume an incomplete replay: {directory}")
        source, selected = _source(args.source.expanduser().resolve(), mode)
        total = len(source.details)
        annotated = sum(bool(row["evidence_chunks"]) for row in source.details)
        plan = {
            "mode": mode, "task": f"qa_{mode}", "views": list(views),
            "source": str(source.directory), "source_sha256": source.judge["details_sha256"],
            **{k: source.summary[k] for k in ("checkpoint", "benchmark", "inputs", "config")},
            "batch_size": args.batch_size or source.summary["inputs"]["batch_size"],
            "selection": {"total": total, "annotated": annotated, "unannotated": total - annotated},
            "reuse_judge_from": [str(path.expanduser().resolve()) for path in args.reuse_judge_from],
            "judge_protocol": {k: source.judge[k] for k in ("model", "system_prompt", *JUDGE_OPTIONS)},
        }
        required = {i for i, fields in selected.items() if mode != "auto_p1" or fields["expanded_count"] >= 2}
        saved = collect_replay(directory, plan, required, args.resume, replay, source.summary)
        result = {k: v for k, v in plan.items() if k != "pending"}
        if mode == "router_cap":
            result["router_params"] = saved[0].pop("router_params")
        details = _paired_rows(source, mode, selected, saved)
        if mode == "router_cap":
            result["router_r0"] = _router_r0(details)
        extra = (ScoredRun.load(path, plan["benchmark"]) for path in plan["reuse_judge_from"])
        cache = attach_answer_judgments(details, chain([source], extra), views)
        result.update(judge_cache=cache, **summarize(details))
        publish_replay(directory, details, result)
        print(f"[p0-{mode}] paired={len(details)} Judge {cache} -> {directory}", flush=True)
    return directory


if __name__ == "__main__":
    main()
