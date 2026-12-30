"""探针共用的只读输入、逐题重放、分层统计和断点发布。"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import traceback

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from benchmarks.io import write_json, write_jsonl
from benchmarks.qa_extension.pool import DISPERSION_RATIO
from latent_working_memory.cli import positive_int
from latent_working_memory.v4_1.execution import evaluation_lock

from ...chunking import chunk_text
from ...evaluation._common import (
    load_eval_model, mean, run_on_devices, with_fine_prefill, with_router_rel_threshold,
)
from ...evaluation.diagnostics.qa_replay import (
    check_sample, checkpoint_config, collect_replay, musique_replay_batches, paired_question,
    publish_replay,
)
from ...evaluation.qa_documents import (
    DOCUMENT_FILES, document_batches, document_sample_batches, normalize_musique_row,
)
from ...evaluation.qa_metrics import macro_qa_summary, qa_ecr, score_prediction
from ...scoring import summarize_qa_groups
from ...training.samples import qa_paragraph_order, render_ordered_paragraphs


TASK_VIEWS = {
    "probe_r0_topk": ("adaptive_orig", "adaptive_nolatent", "r0_topk"),
    "probe_reader_replay": ("run23_adaptive_orig", "run23_nolatent", "run22_replay", "base_qwen3_raw"),
}
_PAIRS = {
    "probe_r0_topk": (("adaptive_nolatent", "r0_topk"),),
    "probe_reader_replay": (
        ("run23_nolatent", "run22_replay"), ("run23_nolatent", "base_qwen3_raw"),
        ("run22_replay", "base_qwen3_raw"), ("run23_adaptive_orig", "run23_nolatent"),
    ),
}
EVIDENCE_METRICS = ("evidence_recall", "evidence_precision", "all_evidence_recall")


def protect_output(directory, inputs=()):
    """在加锁和创建日志之前拒绝写入实验源、公共产物目录及指向外部的链接。"""
    output = Path(directory).expanduser().resolve()
    for root in (output, *output.parents):
        if (root.name in ("#22", "#23")
                or (root.name == "baselines" and root.parent.name == "artifacts")
                or (root.parent.name == "v3-3-1" and root.name in {
                    "compare", "plan", "mean-pool_cr8-r64-bs64-s1500_stage-a_s-chain_20261227",
                    "mean-pool_cr8-r64-bs64-s1600_stage-b_continuous-gain_s-chain_20261228",
                })):
            raise ValueError(f"read-only experiment directory: {root}")
    for path in inputs:
        source = Path(path).expanduser().resolve()
        if source.parent.name.startswith("global_step_"):
            if source.parents[1].name == "eval":
                source = source.parents[2]
            elif source.parents[1].name == "checkpoints" and source.parents[2].name == "train":
                source = source.parents[3]
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError(f"probe output overlaps input: {output} and {source}")
    if any(p.is_symlink() for p in output.rglob("*")):
        raise ValueError(f"probe output must not contain symbolic links: {output}")


def read_details(directory, summary):
    content = (directory / "details.jsonl").read_bytes()
    details = [json.loads(line) for line in content.splitlines()]
    if (not details or len(details) != summary["overall"]["samples"]
            or any(row["index"] != i for i, row in enumerate(details))):
        raise ValueError(f"{directory}: incomplete or out-of-order QA details")
    return details, hashlib.sha256(content).hexdigest()


def load_source(directory):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    details, digest = read_details(directory, summary)
    judge = directory / "judge_summary.json"
    labels = directory / "judge_details.jsonl"
    if judge.exists() or labels.exists():
        if not (judge.is_file() and labels.is_file()):
            raise ValueError(f"{directory}: incomplete Judge files")
        if json.loads(judge.read_text())["details_sha256"] != digest:
            raise ValueError(f"{directory}: Judge details_sha256 mismatch")
    return summary, details, digest


def base_budget_for(official_budget: int) -> int:
    return 128 if official_budget == 32 else official_budget


def evidence_metrics(expanded_set, evidence_sets):
    """按原评估以最高覆盖率选择一份标注，三个指标沿用同一份标注。"""
    if not evidence_sets:
        return None
    best = max(evidence_sets, key=lambda group: len(expanded_set.intersection(group)) / len(group))
    hits = len(expanded_set.intersection(best))
    return {
        "evidence_recall": hits / len(best),
        "evidence_precision": hits / len(expanded_set) if expanded_set else None,
        "all_evidence_recall": int(hits == len(best)),
    }


def adaptive_chunks(detail):
    selected = sorted({j for step in detail["adaptive_expand_expansions"] for j in step})
    if any(not 0 <= j < detail["num_chunks"] for j in selected):
        raise ValueError(f"invalid adaptive selection for {detail['id']}")
    return selected


def question_row(detail):
    row = paired_question(detail, detail["index"])
    for key in ("dataset", "task_type"):
        if key in detail:
            row[key] = detail[key]
    selected = adaptive_chunks(detail)
    row.update(adaptive_chunks=selected, k_expanded=len(selected),
               is_all_expanded=len(selected) == detail["num_chunks"], is_zero_expanded=not selected)
    return row


def check_ecr(detail, sample, expanded_set, config):
    ecr = qa_ecr(sample, expanded_set, config)
    if not math.isclose(ecr, detail["adaptive_expand_ecr"]):
        raise ValueError(f"adaptive ECR differs for {detail['id']}")
    return ecr


def raw_history(index, row, sample, tokenizer, config, max_tokens):
    if "history" in row:
        return row["history"]
    if row["source"] != "musique-dev-ext":
        return normalize_musique_row(row)["official_context"][0]
    enc = config.model.encoding
    order = qa_paragraph_order(
        row, tokenizer, max_tokens, config.seed + index, DISPERSION_RATIO, 0, enc.max_chunk_tokens,
    )
    text = render_ordered_paragraphs(row["paragraphs"], order)[0]
    rebuilt = chunk_text(text, tokenizer, max_chunk_tokens=enc.max_chunk_tokens,
                         min_chunk_tokens=enc.min_chunk_tokens)
    if len(rebuilt) != len(sample["chunks"]) or any(
        (a.char_start, a.char_end) != (b.char_start, b.char_end)
        for a, b in zip(rebuilt, sample["chunks"], strict=True)
    ):
        raise ValueError(f"reconstructed chunk spans differ for {row['id']}")
    return text


def iter_probe_batches(summary, details, indices, batch_size, device, checkpoint_override=None,
                       load_v331_model=True):
    """按原题号分卡。原文阅读器只重建输入，不分配记忆模型或预填 KV。"""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    inputs = summary["inputs"]
    args = argparse.Namespace(benchmark=summary["benchmark"], **inputs)
    args.batch_size = batch_size
    budgets = inputs["max_new_tokens"]
    if isinstance(budgets, dict):
        args.max_new_tokens = None

    model = None
    raw_tokenizer = None
    if not load_v331_model:
        # 选块坐标属于 #23。拼好原文后再由基座阅读器按自己的模板分词。
        # 主线程 raw_history 与 prefetch 后台线程分开持有 tokenizer 实例，避免 Rust fast tokenizer 争锁。
        config = checkpoint_config(summary)
        tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, local_files_only=True)
        raw_tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, local_files_only=True)
    elif checkpoint_override is not None:
        config = checkpoint_config(summary)
        model, tokenizer, stage_a, _ = load_eval_model(checkpoint_override, device, ("stage_a",))
        stage_a = with_fine_prefill(stage_a, loop=None, answer=inputs.get("fine_prefill_answer"))
        if (stage_a.seed != config.seed or stage_a.model_name_or_path != config.model_name_or_path
                or stage_a.model.encoding != config.model.encoding
                or stage_a.model.wrapping != config.model.wrapping
                or stage_a.model.lora != config.model.lora
                or stage_a.model.fine_prefill_answer != config.model.fine_prefill_answer):
            raise ValueError("Stage A and #23 reader settings differ")
        model.config = config = stage_a
    else:
        checkpoint = summary["checkpoint"]
        model, tokenizer, loaded, step = load_eval_model(checkpoint["path"], device, (checkpoint["stage"],))
        if step != checkpoint["step"]:
            raise ValueError("QA checkpoint step changed")
        config = with_fine_prefill(loaded, loop=inputs.get("fine_prefill_loop"),
                                   answer=inputs.get("fine_prefill_answer"))
        if inputs.get("router_rel_threshold") is not None:
            config = with_router_rel_threshold(config, inputs["router_rel_threshold"])
        model.config = config

    path = Path(args.data)
    if args.benchmark in DOCUMENT_FILES:
        if model is None:
            batches = document_sample_batches(args, path, config, tokenizer, rank, world, indices)
            work = ((batch, None) for batch in batches)
        else:
            work = document_batches(args, path, model, tokenizer, rank, world, indices)
    else:
        batches = musique_replay_batches(args, path, config, tokenizer, indices, rank, world)
        work = ((batch, None) for batch in batches)
    for batch, memories in work:
        for i, row, sample in batch:
            check_sample(details[i], row, sample)
            if isinstance(budgets, dict):
                if sample["max_new_tokens"] != budgets[row["dataset"]]:
                    raise ValueError(f"max_new_tokens differs for {row['dataset']}")
            else:
                sample["max_new_tokens"] = budgets
            if model is None:
                row["history"] = raw_history(i, row, sample, raw_tokenizer, config, args.max_tokens)
        if len({s["max_new_tokens"] for _, _, s in batch}) != 1:
            raise ValueError("mixed generation budgets in one batch")
        if model is not None and memories is None:
            samples = [s for _, _, s in batch]
            coarse = model.encode_chunks_batch([s["chunks"] for s in samples])
            memories = model.prefill_memory_batch(samples, coarse)
            del coarse
        yield model, tokenizer, batch, memories
        del memories


def decode_view(model, tokenizer, batch, memories, expanded_sets, view):
    inputs = [
        {key: sample[key] for key in ("chunks", "system_ids", "question_ids")}
        for _, _, sample in batch
    ]
    # s_chain 的后续块依赖此前的整段前缀。不同条件只共享粗 KV。
    answers = model.generate_from_memories(
        [m.without_expanded() for m in memories], inputs, batch[0][2]["max_new_tokens"],
        expanded_sets=expanded_sets,
    )
    eos = model._stop_token_ids()
    scores = []
    for (_, row, _), answer in zip(batch, answers, strict=True):
        refs = row["references"] if "references" in row else [row["answer"], *row.get("answer_aliases", [])]
        scores.append(score_prediction(tokenizer, refs, *answer, eos, view,
                                       source=row["source"], category=row.get("category")))
    return scores


def _strata(rows, task, judge):
    views = TASK_VIEWS[task]
    topk = task == "probe_r0_topk"
    partial = [r for r in rows if r["k_expanded"] < r["num_chunks"]]
    groups = {
        "all": rows, "non_all_expanded": partial,
        "all_expanded": [r for r in rows if r["k_expanded"] == r["num_chunks"]],
    }
    if topk:
        groups["exact_set_match"] = [r for r in partial if r["exact_set_match"]]
        groups["changed_set"] = [r for r in partial if not r["exact_set_match"]]
    strata = {}
    for name, group in groups.items():
        count = len(group)
        total = len(partial) if name in ("exact_set_match", "changed_set") else len(rows)
        stats = dict(samples=count, count=count, total=total, ratio=count / total if total else None)
        if topk:
            stats.update(overlap_ratio=mean(group, "overlap_ratio"), jaccard=mean(group, "jaccard"))
        if judge:
            for view in views:
                stats[f"{view}_judge_acc"] = mean(group, f"{view}_judge_correct")
            stats["paired"] = {}
            for left, right in _PAIRS[task]:
                delta = [r[f"{left}_judge_correct"] - r[f"{right}_judge_correct"] for r in group]
                stats["paired"][f"{left}-{right}"] = {
                    "gains": delta.count(1), "losses": delta.count(-1),
                    "delta": sum(delta) / count if count else None,
                }
        else:
            for view in views:
                for metric in ("f1", "em", "ecr"):
                    key = f"{view}_{metric}"
                    if metric != "em" or key in rows[0]:
                        stats[key] = mean(group, key)
                if topk:
                    selection = "r0_topk" if view == "r0_topk" else "adaptive"
                    for metric in EVIDENCE_METRICS:
                        stats[f"{view}_{metric}"] = mean(group, f"{selection}_{metric}")
        strata[name] = stats
    return strata


def stratified_summary(rows, task, benchmark, judge=False):
    """非全展开以全集为分母，集合相同和变化均以非全展开为分母。"""
    strata = _strata(rows, task, judge)
    result = {"overall": strata["all"], "strata": strata}
    if judge:
        result["paired"] = strata["all"]["paired"]
    if benchmark == "longbench_qa":
        # 与正式 QA 一致，各层只对有样本的子集等权平均。分层占比包含分子为零的子集。
        groups = summarize_qa_groups(rows, lambda group: group)["by_group"]
        by_group = {}
        for subset, group in groups.items():
            grouped = _strata(group, task, judge)
            by_group[subset] = {**grouped["all"], "strata": grouped}
        macro = {}
        for name, overall in strata.items():
            values = {k: v["strata"][name] for k, v in by_group.items()}
            stats = macro_qa_summary(values, TASK_VIEWS[task], judge=judge)
            for key in ("ratio", "overlap_ratio", "jaccard"):
                if key in overall:
                    stats[key] = mean(values.values(), key)
            if judge:
                stats["paired"] = {
                    pair: {**counts, "delta": mean([g["paired"][pair] for g in values.values()], "delta")}
                    for pair, counts in overall["paired"].items()
                }
            macro[name] = stats
        result.update(by_group=by_group, macro={**macro["all"], "strata": macro})
    return result


def add_probe_arguments(parser):
    parser.add_argument("--source", type=Path, required=True, help="#23 的单个 QA 评估目录")
    parser.add_argument("--run-dir", type=Path, required=True, help="独立探针目录")
    parser.add_argument("--batch-size", type=positive_int, default=8, help="每卡批量，默认 %(default)s")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="仅补齐同一计划中未完成的题目")


def run_probe(args, task, module_name, argv, passes, extra=None, validate=None, merge=None):
    """父进程或 torchrun 的 rank 0 持锁，每轮只分发尚未完成的原始题号。"""
    started = time.monotonic()
    directory = args.run_dir.expanduser().resolve()
    source = args.source.expanduser().resolve()
    summary, details, digest = load_source(source)
    if summary["task"] != "qa" or summary["checkpoint"]["stage"] != "stage_b":
        raise ValueError("expected a Stage B QA evaluation")
    if validate is not None:
        validate(summary, details, digest)
    extra = extra or {}
    sources = [source, summary["checkpoint"]["path"], summary["inputs"]["data"]]
    sources.extend(extra[k] for k in ("exp1_dir", "stage_a_checkpoint", "base_model_path") if k in extra)
    protect_output(directory, sources)
    plan = {
        "task": task, "source": str(source), "views": list(TASK_VIEWS[task]),
        "source_sha256": digest,
        **{k: summary[k] for k in ("benchmark", "inputs", "checkpoint", "config")}, **extra,
    }
    stable = {k: v for k, v in plan.items() if k != "base_batch_size"}
    # 单次重放直接使用 batches/。双阅读器各有独立的 collect_replay 计划和批次目录。
    paths = {name: directory if name == "batches" else directory / name for name in passes}

    def _evaluate_body(device):
        distributed = dist.is_initialized() and dist.get_world_size() > 1
        primary = not distributed or dist.get_rank() == 0

        def dispatch(job):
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
                    if primary and (saved == len(batch) or saved // 100 > (saved - len(batch)) // 100):
                        print(f"[{task}] {name} rank=0 saved={saved} elapsed={time.monotonic()-started:.1f}s",
                              flush=True)
            if distributed:
                dist.barrier()
            return True

        if not primary:
            while dispatch(None):
                pass
            return

        with evaluation_lock(directory / "probe", "probe", "run"):
            print(f"[{task}] {summary['inputs']['dataset_id']} {source} -> {directory}", flush=True)
            completed = directory / "summary.json"
            if completed.exists():
                previous = json.loads(completed.read_text())
                if not args.resume or not (directory / "details.jsonl").is_file():
                    raise FileExistsError(f"probe output exists: {directory}")
                if any(previous.get(k) != v for k, v in stable.items()):
                    raise ValueError("source or plan changed since replay")
                print(f"[{task}] already complete samples={len(details)}", flush=True)
                dispatch(None)
                return
            allowed = {".locks", "tmp"}
            if args.resume:
                allowed.update({"plan.json", "batches"} if merge is None else passes)
                allowed.update({"details.jsonl", "details.jsonl.tmp", "summary.json.tmp"})
            if any(p.name not in allowed for p in directory.iterdir()):
                raise FileExistsError(f"choose an empty probe directory or --resume: {directory}")

            results = {}
            for name, path in paths.items():
                path.mkdir(exist_ok=True)
                step = {**stable, "selection": name, "batch_size": (
                    args.base_batch_size if name == "batches_base" else args.batch_size
                )}
                resume = args.resume and (path / "plan.json").exists()
                if not resume and (path / "batches").exists():
                    raise ValueError(f"missing replay plan in {path}")
                results[name] = collect_replay(
                    path, step, set(range(len(details))), resume,
                    lambda: dispatch((name, step["pending"])), summary,
                )
            dispatch(None)
            if merge is None:
                rows = [{"index": i, **results["batches"][i]} for i in range(len(details))]
            else:
                rows = merge(details, results)
            result = {**plan, "batch_size": args.batch_size,
                      **stratified_summary(rows, task, summary["benchmark"])}
            if merge is None:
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
            _evaluate_body(device)
        except BaseException:
            if dist.is_initialized():
                # 绕开 run_on_devices 的 finally: destroy_process_group()，避免与对端 barrier 互锁。
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
                os._exit(1)
            raise

    forward = sys.argv[1:] if argv is None else list(argv)
    if torch.device(args.device).type == "cuda" and "WORLD_SIZE" not in os.environ:
        # torchrun 在 TMPDIR 创建 torchelastic 日志。仅改变本次启动及其子进程的环境。
        temporary = directory / "tmp"
        temporary.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=temporary) as tmp:
            previous = os.environ.get("TMPDIR")
            os.environ["TMPDIR"] = tmp
            try:
                run_on_devices(args.device, module_name, forward, evaluate)
            finally:
                if previous is None:
                    del os.environ["TMPDIR"]
                else:
                    os.environ["TMPDIR"] = previous
        if not any(temporary.iterdir()):
            temporary.rmdir()
    else:
        run_on_devices(args.device, module_name, forward, evaluate)
    return directory
