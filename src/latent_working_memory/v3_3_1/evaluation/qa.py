"""独立评估 Stage 0、A、B、C 的问答表现，支持在 Stage B、C 对比停机策略。"""

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from functools import partial
from html import escape
from itertools import chain, islice
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from benchmarks.judge_launch import add_judge_arguments
from benchmarks.judge_pool import DEFAULT_CONCURRENCY
from benchmarks.musique.data import SPLIT_FILES, official_context
from latent_working_memory.v3_1_1.io import write_json

from ..chunking import chunk_text, honest_ecr
from ..preparation.qa_pool import _native
from ..preparation.records import atomic_output, batches, prefetch, read_rows, write_row
from ..scoring import score_answer, summarize_qa_groups
from ..training.samples import ContextBudgetError, chat_prompt, pack_qa, qa_context_chunks, qa_sample_from_chunks
from ._common import (
    add_common_arguments,
    base_summary,
    load_eval_model,
    mean,
    prepare_output_dir,
    resolve_checkpoint,
    run_distributed_evaluation,
    validate_output_id,
)
from .halting_grid import DEFAULT_THRESHOLDS, print_grid, round_views, summarize_grid
from .judge import VIEW_ORDER, score_qa_run


MAX_CONTEXT_TOKENS = 32768
FULL_CONTEXT_CHUNK_TOKENS = 512
DISPERSION_RATIO = 0.9
_ADAPTIVE_STAGES = ("stage_b", "stage_c")
_VIEW_LABELS = {
    "zero_expand": "零展开",
    "gold_expand": "真值展开",
    "adaptive_expand": "自主展开",
    "force_first": "强制首轮展开",
    "ignore_halt": "全程忽略停机头",
}


def default_qa_output_id(data_path: str | Path) -> str:
    path = Path(data_path).expanduser().resolve()
    if path.name == SPLIT_FILES["dev"]:
        return "musique_dev"
    if path.stem.casefold() in {"qa", "train", "dev", "test"}:
        return validate_output_id(path.parent.name)
    return validate_output_id(path.stem)


def _normalize_qa_row(row):
    if "supporting_indices" in row:
        return row
    paragraphs = row.get("paragraphs")
    if not (
        isinstance(paragraphs, list)
        and paragraphs
        and all(isinstance(p, dict) and "paragraph_text" in p and "is_supporting" in p for p in paragraphs)
    ):
        raise ValueError(f"{row.get('id', '<unknown>')}: unsupported QA row format")
    if row.get("answerable") is False:
        raise ValueError(f"{row.get('id', '<unknown>')}: unanswerable MuSiQue question")
    context = official_context(paragraphs)
    _, supports, hops, _ = _native(row, "musique")
    return {
        "id": str(row["id"]),
        "source": str(row.get("source") or "musique"),
        "question": row["question"],
        "answer": row["answer"],
        "answer_aliases": list(row.get("answer_aliases") or []),
        "official_context": context,
        "supporting_indices": supports,
        "hop_order": hops,
    }


def extended_context_qa_ids(row, tokenizer, index, seed=42):
    """扩长版按原始零基行号排段，返回系统提示与全文前缀、问题后缀。"""
    chunks, _ = qa_context_chunks(
        row, tokenizer, MAX_CONTEXT_TOKENS, seed + index, DISPERSION_RATIO,
        max_chunk_tokens=FULL_CONTEXT_CHUNK_TOKENS,
    )
    prompt = chat_prompt(tokenizer, row["question"])
    prefix = prompt["system_ids"]
    for chunk in chunks:
        prefix.extend(chunk.token_ids)
    return prefix, prompt["question_ids"]


def _score_prediction(tokenizer, references, generated, logps, margins, eos_ids, prefix):
    content_len = len(generated)
    while content_len and generated[content_len - 1] in eos_ids:
        content_len -= 1
    prediction = tokenizer.decode(generated[:content_len], skip_special_tokens=True).strip()
    f1, em = score_answer(prediction, references)
    if content_len:
        confidence = math.exp(sum(logps[:content_len]) / content_len)
        margin = min(margins[:content_len])
    else:
        confidence = margin = 0.0
    return {
        f"{prefix}_prediction": prediction,
        f"{prefix}_f1": f1,
        f"{prefix}_em": em,
        f"{prefix}_confidence": confidence,
        f"{prefix}_margin": margin,
    }


def _qa_ecr(sample, expanded, config):
    chunks = sample["chunks"]
    if not chunks:
        return None
    wrapping = config.model.wrapping
    # Stage 0 每段连续粗块各有一对边界，Block Attention 只包裹整个混合视图。
    spans = 1
    if config.stage == "stage0":
        spans = sum(j not in expanded and (j == 0 or j - 1 in expanded) for j in range(len(chunks)))
    return honest_ecr(
        chunks, expanded, coarse_tokens=config.model.coarse_unit_tokens,
        extra_tokens=len(sample["system_ids"]) + 2 * spans * int(wrapping.wrap_memory),
        wrap_fine=bool(wrapping.wrap_fine),
    )


def _evaluate_qa_batch(model, tokenizer, batch, max_new_tokens, halt_policies=None, halting_grid=False):
    samples = [sample for _, _, sample in batch]
    coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
    eos_ids = model._stop_token_ids()
    stage = model.config.stage
    adaptive = {}
    expanded_sets = [set(sample["evidence"]) for sample in samples]
    if stage in _ADAPTIVE_STAGES:
        # 自主决策只看上下文和问题。真值展开最后执行，避免提前填入原文 KV。
        inputs = [
            {key: sample[key] for key in ("chunks", "system_ids", "question_ids")}
            for sample in samples
        ]
        memories = model.prefill_memory_batch(inputs, coarse)
        del coarse
        if halting_grid:
            trajectories = model.read_loop_batch(memories, inputs, max_new_tokens, collect_rounds=True)
        elif halt_policies is None:
            decoded = model.generate_from_memories(memories, inputs, max_new_tokens)
            adaptive["adaptive_expand"] = model.read_loop_batch(memories, inputs, max_new_tokens)
            gold_decoded = model.generate_from_memories(
                memories, inputs, max_new_tokens, expanded_sets=expanded_sets,
            )
        else:
            # 各策略从空展开集合重新开始，串行复用粗 KV，首轮自动清除上一策略的原文 KV。
            for view, rounds in halt_policies.items():
                adaptive[view] = model.read_loop_batch(
                    memories, inputs, max_new_tokens, ignore_halt_rounds=rounds,
                )
        del memories
    else:
        generate = model.causal_generate_batch if stage == "stage0" else model.prefill_generate_batch
        decoded = generate(samples, coarse, max_new_tokens)
        expand_indices = [k for k, expanded in enumerate(expanded_sets) if expanded]
        gold_decoded = decoded.copy()
        if expand_indices:
            expanded_decoded = generate(
                [samples[k] for k in expand_indices], [coarse[k] for k in expand_indices],
                max_new_tokens, expanded_sets=[expanded_sets[k] for k in expand_indices],
            )
            for k, result in zip(expand_indices, expanded_decoded, strict=True):
                gold_decoded[k] = result

    for k, (index, row, sample) in enumerate(batch):
        references = [row["answer"], *row.get("answer_aliases", [])]
        evidence = expanded_sets[k]
        detail = {
            "index": index,
            "id": row["id"],
            "source": row["source"],
            "question": row["question"],
            "references": references,
            "num_chunks": len(sample["chunks"]),
            "evidence_chunks": sorted(evidence),
        }
        if halting_grid:
            trajectory = trajectories[k]
            for key in ("expansions", "halt_probs", "stop_reason"):
                detail[key] = trajectory[key]
            for r, (answer, ecr) in enumerate(trajectory["answers"]):
                view = f"round_{r}"
                detail.update(_score_prediction(tokenizer, references, *answer, eos_ids, view))
                detail[f"{view}_ecr"] = ecr
            yield detail
            continue
        if halt_policies is None:
            detail.update(_score_prediction(tokenizer, references, *decoded[k], eos_ids, "zero_expand"))
            detail.update(_score_prediction(tokenizer, references, *gold_decoded[k], eos_ids, "gold_expand"))
            detail["zero_expand_ecr"] = _qa_ecr(sample, set(), model.config)
            detail["gold_expand_ecr"] = _qa_ecr(sample, evidence, model.config)
        for view, predictions in adaptive.items():
            result = predictions[k]
            detail.update(_score_prediction(
                tokenizer, references, result["token_ids"], result["logps"], result["margins"],
                eos_ids, view,
            ))
            trace = result["expansions"]
            selected = set(chain.from_iterable(trace))
            hits = len(selected & evidence)
            detail[f"{view}_ecr"] = result["ecr"]
            detail[f"{view}_expansions"] = trace
            detail[f"{view}_evidence_recall"] = hits / len(evidence) if evidence else None
            detail[f"{view}_evidence_precision"] = hits / len(selected) if selected else None
            detail[f"{view}_all_evidence_recall"] = int(evidence <= selected) if evidence else None
            if halt_policies is not None:
                detail[f"{view}_halt_probs"] = result["halt_probs"]
                detail[f"{view}_stop_reason"] = result["stop_reason"]
        yield detail


def _summarize_qa(rows, config, views):
    summary = {"samples": len(rows)}
    for view in views:
        for metric in ("em", "f1", "confidence", "margin", "ecr"):
            key = f"{view}_{metric}"
            summary[key] = mean(rows, key)
        if f"{view}_expansions" not in rows[0]:
            continue
        for metric in ("evidence_recall", "evidence_precision", "all_evidence_recall"):
            key = f"{view}_{metric}"
            summary[key] = mean(rows, key)
        traces = [row[f"{view}_expansions"] for row in rows]
        rounds = [len(trace) for trace in traces]
        # 最后一轮决策强制作答，最多有 max_rounds - 1 轮实际展开。
        summary[f"{view}_avg_rounds"] = sum(rounds) / len(rows)
        summary[f"{view}_avg_expanded_chunks"] = sum(len(step) for trace in traces for step in trace) / len(rows)
        summary[f"{view}_zero_round_rate"] = rounds.count(0) / len(rows)
        summary[f"{view}_max_round_rate"] = rounds.count(config.model.expansion.max_rounds - 1) / len(rows)
        if f"{view}_stop_reason" in rows[0]:
            reasons = [row[f"{view}_stop_reason"] for row in rows]
            summary[f"{view}_stop_counts"] = Counter(reasons)
            summary[f"{view}_first_halt_rate"] = sum(
                reason == "m9" and n == 0 for reason, n in zip(reasons, rounds, strict=True)
            ) / len(rows)
    return summary


def _evaluate(args, checkpoint, data_path, output, output_id, device):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    started = time.perf_counter()
    if rank == 0:
        print(
            f"[eval-qa] start checkpoint={checkpoint} data={data_path} ranks={world} -> {output}",
            flush=True,
        )

    rows = islice(read_rows(data_path), args.max_samples)
    first_row = next(rows, None)
    if first_row is None:
        raise ValueError(f"no QA samples in {data_path}")
    first_row = _normalize_qa_row(first_row)
    stages = _ADAPTIVE_STAGES if args.compare_halting or args.halting_grid else ("stage0", "stage_a", *_ADAPTIVE_STAGES)
    model, tokenizer, config, step = load_eval_model(checkpoint, device, allowed_stages=stages)
    if args.halting_grid:
        task = "qa_halting_grid"
        evaluate_batch = partial(_evaluate_qa_batch, halting_grid=True)
    elif args.compare_halting:
        task = "qa_halting"
        halt_policies = {
            "adaptive_expand": 0,
            "force_first": 1,
            "ignore_halt": config.model.expansion.max_rounds - 1,
        }
        views = tuple(halt_policies)
        evaluate_batch = partial(_evaluate_qa_batch, halt_policies=halt_policies)
    else:
        task = "qa"
        views = VIEW_ORDER if config.stage in _ADAPTIVE_STAGES else VIEW_ORDER[:2]
        evaluate_batch = _evaluate_qa_batch
    read_mode = "causal" if config.stage == "stage0" else "block_prefill"
    indexed_rows = enumerate(chain((first_row,), rows))
    shard = islice(indexed_rows, rank, None, world)

    def prepare(item):
        index, row = item
        row = _normalize_qa_row(row)
        if "official_context" in row:
            text, spans = row["official_context"]
            enc = config.model.encoding
            chunks = chunk_text(
                text, tokenizer, max_chunk_tokens=enc.max_chunk_tokens, min_chunk_tokens=enc.min_chunk_tokens,
            )
            length = sum(len(chunk.token_ids) for chunk in chunks)
            if length > args.max_tokens:
                raise ContextBudgetError(
                    f"{row['id']}: official MuSiQue context ({length}) exceeds --max-tokens {args.max_tokens}"
                )
            sample = qa_sample_from_chunks(row, tokenizer, config, chunks, spans)
        else:
            sample = pack_qa(
                row, tokenizer, config, args.max_tokens,
                seed=config.seed + index, dispersion_ratio=DISPERSION_RATIO,
            )
        return index, row, sample

    # 每批写入逐题结果。各进程均完成后，才按输入顺序合并并发布汇总。
    if rank == 0:
        prepare_output_dir(output, [checkpoint, data_path], args.overwrite)
    if world > 1:
        dist.barrier()
    parts = [output / f"details.rank{i}.jsonl" for i in range(world)]
    window = max(args.batch_size * 4, 16)
    completed = 0
    with torch.inference_mode(), parts[rank].open("x", encoding="utf-8") as stream:
        for packed in batches(prefetch(shard, prepare, window), window):
            packed.sort(key=lambda item: len(item[2]["chunks"]))
            for batch in batches(packed, args.batch_size):
                for row in evaluate_batch(model, tokenizer, batch, args.max_new_tokens):
                    write_row(stream, row)
                    completed += 1
                stream.flush()
                if rank == 0 and (completed == len(batch) or completed % window == 0):
                    peak = ""
                    if device.type == "cuda":
                        peak = f" peak={torch.cuda.max_memory_allocated(device) / 1024**3:.2f}GiB"
                    print(
                        f"[eval-qa] rank=0 samples={completed} batch={len(batch)}"
                        f"{peak} elapsed={time.perf_counter() - started:.1f}s", flush=True,
                    )
    if world > 1:
        dist.barrier()
    if rank != 0:
        return

    results = sorted(chain.from_iterable(map(read_rows, parts)), key=lambda row: row["index"])
    if any(row["index"] != i for i, row in enumerate(results)):
        raise ValueError("QA results must cover consecutive input indices")
    summary = base_summary(task, output_id, checkpoint, step, config, model, {
        "data": str(data_path),
        "max_samples": args.max_samples,
        "max_tokens": args.max_tokens,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "read_mode": read_mode,
    })
    if args.compare_halting:
        summary["inputs"]["ignore_halt_rounds"] = halt_policies
    if config.stage in _ADAPTIVE_STAGES:
        summary["config"]["expansion"] = asdict(config.model.expansion)
    if config.training.online_gain:
        summary["config"]["halt_supervision"] = config.training.objective.halt_supervision
    if config.training.continuous_gain:
        summary["config"]["halt_expand_cost"] = config.training.objective.halt_expand_cost
        summary["config"]["qa_source_ratios"] = config.training.data.qa_source_ratios
    if config.stage == "stage_c":
        summary["config"]["attribution_control"] = config.training.objective.attribution_control
    if args.halting_grid:
        summary["inputs"]["thresholds"] = sorted({*DEFAULT_THRESHOLDS, config.model.expansion.halt_threshold})
        summary.update(summarize_grid(results, summary))
        print_grid(summary["overall"])
    else:
        summary.update(summarize_qa_groups(results, partial(_summarize_qa, config=config, views=views)))

    with atomic_output(output / "details.jsonl") as stream:
        for row in results:
            write_row(stream, row)
    for part in parts:
        part.unlink()
    with atomic_output(output / "qualitative.md") as stream:
        stream.write("# QA 生成样例\n\n")
        for row in results:
            stream.write(f"### 样本 {row['index']}\n\n<pre>{escape(row['question'])}</pre>\n\n")
            references = "\n".join(row["references"])
            stream.write(f"参考\n\n<pre>{escape(references)}</pre>\n\n")
            if args.halting_grid:
                stream.write(f"证据块 {row['evidence_chunks']}，终止原因 {row['stop_reason']}\n\n")
                for r, view in enumerate(round_views(len(row["expansions"]) + 1)):
                    added = row["expansions"][r - 1] if r else []
                    prob = f"{row['halt_probs'][r]:.4f}" if r < len(row["halt_probs"]) else "—"
                    stream.write(
                        f"R{r} 新增块 {added}，M9 {prob}，ECR {row[f'{view}_ecr']:.2f}\n\n"
                        f"<pre>{escape(row[f'{view}_prediction'])}</pre>\n\n"
                    )
                continue
            for view in views:
                label = _VIEW_LABELS[view]
                prediction = escape(row[f"{view}_prediction"])
                stream.write(f"{label}生成\n\n<pre>{prediction}</pre>\n\n")
                if f"{view}_expansions" in row:
                    trace = " → ".join(map(str, row[f"{view}_expansions"]))
                    stream.write(f"证据块 {row['evidence_chunks']}，{label} {trace or '无'}（块号从 0 起）\n\n")
                if args.compare_halting:
                    probs = " → ".join(f"{p:.3f}" for p in row[f"{view}_halt_probs"])
                    stream.write(f"M9 停机概率 {probs or '无'}，结束原因 {row[f'{view}_stop_reason']}\n\n")
    write_json(output / "summary.json", summary)
    print(
        f"[eval-qa] done samples={len(results):,} saved={output} ({time.perf_counter() - started:.1f}s)",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--data", required=True)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-tokens", type=int, default=MAX_CONTEXT_TOKENS)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compare-halting", action="store_true",
        help="仅对比正常停机、强制首轮展开和全程忽略停机头，结果目录追加 _halting",
    )
    mode.add_argument(
        "--halting-grid", action="store_true",
        help="在同一自主展开轨迹上对比停机阈值与展开轮数上限，结果目录追加 _halting_grid",
    )
    add_judge_arguments(parser)
    parser.add_argument("--judge-concurrency", type=int, default=DEFAULT_CONCURRENCY)
    args = parser.parse_args(argv)
    for option in ("max_samples", "max_tokens", "max_new_tokens", "batch_size", "judge_concurrency"):
        value = getattr(args, option)
        if value is not None and value < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")

    checkpoint = resolve_checkpoint(args.checkpoint)
    data_path = Path(args.data).expanduser().resolve()
    output_id = args.output_id if args.output_id is not None else default_qa_output_id(data_path)
    if args.halting_grid:
        output_id = f"{validate_output_id(output_id)}_halting_grid"
    elif args.compare_halting:
        output_id = f"{validate_output_id(output_id)}_halting"
    output = run_distributed_evaluation(
        args, f"{__package__}.qa", argv, checkpoint, data_path, output_id, _evaluate,
    )
    if args.judge and os.environ.get("WORLD_SIZE") is None:
        score_qa_run(output, concurrency=args.judge_concurrency)
    return output


if __name__ == "__main__":
    main()
