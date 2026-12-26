"""独立评估 Stage 0、A、B、C 的问答表现，支持在 Stage B、C 对比停机策略。"""

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, replace
from functools import partial
from html import escape
from itertools import chain, islice
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from benchmarks.chat_api import resolve_credentials
from benchmarks.judge_launch import add_judge_arguments
from benchmarks.judge_pool import DEFAULT_CONCURRENCY
from benchmarks.musique.data import SPLIT_FILES, official_context
from benchmarks.qa_extension import (
    ContextBudgetError, atomic_output, extract_native_qa, read_qa_rows, write_row,
)
from benchmarks.qa_extension.pool import DISPERSION_RATIO, MAX_CONTEXT_TOKENS
from benchmarks.qasper.evaluate import answer_type_groups
from benchmarks.scoring import score_locomo
from benchmarks.vendor.qasper import score_answer as score_qasper
from latent_working_memory.v3_1_1.io import write_json

from ..chunking import chunk_text, honest_ecr
from ..config import FINE_PREFILL_MODES
from ..preparation.records import batches, prefetch
from ..scoring import score_answer, summarize_qa_groups
from ..training.samples import pack_qa, qa_sample_from_chunks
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
from .halting_grid import DEFAULT_THRESHOLDS, print_grid, round_statistics, round_views, summarize_grid
from .judge import VIEW_ORDER, score_qa_run
from .qa_documents import DOCUMENT_FILES, document_batches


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
    _, supports, hops, _ = extract_native_qa(row, "musique")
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


def _score_prediction(tokenizer, references, generated, logps, margins, eos_ids, prefix, source="musique", category=None):
    content_len = len(generated)
    while content_len and generated[content_len - 1] in eos_ids:
        content_len -= 1
    prediction = tokenizer.decode(generated[:content_len], skip_special_tokens=True).strip()
    if source == "locomo":
        scores = {f"{prefix}_f1": score_locomo(prediction, references[0], category)}
    elif source == "qasper":
        f1, kind = score_qasper(prediction, references)
        scores = {f"{prefix}_f1": f1, f"{prefix}_answer_type": kind}
    else:
        f1, em = score_answer(prediction, references)
        scores = {f"{prefix}_f1": f1, f"{prefix}_em": em}
    if content_len:
        confidence = math.exp(sum(logps[:content_len]) / content_len)
        margin = min(margins[:content_len])
    else:
        confidence = margin = 0.0
    return {
        f"{prefix}_prediction": prediction,
        **scores,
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


def _prepare_musique(item, tokenizer, config, max_tokens):
    index, row = item
    row = _normalize_qa_row(row)
    if "official_context" in row:
        text, spans = row["official_context"]
        enc = config.model.encoding
        chunks = chunk_text(
            text, tokenizer, max_chunk_tokens=enc.max_chunk_tokens, min_chunk_tokens=enc.min_chunk_tokens,
        )
        length = sum(len(chunk.token_ids) for chunk in chunks)
        if length > max_tokens:
            raise ContextBudgetError(
                f"{row['id']}: official MuSiQue context ({length}) exceeds --max-tokens {max_tokens}"
            )
        sample = qa_sample_from_chunks(row, tokenizer, config, chunks, spans)
    else:
        sample = pack_qa(
            row, tokenizer, config, max_tokens,
            seed=config.seed + index, dispersion_ratio=DISPERSION_RATIO,
        )
    if "official_context" in row or row["source"] == "musique-dev-ext":
        # 两种 MuSiQue 输入同一题均只有一组支撑段。
        sample["evidence_sets"] = [sorted(sample["evidence"])] if sample["evidence"] else []
    return index, row, sample


def musique_batches(shard, args, tokenizer, config):
    prepare = partial(_prepare_musique, tokenizer=tokenizer, config=config, max_tokens=args.max_tokens)
    window = max(args.batch_size * 4, 16)
    for packed in batches(prefetch(shard, prepare, window), window):
        yield from batches(sorted(packed, key=lambda item: len(item[2]["chunks"])), args.batch_size)


def add_expansion_metrics(detail, view, result):
    trace = result["expansions"]
    selected = set(chain.from_iterable(trace))
    # 多份独立标注择覆盖率最高的一组，精确率也使用同一组。
    choices = detail.get("evidence_sets", [detail["evidence_chunks"]] if detail["evidence_chunks"] else [])
    best = max(choices, key=lambda group: len(selected.intersection(group)) / len(group), default=())
    hits = len(selected.intersection(best))
    detail[f"{view}_ecr"] = result["ecr"]
    detail[f"{view}_expansions"] = trace
    detail[f"{view}_evidence_recall"] = hits / len(best) if best else None
    detail[f"{view}_evidence_precision"] = hits / len(selected) if selected and best else None
    detail[f"{view}_all_evidence_recall"] = int(hits == len(best)) if best else None
    detail[f"{view}_halt_probs"] = result["halt_probs"]
    detail[f"{view}_stop_reason"] = result["stop_reason"]


def _evaluate_qa_batch(model, tokenizer, batch, max_new_tokens, halt_policies=None, halting_grid=False, prepared=None):
    samples = [sample for _, _, sample in batch]
    if prepared is None:
        coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
    eos_ids = model._stop_token_ids()
    stage = model.config.stage
    adaptive = {}
    expanded_sets = [set(sample["evidence"]) for sample in samples]
    expand_indices = [k for k, expanded in enumerate(expanded_sets) if expanded]
    if stage in _ADAPTIVE_STAGES or (stage == "stage_a" and prepared is not None):
        # 自主决策只看上下文和问题。真值展开最后执行，避免提前填入原文 KV。
        inputs = [
            {key: sample[key] for key in ("chunks", "system_ids", "question_ids")}
            for sample in samples
        ]
        if prepared is None:
            memories = model.prefill_memory_batch(inputs, coarse)
            del coarse
        else:
            memories = prepared
        if halting_grid:
            trajectories = model.read_loop_batch(memories, inputs, max_new_tokens, collect_rounds=True)
        elif halt_policies is None:
            decoded = model.generate_from_memories(memories, inputs, max_new_tokens)
            if stage in _ADAPTIVE_STAGES:
                adaptive["adaptive_expand"] = model.read_loop_batch(memories, inputs, max_new_tokens)
            gold_decoded = decoded.copy()
            if expand_indices:
                generated = model.generate_from_memories(
                    [memories[k] for k in expand_indices], [inputs[k] for k in expand_indices],
                    max_new_tokens, expanded_sets=[expanded_sets[k] for k in expand_indices],
                )
                for k, result in zip(expand_indices, generated, strict=True):
                    gold_decoded[k] = result
        else:
            # 各策略从空展开集合重新开始，串行复用粗 KV，首轮自动清除上一策略的原文 KV。
            for view, rounds in halt_policies.items():
                adaptive[view] = model.read_loop_batch(
                    memories, inputs, max_new_tokens, ignore_halt_rounds=rounds,
                )
        del memories
    else:
        generate = model.causal_generate_batch if stage == "stage0" else model.prefill_generate_batch
        if prepared is not None:
            coarse = prepared
        decoded = generate(samples, coarse, max_new_tokens)
        gold_decoded = decoded.copy()
        if expand_indices:
            expanded_decoded = generate(
                [samples[k] for k in expand_indices], [coarse[k] for k in expand_indices],
                max_new_tokens, expanded_sets=[expanded_sets[k] for k in expand_indices],
            )
            for k, result in zip(expand_indices, expanded_decoded, strict=True):
                gold_decoded[k] = result

    for k, (index, row, sample) in enumerate(batch):
        references = row["references"] if "references" in row else [row["answer"], *row.get("answer_aliases", [])]
        score = partial(_score_prediction, tokenizer, references, source=row["source"], category=row.get("category"))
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
        if "document_id" in row:
            detail.update(document_id=row["document_id"], group=row["group"])
        if "evidence_sets" in sample:
            detail["evidence_sets"] = sample["evidence_sets"]
        if halting_grid:
            trajectory = trajectories[k]
            for key in ("expansions", "halt_probs", "stop_reason"):
                detail[key] = trajectory[key]
            for r, (answer, ecr) in enumerate(trajectory["answers"]):
                view = f"round_{r}"
                detail.update(score(*answer, eos_ids, view))
                detail[f"{view}_ecr"] = ecr
            yield detail
            continue
        if halt_policies is None:
            detail.update(score(*decoded[k], eos_ids, "zero_expand"))
            detail["zero_expand_ecr"] = _qa_ecr(sample, set(), model.config)
            if evidence or "evidence_sets" not in sample:
                detail.update(score(*gold_decoded[k], eos_ids, "gold_expand"))
                detail["gold_expand_ecr"] = _qa_ecr(sample, evidence, model.config)
        for view, predictions in adaptive.items():
            result = predictions[k]
            detail.update(score(
                result["token_ids"], result["logps"], result["margins"],
                eos_ids, view,
            ))
            add_expansion_metrics(detail, view, result)
        yield detail


def _summarize_qa(rows, config, views, ignore_rounds=None):
    summary = {"samples": len(rows)}
    for view in views:
        eligible = [row for row in rows if f"{view}_prediction" in row]
        if view == "gold_expand" and ("adaptive_expand" in views or "evidence_sets" in rows[0]):
            summary["gold_expand_samples"] = len(eligible)
            summary["gold_expand_avg_expanded_chunks"] = (
                sum(len(row["evidence_chunks"]) for row in eligible) / len(eligible) if eligible else None
            )
        for metric in ("em", "f1", "confidence", "margin", "ecr"):
            key = f"{view}_{metric}"
            if metric != "em" or (eligible and key in eligible[0]):
                summary[key] = mean(eligible, key)
        if eligible and f"{view}_answer_type" in eligible[0]:
            summary[f"{view}_by_answer_type"] = answer_type_groups([
                {"score": row[f"{view}_f1"], "answer_type": row[f"{view}_answer_type"]}
                for row in eligible
            ])
        if f"{view}_expansions" not in rows[0]:
            continue
        for metric in ("evidence_recall", "evidence_precision", "all_evidence_recall"):
            key = f"{view}_{metric}"
            summary[key] = mean(rows, key)
            summary[f"{key}_samples"] = sum(row[key] is not None for row in rows)
        traces = [row[f"{view}_expansions"] for row in rows]
        rounds = [len(trace) for trace in traces]
        summary[f"{view}_avg_rounds"] = sum(rounds) / len(rows)
        summary[f"{view}_avg_expanded_chunks"] = sum(len(step) for trace in traces for step in trace) / len(rows)
        stops = list(zip(rounds, (row[f"{view}_stop_reason"] for row in rows), strict=True))
        summary[f"{view}_stop_counts"] = Counter(reason for _, reason in stops)
        summary[f"{view}_by_round"] = round_statistics(
            stops, config.model.expansion.max_rounds - 1, (ignore_rounds or {}).get(view, 0),
        )
    return summary


def with_router_rel_threshold(config, threshold):
    expansion = replace(config.model.expansion, router_rel_threshold=threshold)
    return replace(config, model=replace(config.model, expansion=expansion))


def with_fine_prefill(config, *, loop=None, answer=None):
    if loop is None and answer is None:
        return config
    model = replace(
        config.model,
        fine_prefill_loop=config.model.fine_prefill_loop if loop is None else loop,
        fine_prefill_answer=config.model.fine_prefill_answer if answer is None else answer,
    )
    # ExperimentConfig.__post_init__ 同时校验两处覆盖与 checkpoint 阶段的约束。
    return replace(config, model=model)


def _evaluate(args, checkpoint, data_path, output, output_id, device):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    started = time.perf_counter()
    if rank == 0:
        print(
            f"[eval-qa] start checkpoint={checkpoint} data={data_path} ranks={world} -> {output}",
            flush=True,
        )

    if args.benchmark == "musique":
        rows = islice(read_qa_rows(data_path), args.max_samples)
        first_row = next(rows, None)
        if first_row is None:
            raise ValueError(f"no QA samples in {data_path}")
        first_row = _normalize_qa_row(first_row)
        shard = islice(enumerate(chain((first_row,), rows)), rank, None, world)
    stages = _ADAPTIVE_STAGES if args.compare_halting or args.halting_grid else ("stage0", "stage_a", *_ADAPTIVE_STAGES)
    model, tokenizer, config, step = load_eval_model(
        checkpoint, device, allowed_stages=stages,
        config_override=partial(with_fine_prefill, loop=args.fine_prefill_loop, answer=args.fine_prefill_answer),
    )
    if args.router_rel_threshold is not None:
        if not model._has_latent_controller:
            raise ValueError("--router-rel-threshold requires a latent controller")
        config = with_router_rel_threshold(config, args.router_rel_threshold)
        model.config = config
    halt_policies = None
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

    # 每批写入逐题结果。各进程均完成后，才按输入顺序合并并发布汇总。
    if rank == 0:
        prepare_output_dir(output, [checkpoint, data_path], args.overwrite)
    if world > 1:
        dist.barrier()
    parts = [output / f"details.rank{i}.jsonl" for i in range(world)]
    window = max(args.batch_size * 4, 16)
    completed = 0
    with torch.inference_mode(), parts[rank].open("x", encoding="utf-8") as stream:
        if args.benchmark in DOCUMENT_FILES:
            work = document_batches(args, data_path, model, tokenizer, rank, world)
        else:
            work = ((batch, None) for batch in musique_batches(shard, args, tokenizer, config))
        for batch, prepared in work:
            options = {"prepared": prepared} if prepared is not None else {}
            for row in evaluate_batch(model, tokenizer, batch, args.max_new_tokens, **options):
                write_row(stream, row)
                completed += 1
            del prepared, options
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

    results = sorted(chain.from_iterable(map(read_qa_rows, parts)), key=lambda row: row["index"])
    if not results or any(row["index"] != i for i, row in enumerate(results)):
        raise ValueError("QA results must cover consecutive input indices")
    summary = base_summary(task, output_id, checkpoint, step, config, model, {
        "data": str(data_path),
        "max_samples": args.max_samples,
        "max_tokens": args.max_tokens,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "read_mode": read_mode,
    })
    summary["benchmark"] = args.benchmark
    # 记录显式覆盖，重放时先应用同一参数再核对 checkpoint。
    for name in ("router_rel_threshold", "fine_prefill_loop", "fine_prefill_answer"):
        if getattr(args, name) is not None:
            summary["inputs"][name] = getattr(args, name)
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
        summarize = partial(_summarize_qa, config=config, views=views, ignore_rounds=halt_policies)
        summary.update(summarize_qa_groups(results, summarize))

    with atomic_output(output / "details.jsonl") as stream:
        for row in results:
            write_row(stream, row)
    for part in parts:
        part.unlink()
    with atomic_output(output / "qualitative.md") as stream:
        stream.write("# QA 生成样例\n\n")
        for row in results:
            stream.write(f"### 样本 {row['index']}\n\n<pre>{escape(row['question'])}</pre>\n\n")
            references = "\n".join(ref["answer"] if isinstance(ref, dict) else ref for ref in row["references"])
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
                if f"{view}_prediction" not in row:
                    continue
                label = _VIEW_LABELS[view]
                prediction = escape(row[f"{view}_prediction"])
                stream.write(f"{label}生成\n\n<pre>{prediction}</pre>\n\n")
                if f"{view}_expansions" in row:
                    trace = " → ".join(map(str, row[f"{view}_expansions"]))
                    stream.write(f"证据块 {row['evidence_chunks']}，{label} {trace or '无'}（块号从 0 起）\n\n")
                if f"{view}_halt_probs" in row:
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
    parser.add_argument("--benchmark", choices=("musique", *DOCUMENT_FILES), default="musique")
    parser.add_argument("--data", help="原始文件路径，MuSiQue 扩长版指定 dev.jsonl")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-tokens", type=int, default=MAX_CONTEXT_TOKENS)
    parser.add_argument("--max-new-tokens", type=int, help="MuSiQue / LoCoMo / QASPER 默认 32 / 50 / 128")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--router-rel-threshold", type=float, help="覆盖自主展开的相对峰值阈值，范围 (0, 1]")
    parser.add_argument("--fine-prefill-loop", choices=FINE_PREFILL_MODES, help="覆盖决策轮的原文块预填策略")
    parser.add_argument("--fine-prefill-answer", choices=FINE_PREFILL_MODES, help="覆盖作答时的原文块预填策略")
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
    threshold = args.router_rel_threshold
    if threshold is not None and not (math.isfinite(threshold) and 0 < threshold <= 1):
        parser.error("--router-rel-threshold must be in (0, 1]")

    if args.max_new_tokens is None:
        args.max_new_tokens = {"musique": 32, "locomo": 50, "qasper": 128}[args.benchmark]
    if args.benchmark in DOCUMENT_FILES and (args.compare_halting or args.halting_grid):
        parser.error("--compare-halting and --halting-grid are MuSiQue diagnostics")
    run_judge = args.judge and os.environ.get("WORLD_SIZE") is None
    if run_judge and args.judge_provider is not None:
        resolve_credentials(args.judge_provider)
    checkpoint = resolve_checkpoint(args.checkpoint)
    default_path = DOCUMENT_FILES.get(args.benchmark, Path("data/benchmarks/musique") / SPLIT_FILES["dev"])
    data_path = Path(args.data or default_path).expanduser().resolve()
    output_id = args.output_id or {"locomo": "locomo", "qasper": "qasper_test"}.get(args.benchmark)
    if output_id is None:
        output_id = default_qa_output_id(data_path)
    if args.halting_grid:
        output_id = f"{validate_output_id(output_id)}_halting_grid"
    elif args.compare_halting:
        output_id = f"{validate_output_id(output_id)}_halting"
    output = run_distributed_evaluation(
        args, f"{__package__}.qa", argv, checkpoint, data_path, output_id, _evaluate,
    )
    if run_judge:
        score_qa_run(output, concurrency=args.judge_concurrency, judge_provider=args.judge_provider)
    return output


if __name__ == "__main__":
    main()
