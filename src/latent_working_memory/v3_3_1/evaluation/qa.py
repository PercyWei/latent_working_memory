"""独立评估 Stage 0、A、B 的零展开、真值展开和自主循环问答。"""

import argparse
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
from latent_working_memory.v3_1_1.io import write_json

from ..chunking import honest_ecr
from ..preparation.qa_pool import _native
from ..preparation.records import atomic_output, batches, prefetch, read_rows, write_row
from ..scoring import score_answer, summarize_qa_groups
from ..training.samples import pack_qa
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
from .judge import VIEW_ORDER, score_qa_run


def default_qa_output_id(data_path: str | Path) -> str:
    path = Path(data_path).expanduser().resolve()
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
    normalized_paragraphs, supports, hops, _ = _native(row, "musique")
    return {
        "id": str(row["id"]),
        "source": str(row.get("source") or "musique"),
        "question": row["question"],
        "answer": row["answer"],
        "answer_aliases": list(row.get("answer_aliases") or []),
        "paragraphs": normalized_paragraphs,
        "native_paragraph_count": len(normalized_paragraphs),
        "supporting_indices": supports,
        "hop_order": hops,
    }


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


def _evaluate_qa_batch(model, tokenizer, batch, max_new_tokens):
    samples = [sample for _, _, sample in batch]
    coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
    eos_ids = model._stop_token_ids()
    stage = model.config.stage
    model_config = model.config.model
    if stage == "stage0":
        decoded = model.causal_generate_batch(samples, coarse, max_new_tokens)
    elif stage == "stage_b":
        # 自主决策只看上下文和问题。真值展开最后执行，避免提前填入原文 KV。
        inputs = [
            {key: sample[key] for key in ("chunks", "system_ids", "question_ids")}
            for sample in samples
        ]
        memories = model.prefill_memory_batch(inputs, coarse)
        del coarse
        decoded = model.generate_from_memories(memories, inputs, max_new_tokens)
        adaptive = model.read_loop_batch(memories, inputs, max_new_tokens)
        expanded_sets = [set(sample["evidence"]) for sample in samples]
        gold_decoded = model.generate_from_memories(
            memories, inputs, max_new_tokens, expanded_sets=expanded_sets,
        )
        del memories
    else:
        decoded = model.prefill_generate_batch(samples, coarse, max_new_tokens)
        expanded_sets = [set(sample["evidence"]) for sample in samples]
        expand_indices = [k for k, expanded in enumerate(expanded_sets) if expanded]
        gold_decoded = decoded.copy()
        if expand_indices:
            expanded_decoded = model.prefill_generate_batch(
                [samples[k] for k in expand_indices], [coarse[k] for k in expand_indices],
                max_new_tokens, expanded_sets=[expanded_sets[k] for k in expand_indices],
            )
            for k, result in zip(expand_indices, expanded_decoded, strict=True):
                gold_decoded[k] = result

    for k, ((index, row, sample), (generated, logps, margins)) in enumerate(zip(batch, decoded, strict=True)):
        references = [row["answer"], *row.get("answer_aliases", [])]
        detail = {
            "index": index,
            "id": row["id"],
            "source": row["source"],
            "question": row["question"],
            "references": references,
            **_score_prediction(tokenizer, references, generated, logps, margins, eos_ids, "zero_expand"),
        }
        if stage != "stage0":
            gold_generated, gold_logps, gold_margins = gold_decoded[k]
            detail.update(_score_prediction(
                tokenizer, references, gold_generated, gold_logps, gold_margins, eos_ids, "gold_expand",
            ))
            chunks = sample["chunks"]
            evidence = expanded_sets[k]
            extra_tokens = len(sample.get("system_ids", ())) + 2 * int(model_config.wrapping.wrap_memory)
            zero_expand_ecr, gold_expand_ecr = (
                honest_ecr(
                    chunks, expanded, coarse_tokens=model_config.coarse_unit_tokens,
                    extra_tokens=extra_tokens, wrap_fine=model_config.wrapping.wrap_fine,
                ) if chunks else None
                for expanded in (set(), evidence)
            )
            detail.update(
                num_chunks=len(chunks), evidence_chunks=sorted(evidence),
                zero_expand_ecr=zero_expand_ecr, gold_expand_ecr=gold_expand_ecr,
            )
        if stage == "stage_b":
            result = adaptive[k]
            detail.update(_score_prediction(
                tokenizer, references, result["token_ids"], result["logps"], result["margins"],
                eos_ids, "adaptive_expand",
            ))
            trace = result["expansions"]
            selected = set(chain.from_iterable(trace))
            hits = len(selected & evidence)
            detail.update(
                adaptive_expand_ecr=result["ecr"],
                adaptive_expand_expansions=trace,
                adaptive_expand_evidence_recall=hits / len(evidence) if evidence else None,
                adaptive_expand_evidence_precision=hits / len(selected) if selected else None,
                adaptive_expand_all_evidence_recall=int(evidence <= selected) if evidence else None,
            )
        yield detail


def _summarize_qa(rows, config):
    summary = {"samples": len(rows)}
    for view in VIEW_ORDER:
        if f"{view}_prediction" not in rows[0]:
            continue
        for metric in ("em", "f1", "confidence", "margin", "ecr"):
            key = f"{view}_{metric}"
            if key in rows[0]:
                summary[key] = mean(rows, key)
    if config.stage == "stage_b":
        for metric in ("evidence_recall", "evidence_precision", "all_evidence_recall"):
            key = f"adaptive_expand_{metric}"
            summary[key] = mean(rows, key)
        traces = [row["adaptive_expand_expansions"] for row in rows]
        rounds = [len(trace) for trace in traces]
        # 最后一轮决策强制作答，最多有 max_rounds - 1 轮实际展开。
        summary.update(
            adaptive_expand_avg_rounds=sum(rounds) / len(rows),
            adaptive_expand_avg_expanded_chunks=sum(len(step) for trace in traces for step in trace) / len(rows),
            adaptive_expand_zero_round_rate=rounds.count(0) / len(rows),
            adaptive_expand_max_round_rate=rounds.count(config.model.expansion.max_rounds - 1) / len(rows),
        )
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
    model, tokenizer, config, step = load_eval_model(
        checkpoint, device, allowed_stages=("stage0", "stage_a", "stage_b"),
    )
    read_mode = "causal" if config.stage == "stage0" else "block_prefill"
    indexed_rows = enumerate(chain((first_row,), rows))
    shard = islice(indexed_rows, rank, None, world)

    def prepare(item):
        index, row = item
        row = _normalize_qa_row(row)
        sample = pack_qa(
            row, tokenizer, config, args.max_tokens, multihop_index=0,
            seed=config.seed + index, dispersion_ratio=0.9,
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
                for row in _evaluate_qa_batch(model, tokenizer, batch, args.max_new_tokens):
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
    summary = base_summary("qa", output_id, checkpoint, step, config, model, {
        "data": str(data_path),
        "max_samples": args.max_samples,
        "max_tokens": args.max_tokens,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "read_mode": read_mode,
    })
    if config.stage == "stage_b":
        summary["config"]["expansion"] = asdict(config.model.expansion)
    summary.update(summarize_qa_groups(results, partial(_summarize_qa, config=config)))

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
            if config.stage == "stage0":
                stream.write(f"生成\n\n<pre>{escape(row['zero_expand_prediction'])}</pre>\n\n")
            else:
                stream.write(f"零展开生成\n\n<pre>{escape(row['zero_expand_prediction'])}</pre>\n\n")
                stream.write(f"真值展开生成\n\n<pre>{escape(row['gold_expand_prediction'])}</pre>\n\n")
                if config.stage == "stage_b":
                    stream.write(f"自主展开生成\n\n<pre>{escape(row['adaptive_expand_prediction'])}</pre>\n\n")
                    trace = " → ".join(str(list(step)) for step in row["adaptive_expand_expansions"])
                    stream.write(f"证据块 {row['evidence_chunks']}，自主展开 {trace or '无'}（块号从 0 起）\n\n")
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
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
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
    output = run_distributed_evaluation(
        args, f"{__package__}.qa", argv, checkpoint, data_path, output_id, _evaluate,
    )
    if args.judge and os.environ.get("WORLD_SIZE") is None:
        score_qa_run(output, concurrency=args.judge_concurrency)
    return output


if __name__ == "__main__":
    main()
