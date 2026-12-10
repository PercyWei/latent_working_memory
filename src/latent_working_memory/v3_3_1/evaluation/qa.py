"""独立评估 Stage 0 零展开问答和 Stage A 零展开与真值展开问答。"""

import argparse
from collections import defaultdict
from collections.abc import Sequence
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
from ..scoring import score_answer
from ..training.samples import pack_qa
from ._common import (
    add_common_arguments,
    base_summary,
    gather_ordered_rows,
    load_eval_model,
    mean,
    prepare_output_dir,
    resolve_checkpoint,
    run_distributed_evaluation,
    validate_output_id,
)
from .judge import score_qa_run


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
    stage0 = model.config.stage == "stage0"
    if stage0:
        decoded = model.causal_generate_batch(samples, coarse, max_new_tokens)
    else:
        decoded = model.prefill_generate_batch(samples, coarse, max_new_tokens)
        expanded_sets = [set(sample.get("evidence", ())) for sample in samples]
        expand_indices = [k for k, expanded in enumerate(expanded_sets) if expanded]
        gold_decoded = decoded.copy()
        if expand_indices:
            expanded_decoded = model.prefill_generate_batch(
                [samples[k] for k in expand_indices], [coarse[k] for k in expand_indices],
                max_new_tokens, expanded_sets=[expanded_sets[k] for k in expand_indices],
            )
            for k, result in zip(expand_indices, expanded_decoded, strict=True):
                gold_decoded[k] = result
        model_config = model.config.model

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
        if not stage0:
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
        yield detail


def _summarize_qa(rows, *, stage="stage0"):
    summary = {
        "samples": len(rows),
        **{metric: mean(rows, metric) for metric in (
            "zero_expand_em", "zero_expand_f1", "zero_expand_confidence", "zero_expand_margin",
        )},
    }
    if stage != "stage0":
        summary.update({metric: mean(rows, metric) for metric in (
            "zero_expand_ecr", "gold_expand_em", "gold_expand_f1", "gold_expand_confidence", "gold_expand_margin",
            "gold_expand_ecr",
        )})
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
    model, tokenizer, config, step = load_eval_model(checkpoint, device, allowed_stages=("stage0", "stage_a"))
    read_mode = "causal" if config.stage == "stage0" else "block_prefill"
    indexed_rows = ((i, row) for i, row in enumerate(chain((first_row,), rows)) if i % world == rank)

    def prepare(item):
        index, row = item
        row = _normalize_qa_row(row)
        sample = pack_qa(
            row, tokenizer, config, args.max_tokens, multihop_index=0,
            seed=config.seed + index, dispersion_ratio=0.9,
        )
        return index, row, sample

    window = max(args.batch_size * 4, 16)
    local_rows = []
    with torch.inference_mode():
        for packed in batches(prefetch(indexed_rows, prepare, window), window):
            packed.sort(key=lambda item: len(item[2]["chunks"]))
            for batch in batches(packed, args.batch_size):
                local_rows.extend(_evaluate_qa_batch(model, tokenizer, batch, args.max_new_tokens))
    results = gather_ordered_rows(local_rows)
    if rank != 0:
        return

    by_source = defaultdict(list)
    for row in results:
        by_source[row["source"]].append(row)
    summary = base_summary("qa", output_id, checkpoint, step, config, model, {
        "data": str(data_path),
        "max_samples": args.max_samples,
        "max_tokens": args.max_tokens,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "read_mode": read_mode,
    })
    summary["overall"] = _summarize_qa(results, stage=config.stage)
    summary["by_source"] = {
        source: _summarize_qa(rows, stage=config.stage) for source, rows in sorted(by_source.items())
    }

    prepare_output_dir(output, [checkpoint, data_path], args.overwrite)
    with atomic_output(output / "details.jsonl") as stream:
        for row in results:
            write_row(stream, row)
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
