"""独立评估 Stage 0 的零展开问答。"""

import argparse
from collections import defaultdict
from collections.abc import Sequence
from html import escape
from itertools import chain, islice
from pathlib import Path
import time

import torch
import torch.distributed as dist

from latent_working_memory.v3_1_1.io import write_json

from ..preparation.bucketing import score_coarse_answer
from ..preparation.records import atomic_output, batches, prefetch, read_rows, write_row
from ..scoring import score_answer
from ..training.samples import pack_qa
from ._common import (
    add_common_arguments,
    base_summary,
    gather_ordered_rows,
    load_stage0_model,
    mean,
    prepare_output_dir,
    resolve_checkpoint,
    run_distributed_evaluation,
    validate_output_id,
)
from ._lm import causal_generate_batch


def default_qa_output_id(data_path: str | Path) -> str:
    path = Path(data_path).expanduser().resolve()
    return validate_output_id(path.parent.name if path.stem.casefold() == "qa" else path.stem)


def _evaluate_qa_batch(model, tokenizer, batch, max_new_tokens):
    samples = [sample for _, _, sample in batch]
    coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
    causal = causal_generate_batch(model, samples, coarse, max_new_tokens)
    prefill = model.prefill_generate_batch(samples, coarse, max_new_tokens)
    for (index, row, _), causal_ids, (generated, logps, margins) in zip(batch, causal, prefill, strict=True):
        references = [row["answer"], *row.get("answer_aliases", [])]
        prediction = tokenizer.decode(causal_ids, skip_special_tokens=True).strip()
        f1, em = score_answer(prediction, references)
        yield {
            "index": index,
            "id": row["id"],
            "source": row["source"],
            "question": row["question"],
            "references": references,
            "causal": {"prediction": prediction, "em": em, "f1": f1},
            "prefill": score_coarse_answer(
                model, tokenizer, row, None, None, generated, token_logps=logps, token_margins=margins,
            ),
        }


def _summarize_qa(rows):
    causal = [row["causal"] for row in rows]
    prefill = [row["prefill"] for row in rows]
    return {
        "samples": len(rows),
        "causal": {metric: mean(causal, metric) for metric in ("em", "f1")},
        "prefill": {
            **{metric: mean(prefill, metric) for metric in ("em", "f1", "confidence", "margin")},
            "easy_rate": mean(prefill, "easy"),
        },
    }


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
    model, tokenizer, config, step = load_stage0_model(checkpoint, device)
    indexed_rows = ((i, row) for i, row in enumerate(chain((first_row,), rows)) if i % world == rank)

    def prepare(item):
        index, row = item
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
    })
    summary["overall"] = _summarize_qa(results)
    summary["by_source"] = {
        source: _summarize_qa(rows) for source, rows in sorted(by_source.items())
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
            for view in ("causal", "prefill"):
                stream.write(f"{view}\n\n<pre>{escape(row[view]['prediction'])}</pre>\n\n")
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
    args = parser.parse_args(argv)
    for option in ("max_samples", "max_tokens", "max_new_tokens", "batch_size"):
        value = getattr(args, option)
        if value is not None and value < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")

    checkpoint = resolve_checkpoint(args.checkpoint)
    data_path = Path(args.data).expanduser().resolve()
    output_id = args.output_id if args.output_id is not None else default_qa_output_id(data_path)
    return run_distributed_evaluation(
        args, f"{__package__}.qa", argv, checkpoint, data_path, output_id, _evaluate,
    )


if __name__ == "__main__":
    main()
