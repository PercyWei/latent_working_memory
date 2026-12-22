"""独立评估 Stage 0 checkpoint 的续写、重构和记忆几何。"""

import argparse
from collections import defaultdict
from collections.abc import Sequence
from html import escape
from itertools import islice, zip_longest
from pathlib import Path
import time

import torch
import torch.distributed as dist

from benchmarks.qa_extension import atomic_output, read_qa_rows, write_row
from latent_working_memory.v3_1_1.io import write_json

from ..preparation.records import batches, prefetch
from ..training.samples import lm_chunks
from ._common import (
    add_common_arguments,
    base_summary,
    gather_ordered_rows,
    load_stage0_model,
    mean,
    prepare_output_dir,
    resolve_checkpoint,
    run_distributed_evaluation,
)
from ._lm import evaluate_lm_batch, loss_metrics


def _generation_indices(rows, limit):
    by_source = defaultdict(list)
    for index, row in enumerate(rows):
        by_source[row["source"]].append(index)
    indices = (i for group in zip_longest(*by_source.values()) for i in group if i is not None)
    return set(islice(indices, limit))


def _summarize_lm(rows, embed_norm, ntp_share):
    coarse_norm = mean(rows, "coarse_norm", "num_chunks")
    return {
        "samples": len(rows),
        "num_chunks": sum(row["num_chunks"] for row in rows),
        "ntp_tokens": sum(row["ntp_tokens"] for row in rows),
        "ae_tokens": sum(row["ae_tokens"] for row in rows),
        "ae_gen_samples": sum("ae_prediction" in row for row in rows),
        "coarse_effective_rank": mean(rows, "coarse_effective_rank", "num_chunks"),
        "inter_chunk_cos": mean(rows, "inter_chunk_cos"),
        "intra_chunk_cos": mean(rows, "intra_chunk_cos", "num_chunks"),
        "coarse_norm": coarse_norm,
        "backbone_embed_norm": embed_norm,
        "coarse_to_embed_norm_ratio": coarse_norm / embed_norm if embed_norm else None,
        **loss_metrics(
            mean(rows, "ntp_loss", "ntp_tokens"),
            mean(rows, "ntp_raw_loss", "ntp_tokens"),
            mean(rows, "ntp_no_ctx_loss", "ntp_tokens"),
            mean(rows, "ae_loss", "ae_tokens"),
            ntp_share,
        ),
        "ae_token_acc": mean(rows, "ae_token_acc", "ae_tokens"),
        "ae_gen_rouge_l": mean(rows, "ae_gen_rouge_l"),
        "ae_gen_token_f1": mean(rows, "ae_gen_token_f1"),
        "ae_gen_number_recall": mean(rows, "ae_gen_number_recall"),
        "ae_gen_len_ratio": mean(rows, "ae_gen_len_ratio"),
    }


def _write_results(output, summary, rows, embed_norm, ntp_share):
    by_source = defaultdict(list)
    with atomic_output(output / "details.jsonl") as stream:
        for row in rows:
            row["coarse_to_embed_norm_ratio"] = row["coarse_norm"] / embed_norm if embed_norm else None
            by_source[row["source"]].append(row)
            write_row(stream, row)
    summary["overall"] = _summarize_lm(rows, embed_norm, ntp_share)
    summary["by_source"] = {
        source: _summarize_lm(source_rows, embed_norm, ntp_share)
        for source, source_rows in sorted(by_source.items())
    }
    with atomic_output(output / "qualitative.md") as stream:
        stream.write("# LM 生成样例\n\n## AE 重构\n\n")
        for row in rows:
            if "ae_prediction" in row:
                stream.write(f"### 样本 {row['index']}\n\n")
                stream.write(f"参考\n\n<pre>{escape(row['ae_reference'])}</pre>\n\n")
                stream.write(f"生成\n\n<pre>{escape(row['ae_prediction'])}</pre>\n\n")
    write_json(output / "summary.json", summary)


def _evaluate(args, checkpoint, data_path, output, output_id, device):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    started = time.perf_counter()
    if rank == 0:
        print(f"[eval-lm] start checkpoint={checkpoint} data={data_path} ranks={world} -> {output}", flush=True)

    rows = list(islice(read_qa_rows(data_path, split=args.split), args.max_samples))
    if not rows:
        raise ValueError(f"no LM samples in {data_path}")
    gen_indices = _generation_indices(rows, args.num_ae_gen)
    model, tokenizer, config, step = load_stage0_model(checkpoint, device)

    def prepare(index):
        row = rows[index]
        chunks = lm_chunks(row, tokenizer, config, args.max_tokens)
        return index, row, index in gen_indices, chunks

    indices = range(rank, len(rows), world)
    prepared = prefetch(indices, prepare, max(args.batch_size * 2, 16))
    local_rows = []
    with torch.inference_mode():
        for batch in batches(prepared, args.batch_size):
            local_rows.extend(evaluate_lm_batch(model, batch, tokenizer, config, args.max_tokens))
        if rank == 0:
            weight = model.decoder.embed_tokens.weight
            norms = torch.stack([block.float().norm(dim=-1).sum() for block in weight.split(4096)])
            embed_norm = float(norms.sum() / len(weight))

    results = gather_ordered_rows(local_rows)
    if rank != 0:
        return
    summary = base_summary("lm", output_id, checkpoint, step, config, model, {
        "data": str(data_path), "split": args.split, "max_tokens": args.max_tokens,
        "max_samples": args.max_samples, "num_ae_gen": args.num_ae_gen, "batch_size": args.batch_size,
    })
    prepare_output_dir(output, [checkpoint, data_path], args.overwrite)
    _write_results(output, summary, results, embed_norm, config.training.objective.ntp_token_share)
    print(
        f"[eval-lm] done samples={len(results):,} ae_gen={len(gen_indices):,} "
        f"saved={output} ({time.perf_counter() - started:.1f}s)",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--data", default="data/v3-3-1/lm/test.jsonl")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="test")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--num-ae-gen", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    for option in ("max_tokens", "max_samples", "batch_size"):
        value = getattr(args, option)
        if value is not None and value < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    if args.num_ae_gen < 0:
        parser.error("--num-ae-gen must be nonnegative")

    checkpoint = resolve_checkpoint(args.checkpoint)
    data_path = Path(args.data).expanduser().resolve()
    output_id = args.output_id if args.output_id is not None else f"lm_{args.split}"
    return run_distributed_evaluation(args, f"{__package__}.lm", argv, checkpoint, data_path, output_id, _evaluate)


if __name__ == "__main__":
    main()
