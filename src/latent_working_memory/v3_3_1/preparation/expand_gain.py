"""使用 Stage A 教师强制计算 QA 的证据展开收益。"""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import heapq
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from transformers import AutoTokenizer

from latent_working_memory.runtime import initialize_device

from ..config import config_from_dict
from ..model import MemoryCoupledLatentLoopModel
from ..training.samples import pack_qa
from ._distributed import launch_shards, merge_distributed_shards, shard_output, shard_rank
from .records import atomic_output, batches, read_rows, separate_output, write_row


def _require_stage_a(config):
    if config.stage != "stage_a":
        raise ValueError(f"expansion-gain scoring requires a stage_a checkpoint, got {config.stage}")


def _content_answer_ids(answer_ids, tokenizer):
    if len(answer_ids) > 1 and answer_ids[-1] == tokenizer.eos_token_id:
        return answer_ids[:-1]
    return answer_ids


def _mean_log_likelihood(model, memory, expanded, prefix, targets):
    logits = model._predict(model._view(memory, expanded), prefix, targets)
    ids = model._ids(targets)
    return F.log_softmax(logits.float(), dim=-1).gather(-1, ids[:, None]).mean().item()


def _pack(row, tokenizer, config, max_tokens, index):
    ratio = config.training.data.dispersion_ratio
    return pack_qa(
        row, tokenizer, config, max_tokens, multihop_index=0, seed=config.seed + index,
        dispersion_ratio=ratio if ratio is not None else 0.9,
    )


def _score_sample(model, tokenizer, index, row, sample, coarse=None):
    memory = model.prefill_memory(sample["chunks"], sample["system_ids"], coarse=coarse)
    prefix = model._question(sample["question_ids"])
    targets = _content_answer_ids(sample["answer_ids"], tokenizer)
    zero_ll = _mean_log_likelihood(model, memory, set(), prefix, targets)
    evidence = set(sample["evidence"])
    gold_ll = _mean_log_likelihood(model, memory, evidence, prefix, targets) if evidence else zero_ll
    return {
        "index": index,
        "id": str(row["id"]),
        "zero_expand_ll": zero_ll,
        "gold_expand_ll": gold_ll,
        "expand_gain": gold_ll - zero_ll,
    }


@torch.inference_mode()
def score_expand_gain(model, tokenizer, row, max_tokens=32768, index=0):
    _require_stage_a(model.config)
    model.eval()
    sample = _pack(row, tokenizer, model.config, max_tokens, index)
    return _score_sample(model, tokenizer, index, row, sample)


@torch.inference_mode()
def _score_batches(model, tokenizer, rows, max_tokens, batch_size):
    _require_stage_a(model.config)
    model.eval()
    for batch in batches(rows, batch_size):
        samples = [_pack(row, tokenizer, model.config, max_tokens, index) for index, row in batch]
        coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
        for (index, row), sample, encoded in zip(batch, samples, coarse, strict=True):
            yield _score_sample(model, tokenizer, index, row, sample, encoded)


def score_expand_gain_file(
    model, tokenizer, input_path, output_path, max_tokens=32768, shard_index=0, num_shards=1,
    batch_size=8,
):
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    _require_stage_a(model.config)
    output = shard_output(input_path, output_path, shard_index, num_shards)
    rows = (
        (index, row) for index, row in enumerate(read_rows(input_path))
        if index % num_shards == shard_index
    )
    with atomic_output(output) as stream:
        if batch_size == 1:
            for index, row in rows:
                write_row(stream, score_expand_gain(model, tokenizer, row, max_tokens, index))
        else:
            for scored in _score_batches(model, tokenizer, rows, max_tokens, batch_size):
                write_row(stream, scored)
    return output


def _merge_shards(paths, output):
    separate_output(output, paths)
    with ExitStack() as stack, atomic_output(output) as stream:
        shards = [stack.enter_context(Path(path).open(encoding="utf-8")) for path in paths]
        for row in heapq.merge(*(map(json.loads, shard) for shard in shards), key=lambda row: row["index"]):
            write_row(stream, row)


def _print_summary(output, elapsed):
    with output.open(encoding="utf-8") as stream:
        scores = np.array([(row["zero_expand_ll"], row["expand_gain"]) for row in map(json.loads, stream)])
    zero_percentiles = gain_percentiles = fractions = "n/a"
    if len(scores):
        zero, gain = scores.T
        zero_percentiles = "/".join(f"{value:.3f}" for value in np.percentile(zero, [50, 90]))
        gain_percentiles = "/".join(f"{value:.3f}" for value in np.percentile(gain, [10, 50, 90]))
        zero_prob = np.exp(zero)
        fractions = "/".join(
            f"{((zero_prob >= p_min) & (gain <= 0.10)).mean():.1%}" for p_min in (0.75, 0.65)
        )
    print(
        f"[expand-gain] done samples={len(scores):,} elapsed={elapsed:.1f}s "
        f"zero_expand_ll(p50/p90)={zero_percentiles} expand_gain(p10/p50/p90)={gain_percentiles} "
        f"no_expand(p_min=0.75/0.65,delta=0.10)={fractions} saved={output}",
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Stage A 的 state.pt 或所在目录")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    checkpoint = args.checkpoint.expanduser()
    if checkpoint.is_dir():
        checkpoint /= "state.pt"
    output = args.output.resolve()
    separate_output(output, [args.input, checkpoint])
    if launch_shards(args, f"{__package__}.expand_gain", argv):
        return output

    started = time.perf_counter()
    state = torch.load(checkpoint, weights_only=False, map_location="cpu")
    config = config_from_dict(state["config"])
    _require_stage_a(config)
    device = initialize_device(args.device)
    try:
        index, count, distributed = shard_rank(args)
        if index == 0:
            print(f"[expand-gain] start {args.input} -> {output} shards={count}", flush=True)
        if device.type == "cuda":
            config = replace(config, compute=replace(
                config.compute, dtype="bfloat16", attention_implementation="flash_attention_2",
            ))
        tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, local_files_only=True)
        model = MemoryCoupledLatentLoopModel(config, tokenizer=tokenizer, device=device)
        model.load_trainable_state_dict(state["model"])
        del state
        path = score_expand_gain_file(
            model, tokenizer, args.input, output, args.max_tokens, index, count, args.batch_size,
        )
        if distributed:
            path = merge_distributed_shards(path, output, index, count, device, _merge_shards)
        if index == 0:
            _print_summary(path, time.perf_counter() - started)
        return path
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
