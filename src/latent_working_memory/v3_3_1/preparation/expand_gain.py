"""使用 Stage A 教师强制计算 QA 的证据展开收益。"""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import heapq
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from transformers import AutoTokenizer

from latent_working_memory.runtime import initialize_device

from ..config import QA_LENGTHS, config_from_dict
from ..model import MemoryCoupledLatentLoopModel
from ..training.data import qa_group
from ..training.samples import _order_qa_paragraphs, pack_qa, pack_qa_order
from ._distributed import launch_shards, merge_distributed_shards, shard_output, shard_rank
from .records import atomic_output, batches, paragraph_text, read_rows, separate_output, write_row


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


def _score_view(model, tokenizer, sample, coarse=None):
    memory = model.prefill_memory(sample["chunks"], sample["system_ids"], coarse=coarse)
    prefix = model._question(sample["question_ids"])
    targets = _content_answer_ids(sample["answer_ids"], tokenizer)
    zero_ll = _mean_log_likelihood(model, memory, set(), prefix, targets)
    evidence = set(sample["evidence"])
    gold_ll = _mean_log_likelihood(model, memory, evidence, prefix, targets) if evidence else zero_ll
    return {
        "zero_expand_ll": zero_ll,
        "gold_expand_ll": gold_ll,
        "expand_gain": gold_ll - zero_ll,
    }


@torch.inference_mode()
def score_expand_gain(model, tokenizer, row, max_tokens=32768, index=0):
    _require_stage_a(model.config)
    model.eval()
    sample = _pack(row, tokenizer, model.config, max_tokens, index)
    return {"index": index, "id": str(row["id"]), **_score_view(model, tokenizer, sample)}


@torch.inference_mode()
def _score_batches(model, tokenizer, rows, max_tokens, batch_size):
    _require_stage_a(model.config)
    model.eval()
    for batch in batches(rows, batch_size):
        samples = [_pack(row, tokenizer, model.config, max_tokens, index) for index, row in batch]
        coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
        for (index, row), sample, encoded in zip(batch, samples, coarse, strict=True):
            yield {"index": index, "id": str(row["id"]), **_score_view(model, tokenizer, sample, encoded)}


def _length_orders(row, tokenizer, config, index):
    """原版按原序读取。扩长档保留全部原生段落，只从本题已有的额外干扰段补足预算。"""
    native = row["native_paragraph_count"]
    paragraphs = row["paragraphs"]
    support = set(row["supporting_indices"])
    if not 0 < native <= len(paragraphs) or not support or not support <= set(range(native)):
        raise ValueError(f"{row['id']}: multi-length QA requires native gold evidence")
    texts = [paragraph_text(p) for p in paragraphs]
    sizes = list(map(len, tokenizer(texts, add_special_tokens=False)["input_ids"]))
    if not 16384 <= sum(sizes) <= 32768:
        raise ValueError(f"{row['id']}: expected a 16K–32K expanded QA pool")
    original = dict(enumerate(sizes[:native]))
    base = sum(original.values())
    seed = config.seed + index
    rng = random.Random(seed)
    orders = {"original": list(original)}
    extras = list(range(native, len(sizes)))
    rng.shuffle(extras)
    for name, cap in (("4k", 4096), ("8k", 8192), ("8k-16k", 16384), ("16k-32k", 32768)):
        if base > cap:
            continue
        selected = original.copy()
        used = base
        # 长档直接复用 QA 池中已按题随机扩至 16K–32K 的完整段落集合。
        target = rng.randint(8193, 16384) if name == "8k-16k" else cap
        for j in extras:
            if used >= target:
                break
            if used + sizes[j] <= cap:
                selected[j] = sizes[j]
                used += sizes[j]
        if name in {"4k", "8k"} and (used < cap - 512 or used == base):
            continue
        if name == "8k-16k" and used <= 8192:
            continue
        orders[name] = _order_qa_paragraphs(
            selected, support, index, config.model.encoding.max_chunk_tokens,
            config.training.data.dispersion_ratio, seed,
        )
    return orders


@torch.inference_mode()
def _score_lengths(model, tokenizer, rows, batch_size):
    model.eval()
    config = model.config
    for batch in batches(rows, batch_size):
        orders = [_length_orders(row, tokenizer, config, i) for i, row in batch]
        results = [
            {"index": i, "id": str(row["id"]), "source": row["source"], "lengths": {}}
            for i, row in batch
        ]
        for name in QA_LENGTHS:
            indices = [j for j, views in enumerate(orders) if name in views]
            if not indices:
                continue
            samples = [pack_qa_order(batch[j][1], tokenizer, config, orders[j][name]) for j in indices]
            coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
            for j, sample, encoded in zip(indices, samples, coarse, strict=True):
                results[j]["lengths"][name] = {
                    "order": orders[j][name],
                    "tokens": sum(len(c.token_ids) for c in sample["chunks"]),
                    **_score_view(model, tokenizer, sample, encoded),
                }
        yield from results


def score_expand_gain_file(
    model, tokenizer, input_path, output_path, max_tokens=32768, shard_index=0, num_shards=1,
    batch_size=8,
):
    """单预算打分，max_tokens=None 时对同题各个可用长度分别打分。"""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    _require_stage_a(model.config)
    output = shard_output(input_path, output_path, shard_index, num_shards)
    rows = (
        (index, row) for index, row in enumerate(read_rows(input_path))
        if index % num_shards == shard_index
    )
    with atomic_output(output) as stream:
        if max_tokens is None:
            for count, scored in enumerate(_score_lengths(model, tokenizer, rows, batch_size), 1):
                write_row(stream, scored)
                if count % 500 == 0:
                    print(f"[expand-gain] shard={shard_index} questions={count:,}", flush=True)
        elif batch_size == 1:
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


def _print_length_summary(output, elapsed):
    counts = {name: Counter() for name in QA_LENGTHS}
    changed = total = 0
    for row in read_rows(output):
        groups = set()
        for name, score in row["lengths"].items():
            group = qa_group(score, 0.75, 0.10)
            counts[name][row["source"], group] += 1
            groups.add(group)
        changed += len(groups) > 1
        total += 1
    for name, bucket in counts.items():
        sources = sorted({source for source, _ in bucket})
        no = sum(bucket[source, "no_expand"] for source in sources)
        detail = " ".join(
            f"{s}={bucket[s, 'need_expand']}/{bucket[s, 'no_expand']}" for s in sources
        )
        print(f"[expand-gain] {name} need/no={bucket.total() - no}/{no} {detail}", flush=True)
    print(
        f"[expand-gain] questions={total:,} changed_label={changed:,} "
        f"p_min=0.75 delta=0.10 elapsed={elapsed:.1f}s saved={output}", flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Stage A 的 state.pt 或所在目录")
    parser.add_argument("--device", default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--max-tokens", type=int, default=32768)
    mode.add_argument("--multi-length", action="store_true", help="按 B/C 五档上下文分别打分")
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
            model, tokenizer, args.input, output, None if args.multi_length else args.max_tokens,
            index, count, args.batch_size,
        )
        if distributed:
            path = merge_distributed_shards(path, output, index, count, device, _merge_shards)
        if index == 0:
            summarize = _print_length_summary if args.multi_length else _print_summary
            summarize(path, time.perf_counter() - started)
        return path
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
