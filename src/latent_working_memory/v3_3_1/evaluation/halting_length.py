"""在同一批 MuSiQue 原题后追加干扰段，比较 Stage B 与 Stage C Dense Hard 的首轮停机。"""

import argparse
from collections import defaultdict
from pathlib import Path
import random
from statistics import mean, median
import time

import torch
import torch.distributed as dist

from benchmarks.musique.data import SPLIT_FILES, official_context
from latent_working_memory.v3_1_1.io import write_json
from latent_working_memory.v4_1.execution import run_lock

from ..chunking import Chunk, chunk_text
from ..config import config_from_dict
from ..preparation.bm25 import normalized
from ..preparation.qa_pool import _random_indices
from ..preparation.records import atomic_output, batches, read_rows, sample_rows, write_row
from ..scoring import summarize_qa_groups
from ..training.samples import chat_prompt
from ._common import (
    add_common_arguments, base_summary, gather_ordered_rows, load_eval_model,
    prepare_output_dir, resolve_checkpoint, resolve_output_target, run_distributed_evaluation,
)


TARGETS = {"4k": 4096, "8k": 8192, "16k": 16384, "32k": 32768}
LENGTHS = ("original", *TARGETS)


def _questions(path, tokenizer, count, seed):
    groups = defaultdict(list)
    for index, row in enumerate(read_rows(path, split="dev")):
        text, _ = official_context(row["paragraphs"])
        if len(tokenizer.encode(text, add_special_tokens=False)) < TARGETS["4k"]:
            groups[len(row["question_decomposition"])].append((index, row, text))
    eligible = sum(map(len, groups.values()))
    if count > eligible:
        raise ValueError(f"requested {count} questions, {eligible} have fewer than 4096 context tokens")
    selected = []
    cumulative = 0
    for hops, group in sorted(groups.items()):
        cumulative += len(group)
        quota = round(count * cumulative / eligible) - len(selected)
        selected.extend(sample_rows(group, quota, f"{seed}:questions:{hops}"))
    return sorted(selected), eligible


def _distractors(path):
    # 单题的扩长版未必够 32K。只汇集新增段，不使用按真值检索的题目与段落配对。
    pool = {}
    for row in read_rows(path, split="dev"):
        if row["source"] != "musique-dev-ext":
            raise ValueError(f"{path}: expected MuSiQue-dev-ext distractors")
        for paragraph in row["paragraphs"][row["native_paragraph_count"]:]:
            title = normalized(paragraph["title"])
            if title not in pool:
                body = paragraph["text"]
                text = f"\n\nTitle: {paragraph['title']}\n{body}"
                pool[title] = (title, f" {title} {normalized(body)} ", text)
    return list(pool.values())


def _prepare(item, pool, tokenizer, encoding, seed):
    index, row, text = item
    chunks = chunk_text(text, tokenizer, encoding.max_chunk_tokens, encoding.min_chunk_tokens)
    original = sum(len(chunk.token_ids) for chunk in chunks)
    lengths = {"original": {"tokens": original, "chunks": len(chunks)}}

    excluded = {normalized(p["title"]) for p in row["paragraphs"]}
    answers = {normalized(a) for a in (row["answer"], *row["answer_aliases"])} - {""}
    rng = random.Random(f"{seed}:distractors:{row['id']}")
    suffix = []
    for j in _random_indices(len(pool), rng):
        title, words, passage = pool[j]
        if title in excluded or any(f" {answer} " in words for answer in answers):
            continue
        suffix.extend(tokenizer.encode(passage, add_special_tokens=False))
        if original + len(suffix) >= TARGETS["32k"]:
            break
    else:
        raise ValueError(f"{row['id']}: insufficient eligible distractors for 32K")

    # 保留原版末块，各档边界单独封块，确保短档的块序列是长档的前缀。
    start = 0
    width = encoding.max_chunk_tokens
    for name, target in TARGETS.items():
        end = target - original
        for pos in range(start, end, width):
            chunks.append(Chunk(tuple(suffix[pos:min(pos + width, end)])))
        lengths[name] = {"tokens": target, "chunks": len(chunks)}
        start = end
    sample = {"chunks": chunks, **chat_prompt(tokenizer, row["question"])}
    detail = {"index": index, "id": row["id"], "source": "musique", "lengths": lengths}
    return sample, detail


@torch.inference_mode()
def _measure(model, prepared, stage, batch_size, rank):
    threshold = model.config.model.expansion.halt_threshold
    started = time.perf_counter()
    done = 0
    for batch in batches(prepared, batch_size):
        samples, rows = zip(*batch, strict=True)
        coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
        memories = model.prefill_memory_batch(samples, coarse)
        del coarse
        for name in LENGTHS:
            views = [row["lengths"][name] for row in rows]
            probs = model.first_halt_probs_batch(memories, samples, [v["chunks"] for v in views])
            for view, prob, halt in zip(views, probs.tolist(), (probs >= threshold).tolist(), strict=True):
                view[stage] = {"halt_prob": prob, "halt": halt}
        del memories
        done += len(batch)
        if rank == 0:
            print(
                f"[halting-length] {stage} rank=0 {done}/{len(prepared)} "
                f"elapsed={time.perf_counter() - started:.1f}s", flush=True,
            )


def _summarize(rows):
    lengths = {}
    for name in LENGTHS:
        views = [row["lengths"][name] for row in rows]
        stats = {
            "mean_tokens": mean(v["tokens"] for v in views),
            "mean_chunks": mean(v["chunks"] for v in views),
        }
        for stage in ("stage_b", "stage_c"):
            probs = [v[stage]["halt_prob"] for v in views]
            stopped = [v[stage]["halt"] for v in views]
            original = [row["lengths"]["original"][stage]["halt"] for row in rows]
            stats[stage] = {
                "mean_halt_prob": mean(probs),
                "median_halt_prob": median(probs),
                "first_halt_rate": sum(stopped) / len(stopped),
                "halt_to_continue": sum(a and not b for a, b in zip(original, stopped, strict=True)),
                "continue_to_halt": sum(not a and b for a, b in zip(original, stopped, strict=True)),
            }
        lengths[name] = stats
    return {"samples": len(rows), "lengths": lengths}


def _evaluate(args, checkpoint, data_path, output, output_id, device):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    model, tokenizer, config, step = load_eval_model(checkpoint, device, allowed_stages=("stage_c",))
    training = config.training
    if training.objective.attribution_control != "dense_hard" or not training.run.init_checkpoint:
        raise ValueError("expected Stage C Dense Hard initialized from Stage B")
    if config.model.encoding.mask_type != "chunk_independent":
        raise ValueError("prefix reuse requires chunk-independent encoding")
    stage_b = resolve_checkpoint(training.run.init_checkpoint)
    stage_b_run = resolve_output_target(stage_b, output_id).lock_run_dir
    distractors = Path(args.distractors).expanduser().resolve()
    with run_lock(stage_b_run, exclusive=False):
        prior = torch.load(stage_b, map_location="cpu", weights_only=False, mmap=True)
        base = config_from_dict(prior["config"])
        if (
            base.stage != "stage_b" or base.model_name_or_path != config.model_name_or_path
            or base.model != config.model
        ):
            raise ValueError("expected Stage B with the same backbone, memory and controller settings")
        if rank == 0:
            print(f"[halting-length] B={stage_b} C={checkpoint} ranks={world} -> {output}", flush=True)
        selected, eligible = _questions(data_path, tokenizer, args.samples, args.seed)
        pool = _distractors(distractors)
        if rank == 0:
            prepare_output_dir(output, [checkpoint, stage_b, data_path, distractors], args.overwrite)
            print(f"[halting-length] questions={len(selected)}/{eligible} distractors={len(pool)}", flush=True)
        if world > 1:
            dist.barrier()
        prepared = [
            _prepare(item, pool, tokenizer, config.model.encoding, args.seed)
            for item in selected[rank::world]
        ]
        # 两阶段共用分词结果，切换全部方法权重后重新编码和预填。
        _measure(model, prepared, "stage_c", args.batch_size, rank)
        model.load_trainable_state_dict(prior["model"])
        _measure(model, prepared, "stage_b", args.batch_size, rank)
    rows = gather_ordered_rows([detail for _, detail in prepared])
    if rank:
        return
    if [r["index"] for r in rows] != [index for index, _, _ in selected]:
        raise ValueError("incomplete or duplicated length comparison")
    summary = base_summary("halting_length", output_id, checkpoint, step, config, model, {
        "stage_b": {"path": str(stage_b), "step": prior["step"]},
        "data": str(data_path), "distractors": str(distractors), "seed": args.seed,
        "eligible": eligible, "samples": args.samples, "batch_size": args.batch_size,
        "targets": TARGETS, "halt_threshold": config.model.expansion.halt_threshold,
    })
    summary["config"]["attribution_control"] = training.objective.attribution_control
    summary.update(summarize_qa_groups(rows, _summarize))
    with atomic_output(output / "details.jsonl") as stream:
        for row in rows:
            write_row(stream, row)
    write_json(output / "summary.json", summary)
    print("[halting-length] mean probability / first halt rate")
    for name, group in summary["overall"]["lengths"].items():
        values = "  ".join(
            f"{stage} {group[stage]['mean_halt_prob']:.2%} / {group[stage]['first_halt_rate']:.2%}"
            for stage in ("stage_b", "stage_c")
        )
        print(f"{name:8} {values}", flush=True)


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.set_defaults(output_id="musique_dev_halting_length")
    parser.add_argument("--data", default=f"data/benchmarks/musique/{SPLIT_FILES['dev']}")
    parser.add_argument("--distractors", default="data/v3-3-1/musique-dev-ext/dev.jsonl")
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    if args.samples < 1 or args.batch_size < 1:
        parser.error("--samples and --batch-size must be positive")
    return run_distributed_evaluation(
        args, f"{__package__}.halting_length", argv, resolve_checkpoint(args.checkpoint),
        Path(args.data).expanduser().resolve(), args.output_id, _evaluate,
    )


if __name__ == "__main__":
    main()
