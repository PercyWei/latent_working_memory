"""用冻结基座的零样本裸答剔除可脱离上下文回答的训练 QA。"""

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, Qwen3ForCausalLM

from benchmarks.qa_extension import atomic_output, separate_output, write_row
from latent_working_memory.devices import visible_devices
from latent_working_memory.runtime import initialize_device

from ..config import DEFAULT_MODEL_PATH
from ..scoring import _words


def parametric_prompt(question: str) -> str:
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nAnswer the question directly with only a short answer.\n"
        f"{question}<|im_end|>\n<|im_start|>assistant\n"
    )


def is_parametric_answer(prediction: str, references: Sequence[str]) -> bool:
    ref_lists = [words for text in references if (words := _words(text))]
    if all(words in (["yes"], ["no"]) for words in ref_lists):
        return False
    pred_words = _words(prediction)
    return any(
        pred_words[i : i + len(words)] == words
        for words in ref_lists
        for i in range(len(pred_words) - len(words) + 1)
    )


@torch.inference_mode()
def filter_parametric_records(
    records, model, tokenizer, *, batch_size=64, max_new_tokens=32, max_keep=None
) -> tuple[list, dict]:
    if batch_size < 1 or max_new_tokens < 1 or (max_keep is not None and max_keep < 0):
        raise ValueError(
            "expected positive batch and generation sizes and a nonnegative keep limit"
        )
    kept = []
    evaluated = 0
    if records and max_keep != 0:
        device = torch.device(model.device)
        padding_side, pad_token_id = tokenizer.padding_side, tokenizer.pad_token_id
        try:
            tokenizer.padding_side = "left"
            if pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id or 0
            for start in range(0, len(records), batch_size):
                batch = records[start : start + batch_size]
                encoded = tokenizer(
                    [parametric_prompt(row["question"]) for row in batch],
                    add_special_tokens=False,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = {key: encoded[key].to(device) for key in ("input_ids", "attention_mask")}
                with torch.autocast(device.type, enabled=False):
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                suffix = generated[:, inputs["input_ids"].shape[1] :]
                predictions = tokenizer.batch_decode(suffix, skip_special_tokens=True)
                evaluated += len(batch)
                for row, prediction in zip(batch, predictions, strict=True):
                    references = row.get("references")
                    if references is None:
                        references = [row["answer"], *row.get("answer_aliases", [])]
                    if not is_parametric_answer(prediction, references):
                        kept.append(row)
                if max_keep is not None and len(kept) >= max_keep:
                    del kept[max_keep:]
                    break
        finally:
            tokenizer.padding_side = padding_side
            tokenizer.pad_token_id = pad_token_id
    return kept, dict(evaluated=evaluated, kept=len(kept), filtered=evaluated - len(kept))


def _distributed_filter(
    records,
    model,
    tokenizer,
    rank,
    world_size,
    batch_size,
    max_new_tokens,
    max_keep,
):
    wave_size = max(batch_size * 8, 256) * world_size
    indices = []
    evaluated = 0
    for start in range(0, len(records), wave_size):
        if max_keep is not None and len(indices) >= max_keep:
            break
        shard = records[start + rank : start + wave_size : world_size]
        kept, stats = filter_parametric_records(
            shard,
            model,
            tokenizer,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )
        gathered = [None] * world_size
        dist.all_gather_object(gathered, ([row["index"] for row in kept], stats["evaluated"]))
        for local_indices, local_count in gathered:
            indices.extend(local_indices)
            evaluated += local_count
        if rank == 0:
            print(
                f"[parametric] wave={start // wave_size + 1} evaluated={evaluated:,} "
                f"passed={len(indices):,}",
                flush=True,
            )
    indices.sort()
    return indices[:max_keep], evaluated


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-keep", type=int)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("--batch-size and --max-new-tokens must be positive")
    if args.max_keep is not None and args.max_keep < 0:
        parser.error("--max-keep must be nonnegative")
    separate_output(args.output, [args.input])
    output = args.output.resolve()
    if torch.device(args.device).type == "cuda":
        devices = visible_devices()
        allowed = {
            value.strip()
            for value in os.environ.get("LWM_ALLOWED_PHYSICAL_GPUS", "0,1").split(",")
            if value.strip()
        }
        if not set(devices) <= allowed:
            raise ValueError(f"use physical GPUs from {sorted(allowed)} for this project")
        if os.environ.get("WORLD_SIZE") is None and len(devices) > 1:
            forwarded = sys.argv[1:] if argv is None else list(argv)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nnodes=1",
                    f"--nproc-per-node={len(devices)}",
                    "-m",
                    "latent_working_memory.v3_3_1.preparation.parametric_filter",
                    *forwarded,
                ],
                check=True,
            )
            return output

    started = time.perf_counter()
    device = initialize_device(args.device)
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    rank, world_size = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    with args.input.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    indices = set()
    for row in records:
        index = row["index"]
        if type(index) is not int or index < 0 or index in indices:
            raise ValueError("candidate indices must be distinct nonnegative integers")
        if (
            not isinstance(row["question"], str)
            or not isinstance(row["references"], list)
            or any(not isinstance(reference, str) for reference in row["references"])
        ):
            raise ValueError(f"candidate {index} requires a question and a list of references")
        indices.add(index)
    records.sort(key=lambda row: row["index"])

    if rank == 0:
        print(
            f"[parametric] start: {args.input} -> {output} candidates={len(records):,} "
            f"ranks={world_size}",
            flush=True,
        )
    kept_indices, evaluated = [], 0
    if records and args.max_keep != 0:
        model_path = str(Path(args.model_path).expanduser())
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = (
            Qwen3ForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
                device_map={"": device},
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                attn_implementation="flash_attention_2" if device.type == "cuda" else "sdpa",
            )
            .eval()
            .requires_grad_(False)
        )
        options = dict(
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            max_keep=args.max_keep,
        )
        if distributed:
            kept_indices, evaluated = _distributed_filter(
                records,
                model,
                tokenizer,
                rank,
                world_size,
                **options,
            )
        else:
            kept, stats = filter_parametric_records(records, model, tokenizer, **options)
            kept_indices = [row["index"] for row in kept]
            evaluated = stats["evaluated"]

    if rank == 0:
        stats = dict(
            evaluated=evaluated, kept=len(kept_indices), filtered=evaluated - len(kept_indices)
        )
        with atomic_output(output) as stream:
            write_row(stream, dict(kept_indices=kept_indices, stats=stats))
        elapsed = time.perf_counter() - started
        print(
            f"[parametric] done: evaluated={evaluated:,} kept={stats['kept']:,} "
            f"filtered={stats['filtered']:,} ({elapsed:.1f}s)",
            flush=True,
        )
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return output


if __name__ == "__main__":
    main()
