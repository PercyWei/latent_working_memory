"""Stage 0 或 Stage A 粗读分桶与带真实证据校验的 E-CoT 轨迹。"""

import argparse
from contextlib import ExitStack
import heapq
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from latent_working_memory.devices import visible_devices
from latent_working_memory.runtime import initialize_device

from ..attention import forward_decoder_layers
from ..config import config_from_dict
from ..model import MemoryCoupledLatentLoopModel
from ..scoring import score_answer
from ..training.samples import pack_qa

from .loo import short_context
from .records import atomic_output, batches, paragraph_text, prefetch, read_rows, write_row


def _validate_bucketing(config, confidence, max_new_tokens, min_margin):
    if config.stage not in ("stage0", "stage_a"):
        raise ValueError("bucketing requires a stage0 or stage_a checkpoint")
    if not 0 <= confidence <= 1 or max_new_tokens < 1:
        raise ValueError("bucketing requires confidence in [0,1] and a positive generation budget")
    if not 0 <= min_margin <= 1:
        raise ValueError("min_margin must be in [0,1]")


def _pack_sample(row, tokenizer, config):
    ratio = config.training.data.dispersion_ratio
    return pack_qa(
        row, tokenizer, config, max_tokens=float("inf"),
        dispersion_ratio=ratio if ratio is not None else 0.9,
    )


def _bucket_result(row, result):
    return dict(
        row,
        bucket="easy" if result["easy"] else "hard",
        coarse_confidence=result["confidence"],
        coarse_margin=result["margin"],
    )


@torch.inference_mode()
def bucket_sample(model, tokenizer, row, confidence=0.5, max_new_tokens=32, min_margin=0.3):
    _validate_bucketing(model.config, confidence, max_new_tokens, min_margin)
    model.eval()
    sample = _pack_sample(row, tokenizer, model.config)
    if model.config.stage == "stage0":
        coarse = model.encode_chunks(sample["chunks"])
        (generated, logps, margins), = model.causal_generate_batch([sample], [coarse], max_new_tokens)
        view = query = None
    else:
        memory = model.prefill_memory(sample["chunks"], sample.get("system_ids", ()))
        view = model._view(memory, set())
        query = model._question(sample["question_ids"])
        if (
            "_generate" not in model.__dict__
            and type(model)._generate is MemoryCoupledLatentLoopModel._generate
        ):
            generated, logps, margins = model._generate_with_scores(view, query, max_new_tokens)
        else:
            generated = model._generate(view, query, max_new_tokens)
            logps = margins = None
    result = score_coarse_answer(
        model, tokenizer, row, view, query, generated, confidence, min_margin,
        token_logps=logps, token_margins=margins,
    )
    return _bucket_result(row, result)


_DEFAULT_BUCKET_SAMPLE = bucket_sample


def score_coarse_answer(
    model, tokenizer, row, view, query, generated, confidence=0.5, min_margin=0.3,
    *, token_logps=None, token_margins=None,
):
    if hasattr(model, "_stop_token_ids"):
        eos_ids = model._stop_token_ids()
    else:
        eos = model.backbone.get_base_model().generation_config.eos_token_id
        eos = eos if isinstance(eos, (list, tuple)) else (eos,)
        eos_ids = {
            token for token in (*eos, getattr(tokenizer, "eos_token_id", None)) if token is not None
        }
    content_len = len(generated)
    while content_len and generated[content_len - 1] in eos_ids:
        content_len -= 1
    content = generated[:content_len]
    prediction = tokenizer.decode(content, skip_special_tokens=True).strip()
    probability = margin = 0.0
    if content_len and token_logps is not None and token_margins is not None:
        probability = math.exp(sum(token_logps[:content_len]) / content_len)
        margin = min(token_margins[:content_len])
    elif content_len:
        if view is None:
            suffix = torch.cat((query, model._embed(generated[:-1])))
            try:
                with model.backbone.disable_adapter():
                    hidden = forward_decoder_layers(model.decoder, suffix[None])
                    logits = model.lm_head(hidden[0, -len(generated) :])
            finally:
                model._restore_adapter_grads()
        else:
            logits = model._predict(view, query, generated)
        logp = logits[:content_len].float().log_softmax(-1)
        probability = logp.gather(-1, model._ids(content)[:, None]).mean().exp().item()
        top_two = logp.topk(2, dim=-1).values.exp()
        margin = (top_two[:, 0] - top_two[:, 1]).min().item()
    f1, exact = score_answer(prediction, [row["answer"], *row.get("answer_aliases", [])])
    easy = (
        bool(prediction)
        and exact
        and probability >= confidence
        and margin >= min_margin
        and len(set(row["supporting_indices"])) <= 1
    )
    return {
        "prediction": prediction,
        "f1": f1,
        "em": exact,
        "confidence": probability,
        "margin": margin,
        "easy": bool(easy),
    }


_ACTION = re.compile(
    r"\s*(?:<think>([^<>]+)</think>\s*)?"
    r"(?:<expand>\s*(\d+)\s*</expand>|<answer>([^<>]+)</answer>)",
    re.DOTALL,
)


def verify_actions(text, supporting_indices, answers, max_rounds=5):
    actions, expanded, offset = [], set(), 0
    has_reason = False
    text = text.strip()
    while offset < len(text) and len(actions) < max_rounds:
        match = _ACTION.match(text, offset)
        if match is None:
            return None
        has_reason |= bool(match[1] and match[1].strip())
        actions.append(match[0].strip())
        offset = match.end()
        if match[3] is not None:
            if (
                offset == len(text)
                and expanded == set(supporting_indices)
                and (not expanded or has_reason)
            ):
                if score_answer(match[3], answers)[1]:
                    return actions
            return None
        idx = int(match[2]) - 1
        if idx not in supporting_indices or idx in expanded:
            return None
        expanded.add(idx)
    return None


@torch.inference_mode()
def synthesize_actions(
    teacher, tokenizer, row, min_tokens=4096, max_tokens=16384, max_rounds=5, max_new_tokens=256
):
    parts = short_context(tokenizer, row, min_tokens, max_tokens, prefer_native=False)
    supports = set(row["supporting_indices"])
    if not parts or len(supports) + 1 > max_rounds or any(i >= len(parts) for i in supports):
        return None
    order = list(range(len(parts)))
    random.Random(row["id"]).shuffle(order)
    passages = "".join(f"Passage {j + 1}: " + paragraph_text(row["paragraphs"][j]) for j in order)
    prompt = (
        "<|im_start|>user\nRead these numbered passages. Select each passage needed for the "
        "question once. For each selection write <think>one short reason</think><expand>k</expand> "
        "using its 1-based number. Finish with <answer>short answer</answer>. Output only actions."
        f"\n\n{passages}Question: {row['question']}<|im_end|>\n<|im_start|>assistant\n"
    )
    ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], device=teacher.device)
    teacher.eval()
    generated = teacher.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        max_new_tokens=max_new_tokens,
    )
    output_ids = generated[0, ids.size(1) :].tolist()
    eos = teacher.generation_config.eos_token_id
    if output_ids and output_ids[-1] in (eos if isinstance(eos, list) else [eos]):
        output_ids.pop()
    # 教师 tokenizer 可把 <think> 定义为特殊词元，保留它用于轨迹校验。
    text = tokenizer.decode(output_ids, skip_special_tokens=False)
    return verify_actions(
        text, supports, [row["answer"], *row.get("answer_aliases", [])], max_rounds
    )


@torch.inference_mode()
def _bucket_batches(model, tokenizer, rows, confidence, max_new_tokens, min_margin, batch_size):
    _validate_bucketing(model.config, confidence, max_new_tokens, min_margin)
    model.eval()
    decode = model.causal_generate_batch if model.config.stage == "stage0" else model.prefill_generate_batch

    def prepare(item):
        index, row = item
        return index, row, _pack_sample(row, tokenizer, model.config)

    window = max(batch_size * 4, 16)
    for items in batches(prefetch(rows, prepare, window), window):
        results = []
        items.sort(key=lambda item: len(item[2]["chunks"]))
        for batch in batches(items, batch_size):
            samples = [sample for _, _, sample in batch]
            coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
            decoded = decode(samples, coarse, max_new_tokens)
            for (index, row, sample), (generated, logps, margins) in zip(batch, decoded, strict=True):
                result = score_coarse_answer(
                    model, tokenizer, row, None, None, generated, confidence, min_margin,
                    token_logps=logps, token_margins=margins,
                )
                results.append((index, row, sample, _bucket_result(row, result)))
        yield from sorted(results, key=lambda item: item[0])


def bucket_file(
    model,
    tokenizer,
    input_path,
    output_path,
    confidence=0.5,
    max_new_tokens=32,
    ecot=False,
    min_tokens=4096,
    max_tokens=16384,
    min_margin=0.3,
    shard_index=0,
    num_shards=1,
    batch_size=8,
    max_rounds: int = 5,
):
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1")
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must be in [0,num_shards)")
    source, output = Path(input_path).resolve(), Path(output_path)
    if source == output.resolve():
        raise ValueError("bucketing requires a separate output file")
    if num_shards > 1:
        output = output.with_name(
            f"{output.stem}.{shard_index:05d}-of-{num_shards:05d}{output.suffix}"
        )
        if source == output.resolve():
            raise ValueError("bucketing requires a separate output file")
    if not 0 <= min_margin <= 1:
        raise ValueError("min_margin must be in [0,1]")
    config = model.config
    rows = (
        (index, row) for index, row in enumerate(read_rows(input_path))
        if index % num_shards == shard_index
    )
    if (
        batch_size > 1 and isinstance(model, MemoryCoupledLatentLoopModel)
        and bucket_sample is _DEFAULT_BUCKET_SAMPLE
    ):
        results = _bucket_batches(
            model, tokenizer, rows, confidence, max_new_tokens, min_margin, batch_size,
        )
    else:
        results = (
            (index, row, None, bucket_sample(model, tokenizer, row, confidence, max_new_tokens, min_margin))
            for index, row in rows
        )
    with atomic_output(output) as stream:
        for index, row, packed, result in results:
            if ecot:
                if packed is None:
                    packed = _pack_sample(row, tokenizer, config)
                if len(packed["evidence"]) + 1 > max_rounds:
                    continue
                with model.backbone.disable_adapter():
                    actions = synthesize_actions(
                        model.backbone.get_base_model(),
                        tokenizer,
                        row,
                        min_tokens,
                        max_tokens,
                        max_rounds,
                    )
                if actions is None:
                    continue
                result["actions"] = actions
            write_row(stream, (index, result) if num_shards > 1 else result)
    if num_shards > 1:
        return output.resolve()


def _merge_shards(paths, output):
    with ExitStack() as stack, atomic_output(output) as stream:
        shards = [stack.enter_context(Path(path).open(encoding="utf-8")) for path in paths]
        for _, row in heapq.merge(*(map(json.loads, shard) for shard in shards), key=lambda x: x[0]):
            write_row(stream, row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="准备好的 QA JSONL 文件")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--checkpoint", required=True, help="stage0 或 stage_a 的 state.pt 或所在目录"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--min-margin", type=float, default=0.3)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--ecot", action="store_true", help="仅输出经教师动作和答案校验的轨迹")
    parser.add_argument("--min-tokens", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-rounds", type=int, default=5)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.max_rounds < 1:
        parser.error("--max-rounds must be at least 1")
    index, count = args.shard_index, args.num_shards
    if not 0 <= index < count:
        parser.error("--shard-index must be in [0, --num-shards)")
    if torch.device(args.device).type == "cuda":
        devices = visible_devices()
        allowed = {
            v.strip() for v in os.environ.get("LWM_ALLOWED_PHYSICAL_GPUS", "0,1").split(",")
            if v.strip()
        }
        if not set(devices) <= allowed:
            raise ValueError(f"use physical GPUs from {sorted(allowed)} for this project")
        if os.environ.get("WORLD_SIZE") is None and (index, count) == (0, 1) and len(devices) > 1:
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
                    "latent_working_memory.v3_3_1.preparation.bucketing",
                    *forwarded,
                ],
                check=True,
            )
            return Path(args.output).resolve()

    started = time.perf_counter()
    ckpt = Path(args.checkpoint).expanduser()
    state = torch.load(
        ckpt / "state.pt" if ckpt.is_dir() else ckpt, weights_only=False, map_location="cpu"
    )
    config = config_from_dict(state["config"])
    if config.stage not in ("stage0", "stage_a"):
        raise ValueError("bucketing requires a stage0 or stage_a checkpoint")
    device = initialize_device(args.device)
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    if distributed:
        if (index, count) != (0, 1):
            raise ValueError("torchrun sets the bucketing rank and world size")
        index, count = dist.get_rank(), dist.get_world_size()
    ecot = " --ecot" if args.ecot else ""
    if index == 0:
        print(f"[bucket] start: {args.input} -> {args.output} shards={count}{ecot}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, local_files_only=True)
    model = MemoryCoupledLatentLoopModel(config, tokenizer=tokenizer, device=device)
    model.load_trainable_state_dict(state["model"])
    del state
    path = bucket_file(
        model,
        tokenizer,
        args.input,
        args.output,
        args.confidence,
        args.max_new_tokens,
        args.ecot,
        args.min_tokens,
        args.max_tokens,
        args.min_margin,
        index,
        count,
        batch_size=args.batch_size,
        max_rounds=args.max_rounds,
    )
    if distributed:
        paths = [None] * count
        dist.all_gather_object(paths, str(path))
        try:
            if index == 0:
                _merge_shards(paths, args.output)
        finally:
            dist.destroy_process_group()
        path = Path(args.output).resolve()
    if index == 0:
        elapsed = time.perf_counter() - started
        print(
            f"[bucket] done: saved={path or args.output} shards={count}{ecot} ({elapsed:.1f}s)",
            flush=True,
        )
    return path


if __name__ == "__main__":
    main()
