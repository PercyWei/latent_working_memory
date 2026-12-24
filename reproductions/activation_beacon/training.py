"""从本地 Qwen3 权重预训练 Activation Beacon，再用多来源长对话微调。"""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from contextlib import ExitStack, nullcontext
from datetime import timedelta
from itertools import islice
import json
import math
import multiprocessing
from operator import itemgetter
import os
from pathlib import Path
import random
import re
import shutil
from time import perf_counter

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer

from benchmarks.io import write_json
from reproductions.tracking import (
    add_swanlab_args, default_swanlab_run_name, format_train_metrics, step_peak_memory_gib,
    swanlab_run, training_config, validate_swanlab_credentials,
)
from .modeling_qwen3 import BeaconQwen3Config, BeaconQwen3ForCausalLM


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("pretrain", "finetune"):
        sub = stages.add_parser(stage, allow_abbrev=False)
        pretrain = stage == "pretrain"
        sub.add_argument("--model-path" if pretrain else "--checkpoint", type=Path, required=True)
        sub.add_argument("--train-file", nargs="+", action="extend", required=True)
        sub.add_argument("--output-dir", type=Path, required=True)
        resume = sub.add_mutually_exclusive_group()
        resume.add_argument("--resume", action="store_true",
                            help="从输出目录最新的完整断点续训")
        resume.add_argument("--resume-from", type=Path,
                            help="从指定的 checkpoint-<step> 目录续训")
        sub.add_argument("--min-length", type=int, default=2400 if pretrain else 7200)
        sub.add_argument("--max-length", type=int, default=20000)
        sub.add_argument("--num-workers", type=int, default=min(32, os.cpu_count() or 1),
                         help="数据索引分词进程数")
        sub.add_argument("--beacon-window", type=int, default=2048 if pretrain else None)
        sub.add_argument("--beacon-stride", type=int)
        sub.add_argument("--beacon-ratio", type=int, nargs="+",
                         default=[2, 4, 8, 16, 32] if pretrain else [2, 4, 8, 16])
        sub.add_argument("--only-train-beacon", action=argparse.BooleanOptionalAction, default=True)
        sub.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction,
                         default=True)
        duration = sub.add_mutually_exclusive_group()
        duration.add_argument("--epochs", type=int, help="完整训练轮数，默认 1")
        duration.add_argument("--steps", type=int, help="优化器更新次数")
        sub.add_argument("--batch-size", type=int, default=1, help="每个进程的微批大小")
        sub.add_argument("--grad-accum", type=int, help="默认按全局 batch 8 设置")
        sub.add_argument("--lr", type=float, default=5e-5 if pretrain else 1e-5)
        sub.add_argument("--warmup-ratio", type=float, default=0.0)
        sub.add_argument("--grad-clip", type=float, default=1.0)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--save-steps", type=int, default=0)
        sub.add_argument("--save-total-limit", type=int, default=1)
        add_swanlab_args(sub, "activation-beacon")

    args = parser.parse_args(argv)
    if args.epochs is None and args.steps is None:
        args.epochs = 1
    for name in ("epochs", "steps", "batch_size", "grad_accum", "lr", "grad_clip",
                 "beacon_window", "beacon_stride", "save_total_limit", "num_workers"):
        value = getattr(args, name)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if not 0 <= args.warmup_ratio <= 1 or args.save_steps < 0:
        parser.error("--warmup-ratio must be in [0, 1] and --save-steps nonnegative")
    if not 1 <= args.min_length <= args.max_length:
        parser.error("expected 1 <= --min-length <= --max-length")
    if args.grad_accum is None:
        global_microbatch = args.batch_size * int(os.environ.get("WORLD_SIZE", "1"))
        args.grad_accum = max(1, 8 // global_microbatch)
    return args


def _records(path):
    """按 UTF-8 字节偏移索引，训练时只读取本批记录。"""
    with path.open(encoding="utf-8", newline="") as stream:
        chunk_size = 65536
        buf = stream.read(chunk_size)
        offset = 0
        while buf.isspace():
            offset += len(buf.encode())
            buf = stream.read(chunk_size)
        if not buf.lstrip().startswith("["):
            stream.seek(0)
            offset = 0
            for line in stream:
                size = len(line.encode())
                if line.strip():
                    yield json.loads(line), offset, size
                offset += size
            return

        decoder = json.JSONDecoder()
        delimiter = "["
        while True:
            start = len(buf) - len(buf.lstrip())
            if start == len(buf):
                offset += len(buf.encode())
                buf = stream.read(chunk_size)
                if buf:
                    continue
                raise ValueError(f"{path}: unterminated JSON array")
            if buf[start] == "]":
                if buf[start + 1:].strip() or any(line.strip() for line in stream):
                    raise ValueError(f"{path}: trailing data after JSON array")
                break
            if not buf.startswith(delimiter, start):
                raise ValueError(f"{path}: expected {delimiter} after JSON record")
            start += len(delimiter)
            while True:
                start = len(buf) - len(buf[start:].lstrip())
                if delimiter == "[" and buf[start:start + 1] == "]":
                    end = start
                    break
                try:
                    row, end = decoder.raw_decode(buf, start)
                    break
                except json.JSONDecodeError as error:
                    # 字符串、Unicode 转义和字面量可能跨块。块中间的语法错误立即报错。
                    if error.pos + 6 < len(buf) and error.msg != "Unterminated string starting at":
                        raise
                    chunk = stream.read(chunk_size)
                    if not chunk:
                        raise
                    buf += chunk
            delimiter = ","
            if end > start:
                offset += len(buf[:start].encode())
                size = len(buf[start:end].encode())
                yield row, offset, size
                offset += size
            buf = buf[end:]


def _encode(row, tokenizer, stage, min_length, max_length):
    if "text" in row:
        ids = tokenizer.encode(
            row["text"], add_special_tokens=False, truncation=True, max_length=max_length,
        )
        if len(ids) < min_length:
            return None
        if len(ids) < max_length and (not ids or ids[-1] != tokenizer.eos_token_id):
            ids.append(tokenizer.eos_token_id)
        return ids, ids

    if stage != "finetune":
        raise ValueError("pretrain requires a text field")
    roles = {"human": "user", "gpt": "assistant"}
    messages = []
    for turn in row["conversations"]:
        if "from" in turn:
            role = roles.get(turn["from"], turn["from"])
            turn = {"role": role, "content": turn["value"]}
        messages.append(turn)

    text = tokenizer.apply_chat_template(messages, tokenize=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded.input_ids
    if not min_length <= len(ids) <= max_length:
        return None
    # 整段只分词一次，按模板的字符边界排除跨界 token。
    labels = [-100] * len(ids)
    for i, turn in enumerate(messages):
        if turn["role"] != "assistant":
            continue
        prefix = tokenizer.apply_chat_template(
            messages[:i], tokenize=False, add_generation_prompt=True,
        )
        answer = tokenizer.apply_chat_template(messages[:i + 1], tokenize=False)
        if not text.startswith(answer) or not answer.startswith(prefix):
            raise ValueError("inconsistent assistant prefix in chat template")
        start = bisect_left(encoded.offset_mapping, len(prefix), key=itemgetter(0))
        stop = bisect_right(encoded.offset_mapping, len(answer.rstrip()), key=itemgetter(1))
        labels[start:stop] = ids[start:stop]
    if all(label == -100 for label in labels[1:]):
        return None
    return ids, labels


class TrainingExamples:
    def __init__(self, records, tokenizer, stage, min_length, max_length):
        self.records = records
        self.tokenizer = tokenizer
        self.stage = stage
        self.min_length = min_length
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, offset, size, _ = self.records[index]
        with path.open("rb") as stream:
            stream.seek(offset)
            row = json.loads(stream.read(size))
        return _encode(row, self.tokenizer, self.stage, self.min_length, self.max_length)


_index_worker_args = None


def _init_index_worker(tokenizer_path, stage, min_length, max_length):
    global _index_worker_args
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, trust_remote_code=False,
    )
    _index_worker_args = (tokenizer, stage, min_length, max_length)


def _index_chunk(items):
    records = []
    for offset, size, payload in items:
        row = json.loads(payload) if isinstance(payload, bytes) else payload
        example = _encode(row, *_index_worker_args)
        if example is not None:
            records.append((offset, size, len(example[0])))
    return records


def _jsonl_chunks(path, chunk_size=256):
    with path.open("rb") as stream:
        offset = 0
        chunk = []
        for raw_line in stream:
            size = len(raw_line)
            if not raw_line.isspace():
                chunk.append((offset, size, raw_line))
                if len(chunk) == chunk_size:
                    yield chunk
                    chunk = []
            offset += size
        if chunk:
            yield chunk


def _index_chunks(path):
    with path.open("rb") as stream:
        first = stream.read(1)
        while first.isspace():
            first = stream.read(1)
    if first == b"[":
        items = ((offset, size, row) for row, offset, size in _records(path))
        while chunk := list(islice(items, 128)):
            yield chunk
    else:
        yield from _jsonl_chunks(path)


def load_examples(train_files, tokenizer, stage, min_length, max_length, seed=42, *,
                  workers=1, tokenizer_path=None, parallel_min_bytes=1 << 20):
    rng = random.Random(seed)
    records = []
    with ExitStack() as stack:
        pool = None
        for spec in train_files:
            match = re.fullmatch(r"(.+?)(?:\[(\d+)\])?", str(spec))
            path = Path(match[1]).expanduser().resolve(strict=True)
            selected = []
            if (workers > 1 and tokenizer_path is not None
                    and path.stat().st_size >= parallel_min_bytes):
                if pool is None:
                    pool = stack.enter_context(multiprocessing.get_context("spawn").Pool(
                        workers, initializer=_init_index_worker,
                        initargs=(str(tokenizer_path), stage, min_length, max_length),
                    ))
                # 按输入顺序收集，保证固定 seed 下的 [N] 抽样与单进程一致。
                chunks = _index_chunks(path)
                for chunk in pool.imap(_index_chunk, chunks):
                    selected.extend((path, *record) for record in chunk)
            else:
                for row, offset, size in _records(path):
                    example = _encode(row, tokenizer, stage, min_length, max_length)
                    if example is not None:
                        selected.append((path, offset, size, len(example[0])))
            if match[2] and int(match[2]) < len(selected):
                selected = rng.sample(selected, int(match[2]))
            records.extend(selected)
    return TrainingExamples(records, tokenizer, stage, min_length, max_length)


def _batches(groups, batch_size, seed, rank, world_size):
    rng = random.Random(seed)
    while True:
        batches = []
        # 之前的整窗会压缩为可见的 KV，padding 只能出现在尾窗。
        for indices in groups.values():
            rng.shuffle(indices)
            width = batch_size * world_size
            for start in range(0, len(indices), width):
                batch = indices[start:start + width]
                # 只补齐 rank 数，保留末尾不足一个 batch 的样本。
                batch.extend(batch[i] for i in range(-len(batch) % world_size))
                batches.append(batch[rank::world_size])
        rng.shuffle(batches)
        yield from batches


def _collate(examples, indices, pad):
    rows = [examples[index] for index in indices]
    width = max(len(ids) for ids, _ in rows)
    inputs = torch.full((len(rows), width), pad, dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    mask = None if min(len(ids) for ids, _ in rows) == width else torch.zeros_like(inputs)
    for i, (ids, targets) in enumerate(rows):
        inputs[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(ids)] = torch.tensor(targets)
        if mask is not None:
            mask[i, :len(ids)] = 1
    return {"input_ids": inputs, "attention_mask": mask, "labels": labels}


def _load_model(args, path, config, device):
    cuda = device.type == "cuda"
    model, info = BeaconQwen3ForCausalLM.from_pretrained(
        path, config=config, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16 if cuda else torch.float32, device_map={"": device},
        attn_implementation="flash_attention_2" if cuda else "eager", output_loading_info=True,
    )
    missing = info["missing_keys"]
    if args.stage == "pretrain":
        missing = [name for name in missing if ".beacon_" not in name]
    if missing or info["unexpected_keys"]:
        raise ValueError(f"incompatible Qwen3 checkpoint: {info}")
    if args.only_train_beacon:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(".beacon_" in name)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.train()


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def _capture_rng(device, model):
    state = {"torch": torch.get_rng_state(), "memory_rng": model.memory.rng.bit_generator.state}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng(state, device, model):
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    model.memory.rng.bit_generator.state = state["memory_rng"]


def _truncate_metrics(metrics_path, max_step):
    if not metrics_path.exists():
        return
    temporary = metrics_path.with_suffix(".jsonl.tmp")
    with metrics_path.open("rb") as source, temporary.open("wb") as target:
        for line in source:
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(row, dict) and type(row.get("step")) is int and row["step"] <= max_step:
                target.write(line.rstrip() + b"\n")
    temporary.replace(metrics_path)


def _list_checkpoints(output_dir):
    paths = (p for p in output_dir.glob("checkpoint-*")
             if re.fullmatch(r"checkpoint-[0-9]+", p.name) and p.is_dir())
    return sorted(paths, key=lambda p: int(p.name.removeprefix("checkpoint-")))


def _find_resume_checkpoint(output_dir, resume_from=None):
    if resume_from is not None:
        if not re.fullmatch(r"checkpoint-[0-9]+", resume_from.name):
            raise ValueError(f"expected a checkpoint-<step> directory: {resume_from}")
        paths = [resume_from.expanduser()]
    else:
        paths = reversed(_list_checkpoints(output_dir))
    for path in paths:
        if (path / "training_state.pt").is_file():
            return path.resolve()
    raise FileNotFoundError(
        f"no complete resumable checkpoint with training_state.pt: {resume_from or output_dir}"
    )


def _restore_master(state, param_names, params, master):
    tensors = state["master"]
    if tensors.keys() != set(param_names):
        raise ValueError("checkpoint master parameter names do not match trainable parameters")
    for name, weight in zip(param_names, master, strict=True):
        tensor = tensors[name]
        if tensor.shape != weight.shape or tensor.dtype != torch.float32:
            raise ValueError(f"expected FP32 master weight {name} with shape {tuple(weight.shape)}")
        weight.detach().copy_(tensor.to(weight.device, dtype=weight.dtype))
    if master is not params:
        for p, weight in zip(params, master, strict=True):
            p.detach().copy_(weight)


def _save_checkpoint(model, tokenizer, args, rank, step, saved, device, run_meta,
                     consumed_batches, elapsed_seconds, param_names, master, optimizer):
    world_size = run_meta["world_size"]
    intermediate = step < run_meta["steps"]
    if intermediate:
        rng = _capture_rng(device, model)
        if world_size > 1:
            all_rngs = [None] * world_size
            dist.all_gather_object(all_rngs, rng)
        else:
            all_rngs = [rng]

    if rank == 0:
        dest = staging = args.output_dir
        if intermediate:
            dest = args.output_dir / f"checkpoint-{step}"
            staging = args.output_dir / f".checkpoint-{step}.tmp"
            if staging.exists():
                shutil.rmtree(staging)
            staging.mkdir()
        model.save_pretrained(staging, max_shard_size="2GB")
        # Transformers 4.57 保存时将 config.dtype 写成字符串。
        model.config.dtype = model.dtype
        tokenizer.save_pretrained(staging)
        if intermediate:
            torch.save({
                "format_version": 1, "step": step, "consumed_batches": consumed_batches,
                "elapsed_seconds": elapsed_seconds, "run_meta": run_meta,
                "master": {name: weight.detach().cpu().clone()
                           for name, weight in zip(param_names, master, strict=True)},
                "optimizer": _to_cpu(optimizer.state_dict()), "rng": all_rngs,
            }, staging / "training_state.pt")
            if dest.exists():
                shutil.rmtree(dest)
            staging.rename(dest)
        saved.append(dest)
        while len(saved) > args.save_total_limit:
            shutil.rmtree(saved.pop(0))
    if world_size > 1:
        dist.barrier()


def _train(args, device, rank, world_size):
    if rank == 0:
        validate_swanlab_credentials(args.swanlab_mode)
    started = perf_counter()
    path = args.model_path if args.stage == "pretrain" else args.checkpoint
    path = path.expanduser().resolve(strict=True)
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir == path:
        raise ValueError("--output-dir must differ from the input model directory")
    resume_dir = None
    if args.resume or args.resume_from is not None:
        resume_dir = _find_resume_checkpoint(args.output_dir, args.resume_from)
    if rank == 0:
        print(f"Activation Beacon {args.stage} | model={path} | train={args.train_file} "
              f"| output={args.output_dir}", flush=True)
    source = json.loads((path / "config.json").read_text())
    if source["model_type"] != "qwen3" or (
        args.stage == "finetune" and source.get("beacon_pos") != "interleave"
    ):
        raise ValueError("expected Qwen3 for pretrain or an interleaved Beacon Qwen3 for finetune")
    if args.beacon_window is None:
        args.beacon_window = source["beacon_window"]
    if args.beacon_stride is None:
        args.beacon_stride = args.beacon_window
    if args.beacon_stride != args.beacon_window or any(
        r <= 0 or args.beacon_stride % r for r in args.beacon_ratio
    ):
        raise ValueError("interleave needs equal window and stride divisible by every ratio")
    config = BeaconQwen3Config.from_pretrained(
        path, local_files_only=True, beacon_window=args.beacon_window,
        beacon_stride=args.beacon_stride, beacon_ratio=args.beacon_ratio,
        beacon_ratio_mix="step-random",
    )
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if rank == 0:
        index_started = perf_counter()
        examples = load_examples(
            args.train_file, tokenizer, args.stage, args.min_length, args.max_length, args.seed,
            workers=args.num_workers, tokenizer_path=path,
        )
        print(f"indexed={len(examples)} | indexing_seconds={perf_counter() - index_started:.1f}",
              flush=True)
    if world_size > 1:
        payload = [examples.records if rank == 0 else None]
        dist.broadcast_object_list(payload, src=0)
        if rank != 0:
            examples = TrainingExamples(
                payload[0], tokenizer, args.stage, args.min_length, args.max_length,
            )
    groups = defaultdict(list)
    for i, (_, _, _, length) in enumerate(examples.records):
        # 上游训练时不在最后一窗插入 Beacon，单窗样本无法更新 Beacon 权重。
        if args.only_train_beacon and length <= args.beacon_window:
            continue
        key = math.ceil(length / args.beacon_window) if args.batch_size * world_size > 1 else 0
        groups[key].append(i)
    if not groups:
        raise ValueError("no trainable examples after length, supervision and Beacon filters")
    width = args.batch_size * world_size
    batches = _batches(groups, args.batch_size, args.seed, rank, world_size)
    batches_per_epoch = sum(math.ceil(len(rows) / width) for rows in groups.values())
    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    steps = args.steps or args.epochs * steps_per_epoch
    warmup = math.ceil(steps * args.warmup_ratio)
    samples = sum(map(len, groups.values()))
    if rank == 0:
        print(f"samples={samples} | ranks={world_size} | steps={steps} "
              f"| batch={args.batch_size} | grad_accum={args.grad_accum}", flush=True)

    # 逐 rank 加载到目标设备，避免两个 4B 模型同时占用 CPU 内存。
    torch.manual_seed(args.seed)
    for r in range(world_size):
        if rank == r:
            model = _load_model(args, path, config, device)
        if world_size > 1:
            dist.barrier()
    train = model
    if world_size > 1:
        train = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=not args.only_train_beacon, gradient_as_bucket_view=True,
        )
    torch.manual_seed(args.seed + rank)
    model.memory.rng = np.random.default_rng(args.seed + rank)
    param_names = [name for name, p in model.named_parameters() if p.requires_grad]
    params = [p for p in model.parameters() if p.requires_grad]
    # CUDA 上仅为可训练参数维护 FP32 主权重，CPU 上直接优化原有参数。
    master = [p.detach().float() for p in params] if device.type == "cuda" else params
    optimizer = torch.optim.AdamW(
        master, lr=args.lr, weight_decay=0.0, fused=(device.type == "cuda"),
    )
    trainable = sum(p.numel() for p in params)
    run_meta = {key: getattr(args, key) for key in (
        "stage", "batch_size", "grad_accum", "seed", "min_length", "max_length", "beacon_window",
        "beacon_stride", "beacon_ratio", "only_train_beacon", "lr", "warmup_ratio", "grad_clip",
    )}
    run_meta.update(world_size=world_size, samples=samples, batches_per_epoch=batches_per_epoch,
                    steps=steps, trainable_params=trainable)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    metrics = args.output_dir / "metrics.jsonl"
    saved = []
    start_step = consumed_batches = 0
    elapsed_offset = 0.0
    if resume_dir is not None:
        state = torch.load(resume_dir / "training_state.pt", map_location="cpu", weights_only=False)
        if state.get("format_version") != 1:
            raise ValueError(f"{resume_dir}: expected training_state.pt with format_version 1")
        start_step = state["step"]
        if not 0 < start_step < steps:
            raise ValueError(f"{resume_dir}: expected 0 < step={start_step} < target steps={steps}")
        if start_step != int(resume_dir.name.removeprefix("checkpoint-")):
            raise ValueError(f"{resume_dir}: inconsistent checkpoint step={start_step}")
        previous = state["run_meta"]
        mismatch = previous.keys() ^ run_meta.keys()
        mismatch.update(k for k in previous.keys() & run_meta.keys() if previous[k] != run_meta[k])
        if mismatch:
            raise ValueError(f"{resume_dir}: run_meta mismatch: {', '.join(sorted(mismatch))}")
        if len(state["rng"]) != world_size:
            raise ValueError(f"{resume_dir}: RNG count differs from world_size")
        _restore_master(state, param_names, params, master)
        optimizer.load_state_dict(state["optimizer"])
        _restore_rng(state["rng"][rank], device, model)
        consumed_batches = state["consumed_batches"]
        elapsed_offset = float(state["elapsed_seconds"])
        del state
        deque(islice(batches, consumed_batches), maxlen=0)
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            saved = [path for path in _list_checkpoints(args.output_dir)
                     if int(path.name.removeprefix("checkpoint-")) <= start_step]
            print(f"resume={resume_dir} | step={start_step}", flush=True)
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"trainable={trainable} | dtype={model.dtype} | device={device}", flush=True)
        train_config = training_config(args, world_size)
        train_config.update(run_meta, dtype=str(model.dtype))
        tracking = swanlab_run(
            args.output_dir, mode=args.swanlab_mode, project=args.swanlab_project,
            run_name=args.swanlab_run_name or default_swanlab_run_name(args.output_dir),
            group=args.swanlab_group or f"activation-beacon_{args.stage}",
            tags=("scope:reproduction", "method:activation-beacon", f"stage:{args.stage}",
                  *args.swanlab_tags),
            config=train_config, device=device, extra_rng=model.memory.rng,
            resume=resume_dir is not None,
        )
    else:
        tracking = nullcontext(lambda step, values: None)
    with tracking as log_swanlab, ExitStack() as stack:
        if rank == 0:
            if resume_dir is not None:
                _truncate_metrics(metrics, start_step)
            mode = "a" if resume_dir is not None else "w"
            log = stack.enter_context(metrics.open(mode, encoding="utf-8"))
        for step in range(start_step + 1, steps + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            step_started = perf_counter()
            count = args.grad_accum
            if args.epochs and step % steps_per_epoch == 0:
                count = batches_per_epoch - (steps_per_epoch - 1) * args.grad_accum
            group = [_collate(examples, batch, pad) for batch in islice(batches, count)]
            # 对整个累积批次的有效目标取平均，忽略提示和 padding。
            counts = [(batch["labels"][:, 1:] != -100).sum().item() for batch in group]
            tokens = torch.tensor(sum(counts), device=device)
            if world_size > 1:
                dist.all_reduce(tokens)
            total = torch.zeros((), device=device)
            optimizer.zero_grad(set_to_none=True)
            if master is not params:
                model.zero_grad(set_to_none=True)
            for i, batch in enumerate(group):
                model.memory.reset()
                sync = world_size == 1 or i == count - 1
                with nullcontext() if sync else train.no_sync():
                    loss = train(**{
                        k: v.to(device, non_blocking=True)
                        for k, v in batch.items() if v is not None
                    }).loss
                    scaled = loss * (counts[i] / tokens.clamp_min(1))
                    (scaled * world_size).backward()
                total += scaled.detach()
            model.memory.reset()
            if master is not params:
                for p, weight in zip(params, master, strict=True):
                    if p.grad is not None:
                        weight.grad = p.grad.float()
            norm = torch.nn.utils.clip_grad_norm_(master, args.grad_clip, error_if_nonfinite=True)
            peak = max(1, warmup)
            scale = step / peak if step <= peak else (steps + 1 - step) / (steps + 1 - peak)
            lr = args.lr * scale
            optimizer.param_groups[0]["lr"] = lr
            optimizer.step()
            if master is not params:
                for p, weight in zip(params, master, strict=True):
                    p.detach().copy_(weight)
            if world_size > 1:
                dist.all_reduce(total)
            consumed_batches += count
            peak_memory_gib = step_peak_memory_gib(device, world_size)
            step_finished = perf_counter()
            elapsed_seconds = elapsed_offset + (step_finished - started)
            if rank == 0:
                record = {"step": step, "loss": total.item(), "grad_norm": norm.item(),
                          "lr": lr, "elapsed_seconds": elapsed_seconds,
                          "step_seconds": step_finished - step_started}
                if peak_memory_gib is not None:
                    record["peak_memory_gib"] = peak_memory_gib
                print(json.dumps(record, allow_nan=False), file=log, flush=True)
                log_swanlab(step, format_train_metrics(record))
                if step == 1 or step % 50 == 0 or step == steps:
                    print(f"step={step}/{steps} | loss={record['loss']:.5g} | lr={lr:.4g} "
                          f"| elapsed={record['elapsed_seconds']:.1f}s", flush=True)
            if step == steps or (args.save_steps and step % args.save_steps == 0):
                _save_checkpoint(model, tokenizer, args, rank, step, saved, device, run_meta,
                                 consumed_batches, elapsed_seconds, param_names, master, optimizer)

    if rank == 0:
        summary = {**train_config, "elapsed_seconds": elapsed_offset + (perf_counter() - started)}
        write_json(args.output_dir / "training_summary.json", summary)
        print(f"saved={args.output_dir} | elapsed={summary['elapsed_seconds']:.1f}s")


def main(argv=None):
    args = parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if world_size > 1:
        timeout = timedelta(minutes=30)
        if device.type == "cuda":
            dist.init_process_group("nccl", timeout=timeout, device_id=device)
        else:
            dist.init_process_group("gloo", timeout=timeout)
    try:
        with torch.autocast(device.type, enabled=False):
            _train(args, device, int(os.environ.get("RANK", "0")), world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
