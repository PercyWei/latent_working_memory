"""从本地 Qwen3 预训练 SSA，再从 PT checkpoint 做选择式微调。"""

import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
import json
import math
import os
from pathlib import Path
import random
import shutil
from time import perf_counter

import torch
from torch import distributed as dist
from torch.distributed.fsdp import (
    CPUOffload,
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel
from transformers import Adafactor, AutoConfig, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from benchmarks.io import write_json
from .modeling_qwen3 import (
    GIST_TOKENS, GistQwen3DecoderLayer, GistQwen3ForCausalLM, ensure_gist_tokens,
)
from .source.ssa.gist_utils import Global_data
from .source.ssa.src.data.gist_input_preprocessor import meta_custom_collate_chunkaug


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("pt", "ft"), required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="FT 使用的 PT checkpoint")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, nargs="+", default=[8])
    parser.add_argument("--meta-gist", type=int, choices=(0, 1), default=0)
    parser.add_argument("--sink-size", type=int, default=3)
    parser.add_argument("--num-previous-chunks", type=int, default=1)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, help="默认按全局 batch 8 设置")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--cpu-offload", action=argparse.BooleanOptionalAction, default=False,
                        help="将 FSDP 分片参数、梯度及优化器状态卸载至 CPU 内存")
    parser.add_argument("--optimizer", choices=("adamw", "adafactor"), default="adamw")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--epochs", type=int)
    duration.add_argument("--steps", type=int)
    parser.add_argument("--save-steps", type=int, default=0, help="默认只保存最后一步")
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.stage == "pt" and args.model_path is None:
        parser.error("pt requires --model-path")
    if args.stage == "ft" and args.checkpoint is None:
        parser.error("ft requires --checkpoint")
    if args.cpu_offload and args.grad_accum is not None and args.grad_accum > 1:
        parser.error("--cpu-offload is unsupported with --grad-accum > 1 under FSDP")
    if len(args.chunk_size) != args.meta_gist + 1 or min(args.chunk_size) < 1:
        parser.error("--chunk-size requires one positive size per gist level")
    if args.lr is None:
        args.lr = 1e-5 if args.stage == "pt" else 5e-6
    if args.epochs is None and args.steps is None:
        args.epochs = 1
    for name in ("batch_size", "grad_accum", "epochs", "steps", "save_total_limit", "top_k",
                 "lr", "grad_clip"):
        value = getattr(args, name)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if min(args.sink_size, args.num_previous_chunks, args.save_steps) < 0:
        parser.error("sink size, previous chunks and save steps must be nonnegative")
    if not 0 <= args.weight_decay < math.inf:
        parser.error("--weight-decay must be nonnegative and finite")
    if not 0 <= args.warmup_ratio <= 1 or not 0 <= args.top_p <= 1:
        parser.error("--warmup-ratio and --top-p must be in [0, 1]")
    return args


@contextmanager
def _runtime(args, tokenizer, gist_ids):
    levels = len(args.chunk_size)
    settings = {
        "gist_token_id": gist_ids[:levels], "gist_token": GIST_TOKENS[:levels],
        "pad_token_id": tokenizer.pad_token_id, "chunk_size": args.chunk_size,
        "sink_size": args.sink_size, "num_previous_chunks": args.num_previous_chunks,
        "top_k_override": args.top_k, "top_p": args.top_p, "use_nsa_gqa": True,
        "add_raw": False, "last_pos": None, "attn_impl": "ref",
    }
    previous = {key: getattr(Global_data, key) for key in settings}
    try:
        for key, value in settings.items():
            setattr(Global_data, key, value)
        yield
    finally:
        for key, value in previous.items():
            setattr(Global_data, key, value)


def _index(path):
    """各进程只保留偏移和长度。JSONL 按微批随机读取。"""
    lengths, offsets = [], []
    with path.open("rb") as stream:
        offset = 0
        for line in stream:
            row = json.loads(line)
            length = row["length"]
            if not length == len(row["input_ids"]) == len(row["labels"]):
                raise ValueError(f"{path} at byte {offset}: inconsistent lengths")
            lengths.append(length)
            offsets.append(offset)
            offset += len(line)
    if not lengths:
        raise ValueError(f"no training samples in {path}")
    return lengths, offsets


def _batches(lengths, batch_size, seed, rank, world_size):
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    order.sort(key=lengths.__getitem__)
    size = batch_size * world_size
    batches = []
    for start in range(0, len(order), size):
        group = order[start:start + size]
        # 只在最后一个全局微批补齐进程数，避免某个 rank 提前结束。
        group += [group[i % len(group)] for i in range(-len(group) % world_size)]
        batches.append(group[rank::world_size])
    rng.shuffle(batches)
    return batches


def _collate(rows, device, meta_gist):
    if meta_gist == 0:
        length = max(row["length"] for row in rows)
        starts = [length - row["length"] for row in rows]
        positions = torch.arange(length) - torch.tensor(starts)[:, None]
        batch = {"attention_mask": (positions >= 0).to(device), "compact_gist_mask": True}
        for field, pad in (("input_ids", Global_data.pad_token_id), ("labels", -100)):
            padded = [[pad] * start + row[field] for start, row in zip(starts, rows, strict=True)]
            batch[field] = torch.tensor(padded, dtype=torch.long).to(device)
        return batch

    for row in rows:
        row["attention_mask"] = [1] * row["length"]
    # 上游会构造多张 L×L 临时张量。直接在本卡构造，避免两进程耗尽宿主内存。
    with torch.device(device):
        batch = meta_custom_collate_chunkaug(rows)
        # 上游 attention_mask 以 pad ID 左填充。Qwen3 的 pad ID 非零。
        if len(rows) > 1:
            length = batch["input_ids"].size(1)
            starts = length - torch.tensor([row["length"] for row in rows])
            positions = torch.arange(length) - starts[:, None]
            batch["attention_mask"] = positions >= 0
            sink = (positions >= 0) & (positions < Global_data.sink_size)
            batch["attention_mask_gist"] |= sink[:, None, None, :]
    return batch


def _wrap_fsdp(model, device, cpu_offload=False):
    def materialize(module):
        # FSDP 逐模块调用 to_empty。共享权重只分配一次，不能让两端在不同 rank
        # 上得到不同数量的参数，否则 sync_module_states 无法对应。
        if module is model.lm_head and model.config.tie_word_embeddings:
            return
        module.to_empty(device=device, recurse=False)
        if module is model.model.embed_tokens and model.config.tie_word_embeddings:
            model.lm_head.weight = module.weight

    # 长上下文的 RoPE 频率始终用 FP32，避免 FSDP 把 inv_freq 舍入至 BF16。
    model.model.rotary_emb = Qwen3RotaryEmbedding(model.config, device=device)
    return FSDP(
        model, device_id=device, sharding_strategy=ShardingStrategy.FULL_SHARD,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        auto_wrap_policy=partial(
            transformer_auto_wrap_policy, transformer_layer_cls={GistQwen3DecoderLayer},
        ),
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16,
        ),
        ignored_modules=[model.model.rotary_emb],
        use_orig_params=True, sync_module_states=True, param_init_fn=materialize,
    )


def _load_model(args, device, rank, world_size):
    path = args.model_path if args.stage == "pt" else args.checkpoint
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if config.model_type != "qwen3":
        raise ValueError(f"expected Qwen3, got {config.model_type}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if args.stage == "ft" and not set(GIST_TOKENS).issubset(tokenizer.additional_special_tokens):
        raise ValueError("--checkpoint must contain the PT gist tokens")
    config._attn_implementation = "sdpa" if device.type == "cuda" else "eager"
    use_fsdp = device.type == "cuda" and (world_size > 1 or dist.is_initialized())
    # BF16 只用于 FSDP 计算。分片前在 CPU 加载，保留优化器更新所需的 FP32 主权重。
    if rank == 0:
        model = GistQwen3ForCausalLM.from_pretrained(
            path, config=config, dtype=torch.float32, local_files_only=True,
            device_map={"": "cpu" if use_fsdp else device},
        )
    else:
        with torch.device("meta"):
            model = GistQwen3ForCausalLM(config).float()
    ids = ensure_gist_tokens(model, tokenizer)
    model.selective = model.config.selective = args.stage == "ft"
    model.train()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if use_fsdp:
        model = _wrap_fsdp(model, device, cpu_offload=args.cpu_offload)
    elif world_size > 1:
        if rank:
            model.to_empty(device=device)
            model.tie_weights()
        model = DistributedDataParallel(model)
    return model, tokenizer, ids


def _optimizer(model, args):
    decay, no_decay = [], []
    matrices = {}
    for name, param in model.named_parameters():
        layer_name, _, field = name.rpartition(".")
        layer = model.get_submodule(layer_name)
        # FSDP use_orig_params 暴露一维分片，按所属层识别原本的矩阵。
        matrix_shard = (isinstance(model, FSDP) and field == "weight"
                        and isinstance(layer, (torch.nn.Linear, torch.nn.Embedding)))
        if args.optimizer == "adafactor" and matrix_shard:
            # 完整行分片可用共享存储的二维视图分解二阶矩，跨行切断的分片保留一维。
            cols = layer.in_features if isinstance(layer, torch.nn.Linear) else layer.embedding_dim
            if param.numel() and param.numel() % cols == 0:
                matrices[param] = param.detach().view(-1, cols)
        exempt = (
            field == "bias" or "norm" in name.lower() or "norm" in type(layer).__name__.lower()
            or (param.ndim < 2 and not matrix_shard)
        )
        group = no_decay if exempt else decay
        group.append(matrices.get(param, param))
    groups = [{"params": decay, "weight_decay": args.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    if args.optimizer == "adamw":
        all_cuda = bool(decay or no_decay) and all(p.is_cuda for p in (*decay, *no_decay))
        if all_cuda and not getattr(args, "cpu_offload", False):
            return torch.optim.AdamW(groups, lr=args.lr, fused=True), matrices
        return torch.optim.AdamW(groups, lr=args.lr, foreach=False), matrices
    optimizer = Adafactor(groups, lr=args.lr, relative_step=False, scale_parameter=False,
                          warmup_init=False)
    return optimizer, matrices


def _save(model, tokenizer, args, rank, step, saved, device):
    path = args.output_dir / f"checkpoint-{step}"
    state = None
    if isinstance(model, FSDP):
        options = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, options):
            state = model.state_dict()
    if rank == 0:
        base = model.module if isinstance(model, (FSDP, DistributedDataParallel)) else model
        if device.type == "cuda":
            if state is None:
                state = base.state_dict()
            if base.config.tie_word_embeddings:
                # 汇集或转换时共享权重可能变成两个独立张量。
                del state["lm_head.weight"]
            for name, value in state.items():
                state[name] = value.cpu().bfloat16()
            base.config.dtype = torch.bfloat16
        base.save_pretrained(path, state_dict=state, max_shard_size="1GB")
        if device.type == "cuda":
            # Transformers 4.57 的 save_pretrained 按训练参数的 dtype 覆盖了配置。
            base.config.dtype = torch.bfloat16
            base.config.save_pretrained(path)
        tokenizer.save_pretrained(path)
        saved.append(path)
        if len(saved) > args.save_total_limit:
            shutil.rmtree(saved.pop(0))
        print(f"saved={path}", flush=True)
    if dist.is_initialized():
        dist.barrier()


def _update(model, optimizer, matrices, stream, groups, offsets, args, device, world_size):
    # 全局按有效标签数归一化，避免短回答与长回放在同一步中被赋予相同权重。
    batches, counts = [], []
    for indices in groups:
        rows = []
        for index in indices:
            stream.seek(offsets[index])
            rows.append(json.loads(stream.readline()))
        count = sum(r["length"] - 1 - r["labels"][1:].count(-100) for r in rows)
        if not count:
            raise ValueError("batch has no supervised next tokens")
        batches.append(rows)
        counts.append(count)
    tokens = torch.tensor(sum(counts), device=device)
    if world_size > 1:
        dist.all_reduce(tokens)

    total = torch.zeros((), device=device)
    for rows, count in zip(batches, counts, strict=True):
        inputs = _collate(rows, device, args.meta_gist)
        loss = model(**inputs, use_cache=False).loss
        total += loss.detach() * count
        # FSDP 每个微批都执行 reduce-scatter，避免 no_sync 暂存整份未分片梯度。
        (loss * (world_size * count / tokens)).backward()
        del inputs, loss
    if world_size > 1:
        dist.all_reduce(total)
    if isinstance(model, FSDP):
        norm = model.clip_grad_norm_(args.grad_clip)
    else:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    loss, norm = (total / tokens).item(), norm.item()
    if not math.isfinite(loss) or not math.isfinite(norm):
        raise FloatingPointError(f"loss={loss} grad_norm={norm}")
    for param, view in matrices.items():
        view.set_(param.detach().view_as(view))
        view.grad = param.grad.view_as(view)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for param in matrices:
        param.grad = None
    return loss, norm


def _train(args, device, rank, world_size):
    start = perf_counter()
    torch.manual_seed(args.seed)
    if args.grad_accum is None:
        args.grad_accum = max(1, 8 // (args.batch_size * world_size))
    if args.cpu_offload and args.grad_accum > 1:
        raise ValueError(
            "--cpu-offload is unsupported with grad_accum > 1 under FSDP; "
            "use --grad-accum 1 or disable --cpu-offload"
        )
    lengths, offsets = _index(args.train_file)
    steps_per_epoch = math.ceil(len(lengths) / (world_size * args.batch_size * args.grad_accum))
    steps = args.steps or steps_per_epoch * args.epochs
    warmup = math.ceil(steps * args.warmup_ratio)
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"SSA {args.stage} | train={args.train_file} | output={args.output_dir} "
              f"| samples={len(lengths):,} | ranks={world_size} | steps={steps}", flush=True)

    model, tokenizer, ids = _load_model(args, device, rank, world_size)
    metadata = args.train_file.with_name("preparation.json")
    if metadata.exists():
        prepared = json.loads(metadata.read_text(encoding="utf-8"))
        for key, value in (("mode", args.stage), ("gist_token_ids", ids),
                           ("chunk_size", args.chunk_size), ("sink_size", args.sink_size)):
            if prepared[key] != value:
                raise ValueError(f"{metadata}: expected {key}={value}, got {prepared[key]}")
    optimizer, matrices = _optimizer(model, args)
    torch.manual_seed(args.seed + rank)
    saved = []
    metrics = args.output_dir / "metrics.jsonl"
    step = 0
    with (
        _runtime(args, tokenizer, ids),
        args.train_file.open("rb") as stream,
        metrics.open("w", encoding="utf-8") if rank == 0 else nullcontext() as log,
    ):
        for epoch in range(math.ceil(steps / steps_per_epoch)):
            batches = _batches(lengths, args.batch_size, args.seed + epoch, rank, world_size)
            for i in range(0, len(batches), args.grad_accum):
                if step < warmup:
                    scale = (step + 1) / warmup
                else:
                    progress = (step - warmup) / (steps - warmup)
                    scale = 0.5 * (1 + math.cos(math.pi * progress))
                lr = args.lr * scale
                for group in optimizer.param_groups:
                    group["lr"] = lr
                loss, norm = _update(
                    model, optimizer, matrices, stream, batches[i:i + args.grad_accum],
                    offsets, args, device, world_size,
                )
                step += 1
                if rank == 0:
                    row = {"step": step, "loss": loss, "grad_norm": norm, "lr": lr,
                           "elapsed_seconds": perf_counter() - start}
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    print(f"step={step}/{steps} | loss={loss:.5f} | grad_norm={norm:.4f} "
                          f"| lr={lr:.3g}", flush=True)
                if step == steps or (args.save_steps and step % args.save_steps == 0):
                    _save(model, tokenizer, args, rank, step, saved, device)
                if step == steps:
                    break

    if rank == 0:
        summary = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        summary.update(
            steps=step, world_size=world_size, selective=args.stage == "ft", gist_token_ids=ids,
            num_samples=len(lengths), final_checkpoint=str(saved[-1]),
            elapsed_seconds=perf_counter() - start,
        )
        write_json(args.output_dir / "training_summary.json", summary)
        print(f"elapsed={summary['elapsed_seconds']:.1f}s", flush=True)


def main(argv=None):
    args = parse_args(argv)
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    distributed = world_size > 1 or (device.type == "cuda" and "LOCAL_RANK" in os.environ)
    if distributed:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    try:
        with torch.autocast(device.type, enabled=False):
            _train(args, device, rank, world_size)
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
