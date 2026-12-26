"""PISCO 自编码与续写预训练、仅压缩文档的 QA 微调。"""

import argparse
from contextlib import ExitStack, nullcontext
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
from time import perf_counter

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, DataLoader, Dataset, DistributedSampler
from transformers import get_linear_schedule_with_warmup

from benchmarks.io import write_json
from latent_working_memory.prompts import QA_SYSTEM_PROMPT, QAInputBuilder, qa_input_format
from reproductions.tracking import (
    add_swanlab_args, default_swanlab_run_name, format_train_metrics, step_peak_memory_gib,
    swanlab_run, validate_swanlab_credentials,
)
from .modeling import (
    PISCOModel, load_pisco_checkpoint, n_mem, read_checkpoint_config, save_pisco_checkpoint,
    validate_window,
)
from .source.pisco.pisco.collator_utils import chunk_random_no_tiny_tail, mask_before_mem


def _clean(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expected nonempty training text")
    return text.replace("<MEM>", "< MEM >").replace("<AE>", "< AE >")


def _finetune_query(example):
    query = example.get("query", example.get("question"))
    if query is not None and not isinstance(query, str):
        raise ValueError("expected a string for query or question")
    return query if query and query.strip() else None


def _pad(rows, pad_id):
    if pad_id is None:
        raise ValueError("PISCO training requires a PAD or BOS token")
    ids = pad_sequence([torch.tensor(row) for row in rows], batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(row) for row in rows])
    return ids, (torch.arange(ids.size(1)) < lengths[:, None]).long()


class _Collator:
    def __init__(self, model, compressor_max_length, decoder_max_length):
        validate_window(compressor_max_length, model.compr_rate)
        self.compressor = model.compressor_tokenizer
        self.decoder = model.decoder_tokenizer
        self.compr_rate = model.compr_rate
        self.compressor_max_length = compressor_max_length
        self.decoder_max_length = decoder_max_length
        self.compressor_mem_id = model.compressor_mem_token_id
        self.decoder_mem_id = model.decoder_mem_token_id

    def __call__(self, examples):
        sources, rows, starts = [], [], []
        for example in examples:
            chunks, before, after, target = self._example(example)
            count = 0
            for chunk in chunks:
                slots = n_mem(len(chunk), self.compr_rate)
                sources.append(chunk + [self.compressor_mem_id] * slots)
                count += slots
            prefix = before + [self.decoder_mem_id] * count + after
            # 只截断目标，保留完整提示、记忆和最后的 EOS。
            budget = self.decoder_max_length - len(prefix) - 1
            if budget < 1 or not target:
                raise ValueError("decoder-max-length must leave room for a nonempty target and EOS")
            starts.append(len(prefix))
            rows.append(prefix + target[:budget] + [self.decoder.eos_token_id])

        enc, enc_mask = _pad(sources, self.compressor.pad_token_id)
        ids, mask = _pad(rows, self.decoder.pad_token_id)
        labels = self._labels(ids, starts)
        labels[torch.isin(ids, torch.tensor(self.decoder.all_special_ids))] = -100
        # EOS 可能与 PAD 或 BOS 共用 ID，只监督每个样本显式追加的结束位置。
        labels[torch.arange(len(rows)), mask.sum(dim=1) - 1] = self.decoder.eos_token_id
        return {
            "compressor_input_ids": enc, "compressor_attention_mask": enc_mask,
            "decoder_input_ids": ids, "decoder_attention_mask": mask, "labels": labels,
        }


class PretrainingCollator(_Collator):
    def __init__(self, model, compressor_max_length=128, decoder_max_length=512, ae_ratio=0.5,
                 *, seed=None, rank=0):
        super().__init__(model, compressor_max_length, decoder_max_length)
        self.ae_ratio = ae_ratio
        self.seed = seed
        self.rank = rank
        self.ae_id = model.ae_token_id
        self.bos = [] if self.decoder.bos_token_id is None else [self.decoder.bos_token_id]

    def collate_batch(self, rows, epoch, batch_idx):
        if self.seed is None:
            return self(rows)
        # 上游随机分块使用全局 random，按批设种子后恢复调用方状态。
        saved = random.getstate()
        try:
            random.seed(f"{self.seed}:{self.rank}:{epoch}:{batch_idx}")
            return self(rows)
        finally:
            random.setstate(saved)

    def _example(self, example):
        text = _clean(example["text"])
        width = self.compressor_max_length
        ids = self.compressor.encode(text, add_special_tokens=False, truncation=True,
                                     max_length=width + self.decoder_max_length)
        if random.random() < self.ae_ratio or len(ids) == 1:
            chunks = chunk_random_no_tiny_tail(ids[:self.decoder_max_length], width)
            target = self.decoder.encode(text, add_special_tokens=False, truncation=True,
                                         max_length=self.decoder_max_length)
            return chunks, [self.ae_id], self.bos, target

        # 沿用上游的混合上下文，解码器可见一小段明文，压缩中段，预测后段。
        clear = random.randint(0, min(31, width))
        split = min(clear + width, len(ids) // 2)
        clear = min(clear, split // 2)
        past = self.compressor.decode(ids[:clear], clean_up_tokenization_spaces=False)
        future = self.compressor.decode(ids[split:], clean_up_tokenization_spaces=False)
        before = self.bos + self.decoder.encode(past, add_special_tokens=False)
        target = self.decoder.encode(future, add_special_tokens=False)
        return [ids[clear:split]], before, [], target

    def _labels(self, ids, starts):
        # 必须在屏蔽特殊标记之前，从原始输入定位最后一个 <MEM>。
        return mask_before_mem(ids, self.decoder_mem_id)


class FineTuningCollator(_Collator):
    def __init__(self, model, compressor_max_length=128, decoder_max_length=512, topk_docs=None):
        super().__init__(model, compressor_max_length, decoder_max_length)
        self.topk_docs = topk_docs
        parts = QAInputBuilder(self.decoder, qa_input_format(self.decoder), QA_SYSTEM_PROMPT).parts()
        self.before = self.decoder.encode(parts.prefix, add_special_tokens=False)
        self.suffix = parts.suffix

    def _example(self, example):
        docs = example["docs"]
        if isinstance(docs, str):
            docs = [docs]
        if not isinstance(docs, list) or not docs:
            raise ValueError("docs must be a string or a nonempty list of strings")
        chunks = [self.compressor.encode(_clean(doc), add_special_tokens=False, truncation=True,
                                         max_length=self.compressor_max_length)
                  for doc in docs[:self.topk_docs]]
        query = _clean(_finetune_query(example))
        answer = example.get("mistral_label", example.get("answer"))
        if isinstance(answer, list):
            if not all(isinstance(s, str) for s in answer):
                raise ValueError("expected a list of answer strings")
            answer = next((s for s in answer if s.strip()), None)
        after = self.decoder.encode("\n\n" + query + self.suffix, add_special_tokens=False)
        target = self.decoder.encode(_clean(answer), add_special_tokens=False)
        return chunks, self.before, after, target

    def _labels(self, ids, starts):
        # starts 是逐行拼接所得的真实答案起点，右补齐不改变起点。
        return ids.masked_fill(torch.arange(ids.size(1)) < torch.tensor(starts)[:, None], -100)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("pretrain", "finetune"), required=True)
    parser.add_argument("--model-path", type=Path, required=True, help="本地解码器基座目录")
    parser.add_argument("--compressor-path", type=Path, help="预训练用的本地压缩器目录")
    parser.add_argument("--init-checkpoint", type=Path, help="微调所需的预训练 checkpoint")
    parser.add_argument("--train-file", type=Path, required=True, help="本地 JSONL 文件")
    parser.add_argument("--output-dir", type=Path, required=True)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true", help="从输出目录最新的完整断点续训")
    resume.add_argument("--resume-from", type=Path, help="从指定的 checkpoint-<step> 目录续训")
    parser.add_argument("--compr-rate", type=int, default=16)
    parser.add_argument("--compressor-max-length", type=int, default=128)
    parser.add_argument("--decoder-max-length", type=int, default=512)
    parser.add_argument("--ae-ratio", type=float, default=0.5)
    parser.add_argument("--mlp-hidden-dim", type=int, default=4096)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--topk-docs", type=int)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, help="优化器更新次数")
    duration.add_argument("--epochs", type=int, help="完整遍历数据的次数，默认 1")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--save-total-limit", type=int, default=0, help="保留的中间断点数，0 不限")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                        help="局部编译 MLP 和 RMSNorm，默认仅在 CUDA 启用")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--num-workers", type=int, help="预取进程数，CUDA 默认 4，CPU 默认 0")
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--max-samples", type=int)
    add_swanlab_args(parser, "pisco")
    args = parser.parse_args(argv)
    if args.stage == "pretrain" and (not args.compressor_path or args.init_checkpoint):
        parser.error("--stage pretrain requires --compressor-path and excludes --init-checkpoint")
    if args.stage == "finetune" and (not args.init_checkpoint or args.compressor_path):
        parser.error("--stage finetune requires --init-checkpoint and excludes --compressor-path")
    for name in ("compr_rate", "compressor_max_length", "decoder_max_length", "mlp_hidden_dim",
                 "lora_r", "topk_docs", "steps", "epochs", "batch_size", "grad_accum", "lr",
                 "max_grad_norm", "logging_steps", "max_samples"):
        value = getattr(args, name)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.save_steps < 0:
        parser.error("--save-steps must be nonnegative")
    if args.save_total_limit < 0:
        parser.error("--save-total-limit must be nonnegative")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.resume_from is not None:
        args.resume_from = args.resume_from.expanduser().resolve()
    if not 0 <= args.ae_ratio <= 1 or not 0 <= args.warmup_ratio <= 1:
        parser.error("--ae-ratio and --warmup-ratio must be in [0, 1]")
    if args.weight_decay < 0 or not math.isfinite(args.weight_decay):
        parser.error("--weight-decay must be finite and nonnegative")
    if args.steps is None and args.epochs is None:
        args.epochs = 1
    for key in ("model_path", "compressor_path", "init_checkpoint", "train_file", "output_dir"):
        path = getattr(args, key)
        if path is not None:
            setattr(args, key, path.expanduser().resolve(strict=key != "output_dir"))
    return args


def _build_offsets(stream, stage, max_samples):
    """先排除空问题，再按有效样本数截取，供各进程分片采样。"""
    offsets = []
    skipped = 0
    while len(offsets) != max_samples:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            break
        if stage == "finetune" and _finetune_query(json.loads(line)) is None:
            skipped += 1
            continue
        offsets.append(offset)
    return offsets, skipped


class _JsonlBatchDataset(Dataset):
    """一个索引对应一批，文件句柄只在实际读取数据的进程中打开。"""

    def __init__(self, train_file, offsets, batch_indices, epoch, start_batch_idx, collate):
        self.train_file = train_file
        self.offsets = offsets
        self.batch_indices = batch_indices
        self.epoch = epoch
        self.start_batch_idx = start_batch_idx
        self.collate = collate
        self._stream = None

    def __getstate__(self):
        return {**vars(self), "_stream": None}

    def __len__(self):
        return len(self.batch_indices)

    def __getitem__(self, k):
        if self._stream is None:
            self._stream = self.train_file.open("rb")
        indices = self.batch_indices[k]
        rows = []
        for i in indices:
            self._stream.seek(self.offsets[i])
            row = json.loads(self._stream.readline())
            rows.append(row)
        collate_batch = getattr(self.collate, "collate_batch", None)
        if collate_batch is not None:
            return collate_batch(rows, self.epoch, self.start_batch_idx + k)
        return self.collate(rows)

    def close(self):
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def __del__(self):
        self.close()


def _batches(train_file, offsets, sampler, batch_size, collate, *,
             start_consumed=0, num_workers=0, pin_memory=False):
    batches_per_epoch = math.ceil(len(sampler) / batch_size)
    epoch, skip = divmod(start_consumed, batches_per_epoch)
    while True:
        sampler.set_epoch(epoch)
        batch_indices = list(BatchSampler(sampler, batch_size, drop_last=False))
        if skip:
            batch_indices = batch_indices[skip:]
        dataset = _JsonlBatchDataset(train_file, offsets, batch_indices, epoch, skip, collate)
        try:
            if num_workers or pin_memory:
                # 创建迭代器会抽取 worker 种子，不能消耗模型 dropout 的随机数。
                yield from DataLoader(
                    dataset, batch_size=None, num_workers=num_workers, pin_memory=pin_memory,
                    prefetch_factor=2 if num_workers else None,
                    generator=torch.Generator().manual_seed(epoch),
                )
            else:
                for i in range(len(dataset)):
                    yield dataset[i]
        finally:
            dataset.close()
        epoch += 1
        skip = 0


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def _capture_rng(device):
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def _list_checkpoints(output_dir):
    paths = (p for p in output_dir.glob("checkpoint-*")
             if re.fullmatch(r"checkpoint-[0-9]+", p.name) and p.is_dir())
    return sorted(paths, key=lambda p: int(p.name.removeprefix("checkpoint-")))


def _prune_checkpoints(saved, limit):
    while limit > 0 and len(saved) > limit:
        shutil.rmtree(saved.pop(0))


def _find_resume_checkpoint(output_dir, resume_from=None):
    if resume_from is not None:
        if not re.fullmatch(r"checkpoint-[0-9]+", resume_from.name):
            raise ValueError(f"expected a checkpoint-<step> directory: {resume_from}")
        paths = [resume_from]
    else:
        paths = reversed(_list_checkpoints(output_dir))
    for path in paths:
        if (path / "trainer_state.pt").is_file():
            return path
    raise FileNotFoundError(
        f"no complete resumable checkpoint with trainer_state.pt: {resume_from or output_dir}"
    )


def _truncate_metrics(metrics_path, max_step):
    if not metrics_path.exists():
        return

    def reject_constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    temporary = metrics_path.with_suffix(".jsonl.tmp")
    with metrics_path.open("rb") as source, temporary.open("wb") as target:
        for line in source:
            try:
                row = json.loads(line, parse_constant=reject_constant)
            except ValueError:
                continue
            if isinstance(row, dict) and type(row.get("step")) is int and row["step"] <= max_step:
                target.write(line.rstrip() + b"\n")
    temporary.replace(metrics_path)


def _restore_training_state(path, run_meta, optimizer, schedule, device, rank):
    state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=True)
    if type(state.get("format_version")) is not int or state["format_version"] != 1:
        raise ValueError(f"{path}: expected trainer_state.pt with format_version 1")
    step = state["step"]
    if type(step) is not int or not 0 < step < run_meta["steps"]:
        raise ValueError(f"{path}: expected 0 < step={step} < target steps={run_meta['steps']}")
    if step != int(path.name.removeprefix("checkpoint-")):
        raise ValueError(f"{path}: inconsistent checkpoint step={step}")
    previous = state["run_meta"]
    mismatch = previous.keys() ^ run_meta.keys()
    mismatch.update(k for k in previous.keys() & run_meta.keys()
                    if type(previous[k]) is not type(run_meta[k]) or previous[k] != run_meta[k])
    if mismatch:
        raise ValueError(f"{path}: run_meta mismatch: {', '.join(sorted(mismatch))}")
    if len(state["rng"]) != run_meta["world_size"]:
        raise ValueError(f"{path}: RNG count differs from world_size")

    consumed = state["consumed_batches"]
    per_epoch = run_meta["batches_per_epoch"]
    accum = run_meta["grad_accum"]
    expected = step * accum
    if run_meta["epochs"] is not None:
        # 按轮训练时，每轮最后一步只累积剩余的批次。
        epochs, remaining = divmod(step, math.ceil(per_epoch / accum))
        expected = epochs * per_epoch + remaining * accum
    if (any(type(state[k]) is not int for k in ("epoch", "batches_in_epoch", "consumed_batches"))
            or consumed != expected
            or divmod(consumed, per_epoch) != (state["epoch"], state["batches_in_epoch"])):
        raise ValueError(f"{path}: inconsistent consumed_batches or epoch position")
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["scheduler"])
    _restore_rng(state["rng"][rank], device)
    return step, consumed, float(state["elapsed_seconds"])


def _save_intermediate_checkpoint(model, args, rank, device, step, saved, run_meta,
                                  consumed_batches, elapsed_seconds, optimizer, schedule, settings):
    world_size = run_meta["world_size"]
    rng = _capture_rng(device)
    if world_size > 1:
        all_rngs = [None] * world_size
        dist.all_gather_object(all_rngs, rng)
    else:
        all_rngs = [rng]
    if rank == 0:
        dest = args.output_dir / f"checkpoint-{step}"
        staging = args.output_dir / f".checkpoint-{step}.tmp"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        save_pisco_checkpoint(model, staging, args.stage, step=step, training=settings)
        epoch, batches_in_epoch = divmod(consumed_batches, run_meta["batches_per_epoch"])
        torch.save({
            "format_version": 1, "step": step, "epoch": epoch, "batches_in_epoch": batches_in_epoch,
            "consumed_batches": consumed_batches, "elapsed_seconds": elapsed_seconds,
            "run_meta": run_meta, "optimizer": _to_cpu(optimizer.state_dict()),
            "scheduler": schedule.state_dict(), "rng": all_rngs,
        }, staging / "trainer_state.pt.tmp")
        os.replace(staging / "trainer_state.pt.tmp", staging / "trainer_state.pt")
        if dest.exists():
            shutil.rmtree(dest)
        staging.rename(dest)
        saved.append(dest)
        _prune_checkpoints(saved, args.save_total_limit)
    if world_size > 1:
        dist.barrier()


def _train(args, device, stream, rank, world_size):
    if rank == 0:
        validate_swanlab_credentials(args.swanlab_mode)
    resume_dir = None
    if args.resume or args.resume_from is not None:
        resume_dir = _find_resume_checkpoint(args.output_dir, args.resume_from)
    started = perf_counter()
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_compile = (device.type == "cuda") if args.compile is None else args.compile
    num_workers = (4 if device.type == "cuda" else 0) if args.num_workers is None else args.num_workers
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if rank == 0:
        print(f"PISCO {args.stage} | decoder={args.model_path} | device={device} | ranks={world_size}")
        print(f"train={args.train_file} | init={args.init_checkpoint or args.compressor_path} "
              f"| output={args.output_dir}")
    if resume_dir is not None:
        if read_checkpoint_config(resume_dir)["stage"] != args.stage:
            raise ValueError(f"{resume_dir}: checkpoint stage mismatch, expected {args.stage}")
        model = load_pisco_checkpoint(resume_dir, args.model_path, device)
        if args.stage == "pretrain" and (
            model.compr_rate, model.connector[0].out_features, model.lora_r_decoder,
        ) != (args.compr_rate, args.mlp_hidden_dim, args.lora_r):
            raise ValueError(f"{resume_dir}: pretrain compr_rate, mlp_hidden_dim or lora_r mismatch")
    elif args.stage == "pretrain":
        model = PISCOModel(args.compressor_path, args.model_path, device, args.compr_rate,
                           args.mlp_hidden_dim, args.lora_r)
    else:
        if read_checkpoint_config(args.init_checkpoint)["stage"] != "pretrain":
            raise ValueError("--init-checkpoint must be a pretrain checkpoint")
        model = load_pisco_checkpoint(args.init_checkpoint, args.model_path, device)
    if args.stage == "pretrain":
        collate = PretrainingCollator(model, args.compressor_max_length, args.decoder_max_length,
                                      args.ae_ratio, seed=args.seed, rank=rank)
    else:
        collate = FineTuningCollator(model, args.compressor_max_length, args.decoder_max_length,
                                     args.topk_docs)

    offsets, skipped = _build_offsets(stream, args.stage, args.max_samples)
    if rank == 0 and skipped:
        print(f"skipped_empty_queries={skipped}")
    if not offsets:
        raise ValueError(f"{args.train_file}: no training examples")
    sampler = DistributedSampler(offsets, num_replicas=world_size, rank=rank, seed=args.seed)
    batches_per_epoch = math.ceil(len(sampler) / args.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    steps = args.steps if args.steps is not None else args.epochs * steps_per_epoch
    model.train()
    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    if use_compile:
        model.compile_submodules()
    train_model = model
    if world_size > 1:
        train_model = DistributedDataParallel(
            model, device_ids=[device.index],
            find_unused_parameters=not model.compressor.config.tie_word_embeddings,
        )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay,
                                  fused=device.type == "cuda")
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps * args.warmup_ratio), steps)
    settings = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items() if not k.startswith("swanlab_")
    }
    settings.update(steps=steps, world_size=world_size, num_samples=len(offsets),
                    compr_rate=model.compr_rate, mlp_hidden_dim=model.connector[0].out_features,
                    lora_r=model.lora_r_decoder, query_dependent=False,
                    trainable_parameters=sum(p.numel() for p in trainable))
    settings.update(compile=use_compile, num_workers=num_workers, batches_per_epoch=batches_per_epoch)
    stage_keys = ("ae_ratio",) if args.stage == "pretrain" else ("topk_docs",)
    run_meta = {key: settings[key] for key in (
        "stage", "seed", "steps", "epochs", "world_size", "batch_size", "grad_accum",
        "num_samples", "batches_per_epoch", "lr", "warmup_ratio", "weight_decay", "max_grad_norm",
        "compr_rate", "compressor_max_length", "decoder_max_length", "mlp_hidden_dim", "lora_r",
        *stage_keys,
    )}
    start_step = consumed_batches = 0
    elapsed_offset = 0.0
    if resume_dir is not None:
        start_step, consumed_batches, elapsed_offset = _restore_training_state(
            resume_dir, run_meta, optimizer, schedule, device, rank,
        )
    batches = _batches(
        args.train_file, offsets, sampler, args.batch_size, collate,
        start_consumed=consumed_batches, num_workers=num_workers, pin_memory=device.type == "cuda",
    )
    saved = []
    if rank == 0:
        print(f"samples={len(offsets)} | steps={steps} | batch={args.batch_size} "
              f"| grad_accum={args.grad_accum} | trainable={settings['trainable_parameters']}")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if resume_dir is not None:
            saved = [p for p in _list_checkpoints(args.output_dir)
                     if int(p.name.removeprefix("checkpoint-")) <= start_step]
            print(f"resumed={resume_dir} | step={start_step}/{steps}")
    metrics = args.output_dir / "metrics.jsonl"
    tracking = swanlab_run(
        args.output_dir, mode=args.swanlab_mode, project=args.swanlab_project,
        run_name=args.swanlab_run_name or default_swanlab_run_name(args.output_dir),
        group=args.swanlab_group or f"pisco_{args.stage}",
        tags=("scope:reproduction", "method:pisco", f"stage:{args.stage}", *args.swanlab_tags),
        config=settings.copy(), device=device, resume=resume_dir is not None,
    ) if rank == 0 else nullcontext(lambda step, values: None)
    with tracking as log_swanlab, ExitStack() as stack:
        stack.callback(batches.close)
        if rank == 0:
            if resume_dir is not None:
                _truncate_metrics(metrics, start_step)
                # 调低上限后，即使只剩最后一步，也要按新上限保留中间断点。
                _prune_checkpoints(saved, args.save_total_limit)
            mode = "a" if resume_dir is not None else "w"
            log = stack.enter_context(metrics.open(mode, encoding="utf-8"))
        if world_size > 1:
            dist.barrier()
        for step in range(start_step + 1, steps + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            step_started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device)
            count = args.grad_accum
            if args.epochs is not None and step % steps_per_epoch == 0:
                count = batches_per_epoch - (steps_per_epoch - 1) * args.grad_accum
            for i in range(count):
                batch = {k: v.to(device, non_blocking=device.type == "cuda")
                         for k, v in next(batches).items()}
                sync = world_size == 1 or i == count - 1
                with nullcontext() if sync else train_model.no_sync():
                    loss = train_model(**batch, return_logits=False).loss / count
                    loss.backward()
                loss_sum += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(
                trainable, args.max_grad_norm, error_if_nonfinite=True,
            )
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            schedule.step()
            consumed_batches += count
            if world_size > 1:
                dist.all_reduce(loss_sum)
                loss_sum /= world_size
            peak_memory_gib = step_peak_memory_gib(device, world_size)
            if rank == 0:
                now = perf_counter()
                record = {"step": step, "loss": loss_sum.item(), "grad_norm": norm.item(),
                          "lr": lr, "elapsed_seconds": elapsed_offset + (now - started),
                          "step_seconds": now - step_started}
                if peak_memory_gib is not None:
                    record["peak_memory_gib"] = peak_memory_gib
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                log_swanlab(step, format_train_metrics(record))
                if step == 1 or step % args.logging_steps == 0 or step == steps:
                    print(f"step={step}/{steps} | loss={record['loss']:.4f} | lr={lr:.3g} "
                          f"| elapsed={record['elapsed_seconds']:.1f}s")
            if args.save_steps and step % args.save_steps == 0 and step < steps:
                _save_intermediate_checkpoint(
                    model, args, rank, device, step, saved, run_meta, consumed_batches,
                    elapsed_offset + (perf_counter() - started), optimizer, schedule, settings,
                )
    if rank == 0:
        save_pisco_checkpoint(model, args.output_dir, args.stage, step=steps, training=settings)
        elapsed = elapsed_offset + (perf_counter() - started)
        write_json(args.output_dir / "training_summary.json", {**settings, "elapsed_seconds": elapsed})
        print(f"saved={args.output_dir} | elapsed={elapsed:.1f}s")


@torch.autocast("cuda", enabled=False)
def main(argv=None):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        with args.train_file.open("rb") as stream:
            _train(args, device, stream, int(os.environ.get("RANK", "0")), world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
