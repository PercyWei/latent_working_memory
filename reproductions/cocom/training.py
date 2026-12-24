"""COCOM 自编码与续写预训练、逐篇压缩的多文档问答微调。"""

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
from .modeling import COCOMModel, load_cocom_checkpoint, validate_window
from .prepare_data import clean_strings


ANSWER_FIELDS = {
    "auto": ("labels", "label", "answer"),
    "labels": ("labels", "label"),
    "answer": ("answer",),
    "mistral_label": ("mistral_label",),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("pretrain", "finetune"), required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, required=True, help="本地 JSONL 文件")
    parser.add_argument("--output-dir", type=Path, required=True)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true", help="从输出目录最新的完整断点续训")
    resume.add_argument("--resume-from", type=Path, help="从指定的 checkpoint-<step> 目录续训")
    parser.add_argument("--init-checkpoint", type=Path, help="沿用此目录的权重、压缩倍率、LoRA 秩与分隔设置")
    parser.add_argument("--compr-rate", type=int, default=4)
    parser.add_argument("--enc-window", type=int, default=128)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--sep", action="store_true")
    parser.add_argument("--topk-docs", type=int, default=5)
    parser.add_argument("--answer-field", choices=tuple(ANSWER_FIELDS), default="auto")
    parser.add_argument("--max-query-tokens", type=int)
    parser.add_argument("--max-label-tokens", type=int)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--epochs", type=int, help="完整遍历数据的次数，预训练默认 1，微调默认 2")
    duration.add_argument("--steps", type=int, help="优化器更新次数")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-encode-batch-size", type=int, default=0, help="0 表示一起编码所有窗口")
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
    parser.add_argument("--ae-ratio", type=float, default=0.5, help="预训练选择自编码的概率")
    add_swanlab_args(parser, "cocom")
    args = parser.parse_args(argv)
    if args.stage == "finetune" and args.init_checkpoint is None:
        parser.error("--stage finetune requires --init-checkpoint")
    if args.epochs is None and args.steps is None:
        args.epochs = 2 if args.stage == "finetune" else 1
    for key in ("compr_rate", "enc_window", "lora_r", "topk_docs", "max_query_tokens",
                "max_label_tokens", "epochs", "steps", "batch_size", "grad_accum", "lr",
                "max_grad_norm", "logging_steps", "max_samples"):
        value = getattr(args, key)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    if args.save_steps < 0:
        parser.error("--save-steps must be nonnegative")
    if args.save_total_limit < 0:
        parser.error("--save-total-limit must be nonnegative")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.resume_from is not None:
        args.resume_from = args.resume_from.expanduser().resolve()
    if args.max_encode_batch_size < 0:
        parser.error("--max-encode-batch-size must be nonnegative")
    if not 0 <= args.warmup_ratio <= 1:
        parser.error("--warmup-ratio must be in [0, 1]")
    if args.weight_decay < 0 or not math.isfinite(args.weight_decay):
        parser.error("--weight-decay must be nonnegative and finite")
    if not 0 <= args.lora_dropout < 1:
        parser.error("--lora-dropout must be in [0, 1)")
    if not 0 <= args.ae_ratio <= 1:
        parser.error("--ae-ratio must be in [0, 1]")
    args.model_path = args.model_path.expanduser().resolve(strict=True)
    args.train_file = args.train_file.expanduser().resolve(strict=True)
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.init_checkpoint:
        args.init_checkpoint = args.init_checkpoint.expanduser().resolve(strict=True)
    return args


def load_answer(row, answer_field="auto"):
    for field in ANSWER_FIELDS[answer_field]:
        answers = clean_strings(row.get(field))
        if answers:
            return answers[0]
    raise ValueError(f"expected a nonempty answer for --answer-field {answer_field}")


def pretrain_example(ids, tokenizer, enc_window, ae_ratio, rng):
    """自编码抽一窗，续写抽同一篇内相邻的两窗。短文按中点切分，避免泄漏续写目标。"""
    eos = [tokenizer.eos_token_id]
    if rng.random() < ae_ratio:
        start = rng.randrange(0, len(ids), enc_window)
        chunk = ids[start:start + enc_window]
        return chunk, [tokenizer.convert_tokens_to_ids("<AE>")], [], chunk + eos
    if len(ids) <= enc_window:
        split = len(ids) // 2
        return ids[:split], [], [], ids[split:] + eos
    start = rng.randrange(0, len(ids) - enc_window, enc_window)
    split = start + enc_window
    return ids[start:split], [], [], ids[split:split + enc_window] + eos


def _pad_2d(rows, pad_id, dtype=torch.long):
    padded = pad_sequence([torch.tensor(row, dtype=dtype) for row in rows],
                          batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(row) for row in rows])
    return padded, (torch.arange(padded.size(1)) < lengths[:, None]).long()


class _Collator:
    def __init__(self, model, enc_window):
        validate_window(enc_window, model.compr_rate)
        self.compr_rate = model.compr_rate
        self.mem_id = model.mem_id
        self.enc_id = model.enc_id
        self.sep_id = model.sep_id
        self.sep = model.sep
        self.has_bos = model.has_bos
        self.enc_window = enc_window
        self.tokenizer = model.tokenizer
        pad_id = self.tokenizer.pad_token_id
        self.pad_id = pad_id if pad_id is not None else self.tokenizer.eos_token_id

    def _encoder_chunk(self, chunk_ids):
        count = math.ceil(len(chunk_ids) / self.compr_rate)
        ids = [self.enc_id]
        if self.has_bos:
            ids.append(self.tokenizer.bos_token_id)
        ids.extend(chunk_ids)
        ids.append(self.tokenizer.eos_token_id)
        ids.extend([self.mem_id] * count)
        return ids, [False] * (len(ids) - count) + [True] * count, count

    def __call__(self, examples):
        sources, source_masks = [], []
        rows, memory_masks, labels = [], [], []
        for example in examples:
            chunks, prefix, suffix, target = self._example(example)
            ids = prefix.copy()
            # 按构造位置标记记忆，正文或问题中出现的同名特殊标记仍是普通输入。
            memory = [False] * len(prefix)
            for index, chunk in enumerate(chunks):
                source, mask, count = self._encoder_chunk(chunk)
                sources.append(source)
                source_masks.append(mask)
                if index and self.sep:
                    ids.append(self.sep_id)
                    memory.append(False)
                ids.extend([self.mem_id] * count)
                memory.extend([True] * count)
            ids.extend(suffix)
            labels.append([-100] * len(ids) + target)
            rows.append(ids + target)
            memory_masks.append(memory + [False] * (len(suffix) + len(target)))

        enc, enc_mask = _pad_2d(sources, self.pad_id)
        dec, dec_mask = _pad_2d(rows, self.pad_id)
        return {
            "encoder_input_ids": enc, "encoder_attention_mask": enc_mask,
            "encoder_mem_mask": _pad_2d(source_masks, False, torch.bool)[0],
            "decoder_input_ids": dec, "decoder_attention_mask": dec_mask,
            "decoder_mem_mask": _pad_2d(memory_masks, False, torch.bool)[0],
            "labels": _pad_2d(labels, -100)[0],
        }


class PretrainingCollator(_Collator):
    def __init__(self, model, enc_window=128, ae_ratio=0.5, rng=None, *, seed=None, rank=0):
        super().__init__(model, enc_window)
        self.ae_ratio = ae_ratio
        self.rng = None if rng is random else rng
        self.seed = seed
        self.rank = rank

    def collate_batch(self, rows, epoch, batch_idx):
        if self.seed is None:
            return self(rows)
        saved = self.rng
        self.rng = random.Random(f"{self.seed}:{self.rank}:{epoch}:{batch_idx}")
        try:
            return self(rows)
        finally:
            self.rng = saved

    def _example(self, row):
        text = row.get("text", row.get("input"))
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected nonempty text or input")
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError("no context tokens")
        if self.ae_ratio < 1 and len(ids) < 2:
            raise ValueError("LM continuation requires at least two tokens per training example")
        chunk, prefix, suffix, target = pretrain_example(
            ids, self.tokenizer, self.enc_window, self.ae_ratio, self.rng or random,
        )
        return [chunk], prefix, suffix, target


class FineTuningCollator(_Collator):
    def __init__(self, model, enc_window=128, topk_docs=5, answer_field="auto",
                 max_query_tokens=None, max_label_tokens=None):
        super().__init__(model, enc_window)
        self.topk_docs = topk_docs
        self.answer_field = answer_field
        self.max_query_tokens = max_query_tokens
        self.max_label_tokens = max_label_tokens
        tok = self.tokenizer
        parts = QAInputBuilder(tok, qa_input_format(tok), QA_SYSTEM_PROMPT).parts()
        self.prefix = tok.encode(parts.prefix, add_special_tokens=False)
        self.suffix = parts.suffix

    def _example(self, row):
        docs = clean_strings(row.get("docs", row.get("input", row.get("context"))))
        chunks = []
        for doc in docs[:self.topk_docs]:
            ids = self.tokenizer.encode(doc, add_special_tokens=False)
            chunks.extend(ids[i:i + self.enc_window] for i in range(0, len(ids), self.enc_window))
        if not chunks:
            raise ValueError("expected nonempty document tokens")
        query = row.get("query", row.get("question", row.get("prompt")))
        if not isinstance(query, str) or not query.strip():
            raise ValueError("expected a nonempty query")
        query = query.strip()
        if self.max_query_tokens is not None:
            length = len(self.tokenizer.encode(query, add_special_tokens=False))
            if length > self.max_query_tokens:
                raise ValueError(
                    f"query has {length} tokens, exceeds --max-query-tokens {self.max_query_tokens}"
                )
        answer = load_answer(row, self.answer_field)
        target = self.tokenizer.encode(answer, add_special_tokens=False)
        if self.max_label_tokens is not None and len(target) > self.max_label_tokens:
            raise ValueError(
                f"label has {len(target)} tokens, exceeds --max-label-tokens {self.max_label_tokens}"
            )
        suffix = self.tokenizer.encode("\n\n" + query + self.suffix, add_special_tokens=False)
        return chunks, self.prefix, suffix, target + [self.tokenizer.eos_token_id]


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
            if not isinstance(row, dict):
                raise ValueError(f"{self.train_file}:{i + 1}: expected a JSON object")
            rows.append(row)
        collate_batch = getattr(self.collate, "collate_batch", None)
        try:
            if collate_batch is not None:
                return collate_batch(rows, self.epoch, self.start_batch_idx + k)
            return self.collate(rows)
        except ValueError as exc:
            raise ValueError(f"{self.train_file}: lines {[i + 1 for i in indices]}: {exc}") from exc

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
                                  consumed_batches, elapsed_seconds, optimizer, schedule):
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
        model.save_checkpoint(staging)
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
        print(f"COCOM {args.stage} | model={args.model_path} | device={device} | ranks={world_size}")
        print(f"train={args.train_file} | init={args.init_checkpoint} | output={args.output_dir}")
    checkpoint = resume_dir or args.init_checkpoint
    if checkpoint is not None:
        model = load_cocom_checkpoint(args.model_path, checkpoint, device, args.lora_dropout)
        if args.init_checkpoint is None and (model.compr_rate, model.lora_r, model.sep) != (
            args.compr_rate, args.lora_r, args.sep,
        ):
            raise ValueError(f"{checkpoint}: pretrain compr_rate, lora_r or sep mismatch")
    else:
        model = COCOMModel(
            args.model_path, device, args.compr_rate, args.lora_r, args.lora_dropout, args.sep,
        )
    if args.stage == "pretrain":
        collate = PretrainingCollator(model, args.enc_window, args.ae_ratio, seed=args.seed, rank=rank)
    else:
        collate = FineTuningCollator(model, args.enc_window, args.topk_docs, args.answer_field,
                                     args.max_query_tokens, args.max_label_tokens)

    # 只保留 JSONL 字节偏移，各进程按当轮的采样顺序读取并分词。
    offsets = []
    while len(offsets) != args.max_samples:
        offset = stream.tell()
        if not stream.readline():
            break
        offsets.append(offset)
    if not offsets:
        raise ValueError(f"{args.train_file}: no training examples")
    sampler = DistributedSampler(offsets, num_replicas=world_size, rank=rank, seed=args.seed)
    batches_per_epoch = math.ceil(len(sampler) / args.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    steps = args.steps if args.steps is not None else args.epochs * steps_per_epoch
    global_batch_size = world_size * args.batch_size * args.grad_accum

    model.train()
    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    if use_compile:
        model.compile_submodules()
    train_model = model
    if world_size > 1:
        train_model = DistributedDataParallel(model, device_ids=[device.index])
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay,
                                  fused=device.type == "cuda")
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps * args.warmup_ratio), steps)
    settings = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items() if not k.startswith("swanlab_")
    }
    settings.update(steps=steps, world_size=world_size, global_batch_size=global_batch_size,
                    num_samples=len(offsets), compr_rate=model.compr_rate, lora_r=model.lora_r,
                    sep=model.sep, trainable_parameters=sum(p.numel() for p in trainable))
    settings.update(compile=use_compile, num_workers=num_workers, batches_per_epoch=batches_per_epoch)
    stage_keys = ("ae_ratio",) if args.stage == "pretrain" else (
        "topk_docs", "answer_field", "max_query_tokens", "max_label_tokens",
    )
    run_meta = {key: settings[key] for key in (
        "stage", "seed", "steps", "epochs", "world_size", "batch_size", "grad_accum",
        "num_samples", "batches_per_epoch", "lr", "warmup_ratio", "weight_decay", "max_grad_norm",
        "compr_rate", "enc_window", "lora_r", "lora_dropout", "sep",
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
              f"| grad_accum={args.grad_accum} | global_batch={global_batch_size} "
              f"| trainable={settings['trainable_parameters']}")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if resume_dir is not None:
            saved = [p for p in _list_checkpoints(args.output_dir)
                     if int(p.name.removeprefix("checkpoint-")) <= start_step]
            print(f"resumed={resume_dir} | step={start_step}/{steps}")
    metrics = args.output_dir / "metrics.jsonl"
    tracking = swanlab_run(
        args.output_dir, mode=args.swanlab_mode, project=args.swanlab_project,
        run_name=args.swanlab_run_name or default_swanlab_run_name(args.output_dir),
        group=args.swanlab_group or f"cocom_{args.stage}",
        tags=("scope:reproduction", "method:cocom", f"stage:{args.stage}", *args.swanlab_tags),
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
                    loss = train_model(
                        **batch, max_encode_batch_size=args.max_encode_batch_size, return_logits=False,
                    ).loss / count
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
                          f"| grad_norm={record['grad_norm']:.4f} | elapsed={record['elapsed_seconds']:.1f}s")
            if args.save_steps and step % args.save_steps == 0 and step < steps:
                _save_intermediate_checkpoint(
                    model, args, rank, device, step, saved, run_meta, consumed_batches,
                    elapsed_offset + (perf_counter() - started), optimizer, schedule,
                )
    if rank == 0:
        model.save_checkpoint(args.output_dir)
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
