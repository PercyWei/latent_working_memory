"""PISCO 自编码与续写预训练、仅压缩文档的 QA 微调。"""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, DistributedSampler
from transformers import get_linear_schedule_with_warmup

from benchmarks.io import write_json
from latent_working_memory.prompts import QA_SYSTEM_PROMPT, QAInputBuilder, qa_input_format
from .modeling import (
    PISCOModel, load_pisco_checkpoint, n_mem, read_checkpoint_config, save_pisco_checkpoint,
    validate_window,
)
from .source.pisco.pisco.collator_utils import chunk_random_no_tiny_tail, mask_before_mem


def _clean(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expected nonempty training text")
    return text.replace("<MEM>", "< MEM >").replace("<AE>", "< AE >")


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
    def __init__(self, model, compressor_max_length=128, decoder_max_length=512, ae_ratio=0.5):
        super().__init__(model, compressor_max_length, decoder_max_length)
        self.ae_ratio = ae_ratio
        self.ae_id = model.ae_token_id
        self.bos = [] if self.decoder.bos_token_id is None else [self.decoder.bos_token_id]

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
        query = _clean(example.get("query", example.get("question")))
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
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--max-samples", type=int)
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


def _batches(stream, offsets, sampler, batch_size, collate):
    epoch = 0
    while True:
        sampler.set_epoch(epoch)
        for indices in BatchSampler(sampler, batch_size, drop_last=False):
            rows = []
            for i in indices:
                stream.seek(offsets[i])
                rows.append(json.loads(stream.readline()))
            yield collate(rows)
        epoch += 1


def _train(args, device, stream, rank, world_size):
    started = perf_counter()
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if rank == 0:
        print(f"PISCO {args.stage} | decoder={args.model_path} | device={device} | ranks={world_size}")
        print(f"train={args.train_file} | init={args.init_checkpoint or args.compressor_path} "
              f"| output={args.output_dir}")
    if args.stage == "pretrain":
        model = PISCOModel(args.compressor_path, args.model_path, device, args.compr_rate,
                           args.mlp_hidden_dim, args.lora_r)
        collate = PretrainingCollator(model, args.compressor_max_length, args.decoder_max_length,
                                      args.ae_ratio)
    else:
        if read_checkpoint_config(args.init_checkpoint)["stage"] != "pretrain":
            raise ValueError("--init-checkpoint must be a pretrain checkpoint")
        model = load_pisco_checkpoint(args.init_checkpoint, args.model_path, device)
        collate = FineTuningCollator(model, args.compressor_max_length, args.decoder_max_length,
                                     args.topk_docs)

    # 只在内存保留 JSONL 偏移，每轮按各进程的打乱顺序读取当前批次。
    offsets = []
    while len(offsets) != args.max_samples:
        offset = stream.tell()
        if not stream.readline():
            break
        offsets.append(offset)
    if not offsets:
        raise ValueError(f"{args.train_file}: no training examples")
    sampler = DistributedSampler(offsets, num_replicas=world_size, rank=rank, seed=args.seed)
    batches = _batches(stream, offsets, sampler, args.batch_size, collate)
    batches_per_epoch = math.ceil(len(sampler) / args.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    steps = args.steps if args.steps is not None else args.epochs * steps_per_epoch
    model.train()
    train_model = model
    if world_size > 1:
        train_model = DistributedDataParallel(
            model, device_ids=[device.index],
            find_unused_parameters=not model.compressor.config.tie_word_embeddings,
        )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps * args.warmup_ratio), steps)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(steps=steps, world_size=world_size, num_samples=len(offsets),
                    compr_rate=model.compr_rate, mlp_hidden_dim=model.connector[0].out_features,
                    lora_r=model.lora_r_decoder, query_dependent=False)
    if rank == 0:
        print(f"samples={len(offsets)} | steps={steps} | batch={args.batch_size} "
              f"| grad_accum={args.grad_accum} | trainable={sum(p.numel() for p in trainable)}")
        args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = args.output_dir / "metrics.jsonl"
    with metrics.open("w", encoding="utf-8") if rank == 0 else nullcontext() as log:
        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device)
            count = args.grad_accum
            if args.epochs is not None and step % steps_per_epoch == 0:
                count = batches_per_epoch - (steps_per_epoch - 1) * args.grad_accum
            for i in range(count):
                batch = {k: v.to(device) for k, v in next(batches).items()}
                sync = world_size == 1 or i == count - 1
                with nullcontext() if sync else train_model.no_sync():
                    loss = train_model(**batch).loss / count
                    loss.backward()
                loss_sum += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(
                trainable, args.max_grad_norm, error_if_nonfinite=True,
            )
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            schedule.step()
            if world_size > 1:
                dist.all_reduce(loss_sum)
                loss_sum /= world_size
            if rank == 0:
                record = {"step": step, "loss": loss_sum.item(), "grad_norm": norm.item(),
                          "lr": lr, "elapsed_seconds": perf_counter() - started}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                if step == 1 or step % args.logging_steps == 0 or step == steps:
                    print(f"step={step}/{steps} | loss={record['loss']:.4f} | lr={lr:.3g} "
                          f"| elapsed={record['elapsed_seconds']:.1f}s")
                if args.save_steps and step % args.save_steps == 0 and step < steps:
                    save_pisco_checkpoint(model, args.output_dir / f"checkpoint-{step}",
                                          args.stage, step=step, training=settings)
    if rank == 0:
        save_pisco_checkpoint(model, args.output_dir, args.stage, step=steps, training=settings)
        elapsed = perf_counter() - started
        write_json(args.output_dir / "training_summary.json", {**settings, "elapsed_seconds": elapsed})
        print(f"saved={args.output_dir} | elapsed={elapsed:.1f}s")


@torch.autocast("cuda", enabled=False)
def main(argv=None):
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
