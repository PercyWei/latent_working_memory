"""COCOM 自编码与续写预训练、逐篇压缩的多文档问答微调。"""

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
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--ae-ratio", type=float, default=0.5, help="预训练选择自编码的概率")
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


def _encoder_chunk(chunk_ids, model):
    count = math.ceil(len(chunk_ids) / model.compr_rate)
    ids = [model.enc_id]
    if model.has_bos:
        ids.append(model.tokenizer.bos_token_id)
    ids.extend(chunk_ids)
    ids.append(model.tokenizer.eos_token_id)
    ids.extend([model.mem_id] * count)
    return ids, [False] * (len(ids) - count) + [True] * count, count


def _pad_2d(rows, pad_id, dtype=torch.long):
    padded = pad_sequence([torch.tensor(row, dtype=dtype) for row in rows],
                          batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(row) for row in rows])
    return padded, (torch.arange(padded.size(1)) < lengths[:, None]).long()


class _Collator:
    def __init__(self, model, enc_window):
        validate_window(enc_window, model.compr_rate)
        self.model = model
        self.enc_window = enc_window
        self.tokenizer = model.tokenizer
        pad_id = self.tokenizer.pad_token_id
        self.pad_id = pad_id if pad_id is not None else self.tokenizer.eos_token_id

    def __call__(self, examples):
        sources, source_masks = [], []
        rows, memory_masks, labels = [], [], []
        for example in examples:
            chunks, prefix, suffix, target = self._example(example)
            ids = prefix.copy()
            # 按构造位置标记记忆，正文或问题中出现的同名特殊标记仍是普通输入。
            memory = [False] * len(prefix)
            for index, chunk in enumerate(chunks):
                source, mask, count = _encoder_chunk(chunk, self.model)
                sources.append(source)
                source_masks.append(mask)
                if index and self.model.sep:
                    ids.append(self.model.sep_id)
                    memory.append(False)
                ids.extend([self.model.mem_id] * count)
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
    def __init__(self, model, enc_window=128, ae_ratio=0.5, rng=random):
        super().__init__(model, enc_window)
        self.ae_ratio = ae_ratio
        self.rng = rng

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
            ids, self.tokenizer, self.enc_window, self.ae_ratio, self.rng,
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


def _batches(stream, offsets, sampler, batch_size, collate):
    epoch = 0
    while True:
        sampler.set_epoch(epoch)
        for indices in BatchSampler(sampler, batch_size, drop_last=False):
            rows = []
            for i in indices:
                stream.seek(offsets[i])
                row = json.loads(stream.readline())
                if not isinstance(row, dict):
                    raise ValueError(f"{stream.name}:{i + 1}: expected a JSON object")
                rows.append(row)
            try:
                yield collate(rows)
            except ValueError as exc:
                raise ValueError(f"{stream.name}: lines {[i + 1 for i in indices]}: {exc}") from exc
        epoch += 1


def _train(args, device, stream, rank, world_size):
    started = perf_counter()
    torch.manual_seed(args.seed + rank)
    if rank == 0:
        print(f"COCOM {args.stage} | model={args.model_path} | device={device} | ranks={world_size}")
        print(f"train={args.train_file} | init={args.init_checkpoint} | output={args.output_dir}")
    if args.init_checkpoint:
        model = load_cocom_checkpoint(args.model_path, args.init_checkpoint, device, args.lora_dropout)
    else:
        model = COCOMModel(
            args.model_path, device, args.compr_rate, args.lora_r, args.lora_dropout, args.sep,
        )
    if args.stage == "pretrain":
        rng = random.Random(args.seed + rank)
        collate = PretrainingCollator(model, args.enc_window, args.ae_ratio, rng)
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
    batches = _batches(stream, offsets, sampler, args.batch_size, collate)
    batches_per_epoch = math.ceil(len(sampler) / args.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    steps = args.steps if args.steps is not None else args.epochs * steps_per_epoch
    global_batch_size = world_size * args.batch_size * args.grad_accum

    model.train()
    train_model = model
    if world_size > 1:
        train_model = DistributedDataParallel(model, device_ids=[device.index])
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps * args.warmup_ratio), steps)
    if rank == 0:
        print(f"samples={len(offsets)} | steps={steps} | batch={args.batch_size} "
              f"| grad_accum={args.grad_accum} | global_batch={global_batch_size} "
              f"| trainable={sum(p.numel() for p in trainable)}")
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
                    loss = train_model(**batch, max_encode_batch_size=args.max_encode_batch_size).loss / count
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
                          f"| grad_norm={record['grad_norm']:.4f} | elapsed={record['elapsed_seconds']:.1f}s")
                if args.save_steps and step % args.save_steps == 0 and step < steps:
                    model.save_checkpoint(args.output_dir / f"checkpoint-{step}")
    if rank == 0:
        model.save_checkpoint(args.output_dir)
        elapsed = perf_counter() - started
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        settings.update(steps=steps, world_size=world_size, global_batch_size=global_batch_size,
                        num_samples=len(offsets), compr_rate=model.compr_rate, lora_r=model.lora_r,
                        sep=model.sep, elapsed_seconds=elapsed)
        write_json(args.output_dir / "training_summary.json", settings)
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
