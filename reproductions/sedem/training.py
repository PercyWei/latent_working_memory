"""从本地 JSONL 训练 SeDeM 的重构、QA 和证据选择模型。"""

import argparse
from contextlib import nullcontext
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

from safetensors.torch import save_file
import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import BatchSampler, DistributedSampler

from benchmarks.io import write_json
from latent_working_memory.prompts import QAInputBuilder
from .modeling import add_decoder_lora, build_model, load_model, make_config
from .source.sedem.sedem.selector import LateInteractionSelector, selection_infonce_loss
from .windowing import window_document


ARCHITECTURE = (
    "memory_slots", "compression_factor", "extraction_layer", "injection_layer",
    "lora_r", "lora_alpha",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("stage1", "stage2", "selector"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="前一阶段的 checkpoint 目录")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    for name in ARCHITECTURE:
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--epochs", type=int, help="训练轮数，默认 1")
    duration.add_argument("--steps", type=int, help="优化器更新次数")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=4096, help="整篇正文的 token 上限")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=int, default=0)
    args = parser.parse_args(argv)
    if args.stage == "stage1" and args.checkpoint:
        parser.error("stage1 does not take --checkpoint")
    if args.stage != "stage1" and not args.checkpoint:
        parser.error(f"{args.stage} requires --checkpoint")
    if args.steps is None and args.epochs is None:
        args.epochs = 1
    if args.lr is None:
        args.lr = 1e-3 if args.stage == "selector" else 1e-4
    for name in ("epochs", "steps", "batch_size", "grad_accum", "max_length", "lr", "grad_clip",
                 "lora_r", "lora_alpha", "memory_slots", "compression_factor"):
        value = getattr(args, name)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if not 0 <= args.warmup_ratio <= 1:
        parser.error("--warmup-ratio must be in [0, 1]")
    if args.weight_decay < 0 or not math.isfinite(args.weight_decay):
        parser.error("--weight-decay must be nonnegative and finite")
    if args.save_steps < 0:
        parser.error("--save-steps must be nonnegative")
    for name in ("model_path", "checkpoint", "train_file", "output_dir"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser().resolve(strict=name != "output_dir"))
    if args.output_dir == args.checkpoint:
        parser.error("--output-dir must differ from --checkpoint")
    return args


class TrainingObjective(torch.nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.stage = args.stage
        self.max_length = args.max_length
        options = {k: vars(args)[k] for k in ARCHITECTURE if vars(args)[k] is not None}
        if self.stage == "stage1":
            config = make_config(args.model_path, **options)
            self.model = build_model(args.model_path, config, device)
        else:
            previous = "stage1" if self.stage == "stage2" else "stage2"
            self.model = load_model(args.model_path, args.checkpoint, device, previous)
            for name, value in options.items():
                if self.stage == "stage2" and name in ("lora_r", "lora_alpha"):
                    # Stage 2 首次创建 LoRA，允许在此处指定秩和缩放系数。
                    self.model.settings[name] = value
                elif value != self.model.settings[name]:
                    raise ValueError(f"--{name.replace('_', '-')} conflicts with {args.checkpoint}")

        self.tokenizer = self.model.tokenizer
        if self.stage == "stage2":
            add_decoder_lora(self.model)
            self.prompt = QAInputBuilder(self.tokenizer, self.model.input_format)
        if self.stage == "selector":
            self.model.requires_grad_(False).eval()
            self.selector = LateInteractionSelector(d_model=self.model.dim).to(self.model.mem_scale)
            self.settings = {
                **self.model.settings, "stage": "selector",
                "selector_type": "late_interaction", "selector_heads": 4,
            }
            self.all_positive_samples = 0
        else:
            self.model.train()
            self.settings = self.model.settings

    def save(self, directory, weights):
        directory.mkdir(parents=True, exist_ok=True)
        if self.stage == "selector":
            save_file(weights, directory / "selector.safetensors")
            write_json(directory / "selector_config.json", self.settings)
        else:
            save_file(weights, directory / "model.safetensors")
            write_json(directory / "sedem_config.json", self.settings)

    def forward(self, batch):
        # 逐样本构造无 padding 的因果序列，按累积样本总数取均值。
        return torch.stack([self._loss(row) for row in batch]).sum()

    def _loss(self, row):
        model = self.model
        field = "text" if self.stage == "stage1" else "context"
        if field not in row and "paragraphs" not in row:
            raise ValueError(f"expected {field} or paragraphs")
        if self.stage != "stage1":
            for name in ("question", "answer"):
                if not isinstance(row.get(name), str) or not row[name].strip():
                    raise ValueError(f"expected a nonempty {name}")
        # 只有选择器需要证据区间和分词偏移。
        source_key = "paragraphs" if "paragraphs" in row else field
        document = row if self.stage == "selector" else {source_key: row[source_key]}
        window = window_document(self.tokenizer, document, model.segment_length, self.max_length)
        if self.stage == "selector":
            if not window.supporting_blocks:
                raise ValueError("selector requires evidence or a matching answer in the window")
            ids = self.tokenizer.encode(row["question"], add_special_tokens=False)
            bank, _, queries = model.encode_document(window, [ids])
            scores = self.selector(queries[0], bank[None])[0]
            mask = torch.zeros_like(scores, dtype=torch.bool)
            mask[window.supporting_blocks] = True
            self.all_positive_samples += len(window.supporting_blocks) == len(window.lengths)
            # 两个接近的 logsumexp 相减会丢失小损失，仅在块分数向量上提高精度。
            return selection_infonce_loss(scores.double(), mask, temperature=0.07).float()

        length = len(window.ids)
        if self.stage == "stage1":
            # 从全文记忆重构随机短窗，首词由 AE 位置预测。
            width = min(128, length)
            start = random.randint(0, length - width)
            prefix = []
            target = window.ids[start:start + width]
        else:
            prefix = self.prompt.encode("\n\n" + row["question"], add_special_tokens=False)
            target = self.tokenizer.encode(row["answer"], add_special_tokens=False)
        target = [*target, self.tokenizer.eos_token_id]
        positions = length + len(prefix) + len(target)
        if positions > model.decoder.config.max_position_embeddings:
            raise ValueError(f"reader needs {positions} positions, reduce --max-length")
        bank, hidden, _ = model.encode_document(window)
        memory = model.decompress(bank, length)
        text = model.prompt_embeddings(prefix + target[:-1], token=int(self.stage == "stage2"))
        logits = model.forward_with_injection(text, memory, model._injection_layer)
        # 最后一个提示位置预测首个目标 token，最后一个目标词预测 EOS。
        labels = torch.tensor(target, device=logits.device)
        loss = F.cross_entropy(logits[0, -len(target):].float(), labels)
        if self.stage == "stage1":
            # 尾窗补齐的位置既不进入解码器，也不参与隐状态重构。
            source = hidden.flatten(0, 1)[:length].float()
            loss = loss + (1 - F.cosine_similarity(memory[0].float(), source, dim=-1)).mean()
        return loss


def _batches(stream, offsets, sampler):
    epoch = 0
    while True:
        sampler.sampler.set_epoch(epoch)
        for indices in sampler:
            rows = []
            for index in indices:
                stream.seek(offsets[index])
                rows.append(json.loads(stream.readline()))
            yield rows
        epoch += 1


def _learning_rate(step, steps, warmup_steps, peak_lr):
    # 更新从 1 编号。无预热时首步取峰值，余弦曲线在最后一次更新之后才降至零。
    peak_step = max(1, warmup_steps)
    if step <= peak_step:
        return peak_lr * step / peak_step
    progress = (step - peak_step) / (steps + 1 - peak_step)
    return peak_lr * (1 + math.cos(math.pi * progress)) / 2


def _train(args, device, stream, rank, world_size):
    started = perf_counter()
    torch.manual_seed(args.seed)
    random.seed(args.seed + rank)
    # 仅保存行偏移，按分卡后的打乱顺序读取当前批次。
    offsets = []
    offset = 0
    for line in stream:
        if line.strip():
            offsets.append(offset)
        offset += len(line)
    if not offsets:
        raise ValueError(f"{args.train_file}: no training examples")
    indices = DistributedSampler(offsets, num_replicas=world_size, rank=rank, seed=args.seed)
    sampler = BatchSampler(indices, args.batch_size, drop_last=False)
    batches = _batches(stream, offsets, sampler)
    steps_per_epoch = math.ceil(len(sampler) / args.grad_accum)
    steps = args.steps or args.epochs * steps_per_epoch
    warmup_steps = math.ceil(steps * args.warmup_ratio)
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"SeDeM {args.stage} | model={args.model_path} | checkpoint={args.checkpoint} "
              f"| train={args.train_file} | output={args.output_dir}")

    # 各 rank 依次加载基座并迁移到各自的 GPU，避免 CPU 内存峰值叠加。
    for r in range(world_size):
        if rank == r:
            objective = TrainingObjective(args, device)
        if world_size > 1:
            dist.barrier()
    train = objective
    if world_size > 1:
        train = DistributedDataParallel(
            objective, device_ids=[device.index] if device.type == "cuda" else None,
        )
        torch.manual_seed(args.seed + rank)
    module = objective.selector if args.stage == "selector" else objective.model
    trainable = {name: p for name, p in module.named_parameters() if p.requires_grad}
    # CUDA 前反向使用 BF16，AdamW 在 FP32 主权重上累积小更新。CPU 直接更新模型。
    weights = trainable
    if device.type == "cuda":
        weights = {k: p.detach().float() for k, p in trainable.items()}
    optimizer = torch.optim.AdamW(weights.values(), lr=args.lr, weight_decay=args.weight_decay)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(
        objective.settings, steps=steps, world_size=world_size, num_samples=len(offsets),
        warmup_steps=warmup_steps,
        trainable_parameters=sum(p.numel() for p in trainable.values()),
    )
    if rank == 0:
        print(f"samples={len(offsets)} | ranks={world_size} | steps={steps} "
              f"| batch={args.batch_size} | grad_accum={args.grad_accum} "
              f"| trainable={settings['trainable_parameters']}")
    metrics = args.output_dir / "metrics.jsonl"
    with metrics.open("w", encoding="utf-8") if rank == 0 else nullcontext() as log:
        for step in range(1, steps + 1):
            count = args.grad_accum
            if args.epochs and step % steps_per_epoch == 0:
                count = len(sampler) - (steps_per_epoch - 1) * args.grad_accum
            group = list(islice(batches, count))
            size = sum(map(len, group))
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                objective.zero_grad(set_to_none=True)
            total = torch.zeros((), device=device)
            for i, batch in enumerate(group):
                sync = world_size == 1 or i == count - 1
                with nullcontext() if sync else train.no_sync():
                    loss = train(batch) / size
                    loss.backward()
                total += loss.detach()
            if device.type == "cuda":
                for name, parameter in trainable.items():
                    weights[name].grad = parameter.grad.float()
            norm = torch.nn.utils.clip_grad_norm_(
                weights.values(), args.grad_clip, error_if_nonfinite=True,
            )
            lr = _learning_rate(step, steps, warmup_steps, args.lr)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.step()
            if device.type == "cuda":
                for name, parameter in trainable.items():
                    parameter.detach().copy_(weights[name])
            if world_size > 1:
                dist.all_reduce(total)
                total /= world_size
            if rank == 0:
                record = {"step": step, "loss": total.item(), "grad_norm": norm.item(),
                          "lr": lr, "elapsed_seconds": perf_counter() - started}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                if step == 1 or step % 50 == 0 or step == steps:
                    print(f"step={step}/{steps} | loss={record['loss']:.5g} | lr={lr:.4g} "
                          f"| elapsed={record['elapsed_seconds']:.1f}s")
                if args.save_steps and step % args.save_steps == 0 and step < steps:
                    objective.save(args.output_dir / f"checkpoint-{step}", weights)
    if args.stage == "selector":
        count = torch.tensor(objective.all_positive_samples, device=device)
        if world_size > 1:
            dist.all_reduce(count)
        settings["all_positive_samples"] = count.item()
        if rank == 0 and count.item():
            print(f"selector: {count.item()} samples with no negative blocks (zero InfoNCE loss)")
    if rank == 0:
        objective.save(args.output_dir, weights)
        settings["elapsed_seconds"] = perf_counter() - started
        write_json(args.output_dir / "training_summary.json", settings)
        print(f"saved={args.output_dir} | elapsed={settings['elapsed_seconds']:.1f}s")


@torch.autocast("cuda", enabled=False)
def main(argv=None):
    args = parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        with args.train_file.open("rb") as stream:
            _train(args, device, stream, int(os.environ.get("RANK", "0")), world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
