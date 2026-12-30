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

from benchmarks.io import run_lock, write_json
from latent_working_memory.prompts import QAInputBuilder
from reproductions.tracking import (
    add_swanlab_args, default_swanlab_run_name, format_train_metrics, step_peak_memory_gib,
    swanlab_run, training_config, validate_swanlab_credentials,
)
from .checkpoint import open_metrics, restore_checkpoint, save_checkpoint
from .modeling import add_decoder_lora, build_model, load_model, make_config
from .source.sedem.sedem.selector import (
    LateInteractionSelector, selection_infonce_loss, selection_margin_loss,
)
from .windowing import split_longalpaca, window_document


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
    parser.add_argument("--grad-accum", type=int, help="默认按全局 batch 8 设置")
    parser.add_argument("--max-length", type=int, help="整篇正文的 token 上限，默认 stage1 为 1536，其余为 4096")
    parser.add_argument("--pretrain-window-size", type=int, default=128)
    parser.add_argument("--memonly-fraction", type=float, default=0.0)
    parser.add_argument("--rec-loss-weight", type=float, help="隐状态重构损失权重，默认 stage1 为 1.0，其余为 0.25")
    parser.add_argument("--ctx-token-loss-weight", type=float, default=0.0)
    parser.add_argument("--distill-loss-weight", type=float)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--selector-temperature", type=float, default=0.07)
    parser.add_argument("--lambda-margin", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=2.0)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="从输出目录内最新的同阶段断点恢复")
    add_swanlab_args(parser, "sedem")
    args = parser.parse_args(argv)
    if args.stage == "stage1" and args.checkpoint:
        parser.error("stage1 does not take --checkpoint")
    if args.stage != "stage1" and not args.checkpoint:
        parser.error(f"{args.stage} requires --checkpoint")
    if args.steps is None and args.epochs is None:
        args.epochs = 1
    if args.max_length is None:
        args.max_length = 1536 if args.stage == "stage1" else 4096
    if args.rec_loss_weight is None:
        args.rec_loss_weight = 1.0 if args.stage == "stage1" else 0.25
    if args.lr is None:
        args.lr = {"stage1": 3e-4, "stage2": 5e-5, "selector": 1e-3}[args.stage]
    if args.distill_loss_weight is None:
        args.distill_loss_weight = 0.5 if args.stage == "stage1" else 0.0
    if args.stage != "stage1" and args.distill_loss_weight > 0:
        parser.error("--distill-loss-weight can only be positive in stage1")
    for name in ("epochs", "steps", "batch_size", "grad_accum", "max_length", "lr", "grad_clip",
                 "pretrain_window_size", "distill_temperature", "selector_temperature",
                 "lora_r", "lora_alpha", "memory_slots", "compression_factor", "save_total_limit"):
        value = getattr(args, name)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.grad_accum is None:
        global_microbatch = args.batch_size * int(os.environ.get("WORLD_SIZE", "1"))
        args.grad_accum = max(1, 8 // global_microbatch)
    if not 0 <= args.warmup_ratio <= 1:
        parser.error("--warmup-ratio must be in [0, 1]")
    if not 0 <= args.memonly_fraction <= 1:
        parser.error("--memonly-fraction must be in [0, 1]")
    for name in ("weight_decay", "rec_loss_weight", "ctx_token_loss_weight",
                 "distill_loss_weight", "lambda_margin", "margin"):
        if not 0 <= getattr(args, name) < math.inf:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative and finite")
    if args.save_steps < 0:
        parser.error("--save-steps must be nonnegative")
    for name in ("model_path", "checkpoint", "train_file", "output_dir"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser().resolve(strict=name != "output_dir"))
    if args.output_dir == args.checkpoint:
        parser.error("--output-dir must differ from --checkpoint")
    return args


def _hidden_state_reconstruction_loss(raw_reconstructed, hidden_segments, lengths, memory_slots):
    # 解压序列仅在最后一段截断。每段等权，末段的补位不参与任何一项。
    losses = []
    for s, seg_len in enumerate(lengths):
        start = s * hidden_segments.size(1)
        rec_f = raw_reconstructed[0, start:start + seg_len].float()
        tgt_f = hidden_segments[s, :seg_len].detach().float()
        loss_cos = (1.0 - F.cosine_similarity(rec_f, tgt_f, dim=-1)).mean()
        chunk_size = seg_len // memory_slots
        if chunk_size > 0 and seg_len >= memory_slots:
            end = memory_slots * chunk_size
            rec_chunks = rec_f[:end].reshape(memory_slots, chunk_size, -1).mean(dim=1)
            tgt_chunks = tgt_f[:end].reshape(memory_slots, chunk_size, -1).mean(dim=1)
            loss_chunk = (1.0 - F.cosine_similarity(rec_chunks, tgt_chunks, dim=-1)).mean()
        else:
            loss_chunk = loss_cos.new_zeros(())
        losses.append(loss_cos + 0.5 * loss_chunk)
    return torch.stack(losses).mean()


def _distillation_loss(student_logits, teacher_logits, temperature):
    s_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    t_probs = F.softmax(teacher_logits.float() / temperature, dim=-1)
    kl = F.kl_div(s_log_probs, t_probs, reduction="none").sum(-1).mean()
    return (temperature ** 2) * kl


class TrainingObjective(torch.nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.args = args
        self.stage = args.stage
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
        # 逐样本构造无 padding 的因果序列。各项先求和，梯度累积时再按样本数归一化。
        rows = [self._loss_components(row) for row in batch]
        parts = {k: torch.stack([row[k] for row in rows]).sum() for k in rows[0]}
        self._last_components = {k: v.detach() for k, v in parts.items()}
        args = self.args
        if self.stage == "selector":
            return parts["loss_infonce"] + args.lambda_margin * parts["loss_margin"]
        loss = (parts["loss_next_token"] + args.rec_loss_weight * parts["loss_rec"]
                + args.ctx_token_loss_weight * parts["loss_tok"])
        if self.stage == "stage1":
            loss = loss + args.distill_loss_weight * parts["loss_distill"]
        return loss

    def _loss_components(self, row):
        args = self.args
        model = self.model
        field = "text" if self.stage == "stage1" else "context"
        if field not in row and "paragraphs" not in row:
            raise ValueError(f"expected {field} or paragraphs")
        if self.stage == "stage2" and row.get("source") == "longalpaca" and "context" in row:
            context, question = split_longalpaca(row["context"], row["question"])
            row = {**row, "context": context, "question": question}
        if self.stage != "stage1":
            for name in ("question", "answer"):
                if not isinstance(row.get(name), str) or not row[name].strip():
                    raise ValueError(f"expected a nonempty {name}")
        # 只有选择器需要证据区间和分词偏移。
        source_key = "paragraphs" if "paragraphs" in row else field
        document = row if self.stage == "selector" else {source_key: row[source_key]}
        window = window_document(self.tokenizer, document, model.segment_length, args.max_length)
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
            scores = scores.double()
            infonce = selection_infonce_loss(scores, mask, temperature=args.selector_temperature)
            margin = (selection_margin_loss(scores, mask, margin=args.margin)
                      if args.lambda_margin > 0 else scores.new_zeros(()))
            return {"loss_infonce": infonce.float(), "loss_margin": margin.float()}

        length = len(window.ids)
        if self.stage == "stage1":
            # 从全文记忆重构随机短窗，首词由 AE 位置预测。
            if args.memonly_fraction > 0 and random.random() < args.memonly_fraction:
                width = min(random.randint(4, 16), length)
            else:
                width = min(args.pretrain_window_size, length)
            start = random.randint(0, length - width) if length > width else 0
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
        raw = model.decompress_raw(bank, length)
        text = model.prompt_embeddings(prefix + target[:-1], token=int(self.stage == "stage2"))
        logits, loss_tok = model.forward_training_injection(
            text, model.normalize_memory(raw), model._injection_layer,
            context_ids=window.ids if args.ctx_token_loss_weight > 0 else None,
            logits_to_keep=len(target),
        )
        # 最后一个提示位置预测首个目标 token，最后一个目标词预测 EOS。
        labels = torch.tensor(target, device=logits.device)
        loss_next = F.cross_entropy(logits[0].float(), labels)
        zero = loss_next.new_zeros(())
        parts = {
            "loss_next_token": loss_next,
            "loss_rec": _hidden_state_reconstruction_loss(
                raw, hidden, window.lengths, model.memory_slots,
            ) if args.rec_loss_weight > 0 else zero,
            "loss_tok": loss_tok if loss_tok is not None else zero,
        }
        if self.stage == "stage1":
            parts["loss_distill"] = zero
            if args.distill_loss_weight > 0:
                # AE 负责预测首词。窗口内每个词的 logit 与全文教师的同位置对齐。
                teacher = model.teacher_logits_slice([*window.ids, model.eos_id], start, width)
                parts["loss_distill"] = _distillation_loss(
                    logits[:, 1:1 + width], teacher, args.distill_temperature,
                )
        return parts


def _batches(stream, offsets, sampler, consumed):
    epoch, skip = divmod(consumed, len(sampler))
    while True:
        sampler.sampler.set_epoch(epoch)
        for indices in islice(sampler, skip, None):
            rows = []
            for index in indices:
                stream.seek(offsets[index])
                rows.append(json.loads(stream.readline()))
            yield rows
        epoch += 1
        skip = 0


def _learning_rate(step, steps, warmup_steps, peak_lr):
    # 更新从 1 编号。无预热时首步取峰值，余弦曲线在最后一次更新之后才降至零。
    peak_step = max(1, warmup_steps)
    if step <= peak_step:
        return peak_lr * step / peak_step
    progress = (step - peak_step) / (steps + 1 - peak_step)
    return peak_lr * (1 + math.cos(math.pi * progress)) / 2


def _train(args, device, stream, rank, world_size):
    if rank == 0:
        validate_swanlab_credentials(args.swanlab_mode)
        if (args.output_dir / "training_summary.json").exists():
            raise FileExistsError(f"training already completed: {args.output_dir}")
        if not args.resume and (args.output_dir / "metrics.jsonl").exists():
            raise FileExistsError(f"existing training output, use --resume: {args.output_dir}")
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
    steps_per_epoch = math.ceil(len(sampler) / args.grad_accum)
    steps = args.steps or args.epochs * steps_per_epoch
    warmup_steps = math.ceil(steps * args.warmup_ratio)
    if rank == 0:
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
    settings = training_config(args, world_size)
    del settings["resume"]
    settings.update(
        objective.settings, steps=steps, num_samples=len(offsets),
        warmup_steps=warmup_steps,
        trainable_parameters=sum(p.numel() for p in trainable.values()),
    )
    start_step, elapsed_offset = 0, 0.0
    if args.resume:
        start_step, elapsed_offset = restore_checkpoint(
            objective, trainable, weights, optimizer, settings, rank, device,
        )
        if rank == 0:
            print(f"resumed={args.output_dir} | step={start_step}/{steps}")
    # 按轮训练时，每轮末步只消耗剩余微批；固定步数模式下梯度累积跨轮继续。
    consumed = start_step * args.grad_accum
    if args.epochs:
        epochs, within = divmod(start_step, steps_per_epoch)
        consumed = epochs * len(sampler) + within * args.grad_accum
    batches = _batches(stream, offsets, sampler, consumed)
    if rank == 0:
        print(f"samples={len(offsets)} | ranks={world_size} | steps={steps} "
              f"| batch={args.batch_size} | grad_accum={args.grad_accum} "
              f"| trainable={settings['trainable_parameters']}")
    metrics = args.output_dir / "metrics.jsonl"
    tracking = swanlab_run(
        args.output_dir, mode=args.swanlab_mode, project=args.swanlab_project,
        run_name=args.swanlab_run_name or default_swanlab_run_name(args.output_dir),
        group=args.swanlab_group or f"sedem_{args.stage}",
        tags=("scope:reproduction", "method:sedem", f"stage:{args.stage}", *args.swanlab_tags),
        config=settings.copy(), device=device, resume=args.resume,
    ) if rank == 0 else nullcontext(lambda step, values: None)
    with (
        tracking as log_swanlab,
        open_metrics(metrics, start_step) if rank == 0 else nullcontext() as log,
    ):
        for step in range(start_step + 1, steps + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            step_started = perf_counter()
            count = args.grad_accum
            if args.epochs and step % steps_per_epoch == 0:
                count = len(sampler) - (steps_per_epoch - 1) * args.grad_accum
            group = list(islice(batches, count))
            size = sum(map(len, group))
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                objective.zero_grad(set_to_none=True)
            batch_losses = []
            for i, batch in enumerate(group):
                sync = world_size == 1 or i == count - 1
                with nullcontext() if sync else train.no_sync():
                    loss = train(batch)
                    (loss / size).backward()
                components = objective._last_components
                batch_losses.append(torch.stack([loss.detach(), *components.values()]))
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
            total = torch.stack(batch_losses).sum(0)
            if world_size > 1:
                dist.all_reduce(total)
            peak_memory_gib = step_peak_memory_gib(device, world_size)
            now = perf_counter()
            elapsed = elapsed_offset + (now - started)
            if rank == 0:
                means = (total / (size * world_size)).tolist()
                losses = dict(zip(("loss", *components), means, strict=True))
                record = {"step": step, **losses, "grad_norm": norm.item(),
                          "lr": lr, "elapsed_seconds": elapsed,
                          "step_seconds": now - step_started}
                if peak_memory_gib is not None:
                    record["peak_memory_gib"] = peak_memory_gib
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                log_swanlab(step, format_train_metrics(record))
                if step == 1 or step % 50 == 0 or step == steps:
                    print(f"step={step}/{steps} | loss={record['loss']:.5g} | lr={lr:.4g} "
                          f"| elapsed={record['elapsed_seconds']:.1f}s")
            if args.save_steps and step % args.save_steps == 0 and step < steps:
                save_checkpoint(objective, weights, optimizer, settings, step, elapsed, rank, device)
    if args.stage == "selector":
        count = torch.tensor(objective.all_positive_samples, device=device)
        if world_size > 1:
            dist.all_reduce(count)
        settings["all_positive_samples"] = count.item()
        if rank == 0 and count.item():
            print(f"selector: {count.item()} samples with no negative blocks (zero InfoNCE loss)")
    if rank == 0:
        objective.save(args.output_dir, weights)
        settings["elapsed_seconds"] = elapsed_offset + (perf_counter() - started)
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
        rank = int(os.environ.get("RANK", "0"))
        if rank == 0:
            args.output_dir.mkdir(parents=True, exist_ok=True)
        lock = run_lock(args.output_dir) if rank == 0 else nullcontext()
        with lock, args.train_file.open("rb") as stream:
            _train(args, device, stream, rank, world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
