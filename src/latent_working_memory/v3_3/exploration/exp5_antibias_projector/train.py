"""Train the Stage 1 projector from a Qwen3-ICAE checkpoint."""

import argparse
from importlib import import_module
import json
import os
import random
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zoneinfo import ZoneInfo

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
from transformers import get_cosine_schedule_with_warmup, set_seed

from .. import validate_name
from . import EXPERIMENT_ARTIFACT_ROOT
from .data import SYSTEM_PROMPTS, AntiBiasCollator, AntiBiasQADataset
from .tracking import DEFAULT_SWANLAB_PROJECT, Exp5SwanLabTracker

METRICS = ("loss", "task_loss", "iso_loss", "proj_scale_mean", "proj_r_bias", "proj_iso_cos2")
TOKEN_COUNTS = ("document_tokens", "writer_tokens", "reader_tokens")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Initial Qwen3-ICAE adapter")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--validation-file", type=Path, required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--train-mode",
        choices=("projector_only", "encoder_projector", "joint_unfreeze"),
        default="projector_only",
    )
    parser.add_argument("--reader-lora-r", type=int, default=16)
    parser.add_argument("--reader-lora-alpha", type=int, default=32)
    parser.add_argument(
        "--proj-mode",
        choices=("plain_mlp", "center_scale", "center_iso", "vocab_align", "whiten_scale", "whiten_iso"),
        required=True,
    )
    parser.add_argument("--proj-mlp-dim", type=int, default=1024)
    parser.add_argument("--proj-mlp-depth", type=int, default=2)
    parser.add_argument(
        "--proj-center-granularity", choices=("per_slot", "global"), default="per_slot"
    )
    parser.add_argument("--proj-ema-decay", type=float, default=0.99)
    parser.add_argument("--proj-scale-mode", choices=("scalar", "per_slot"), default="scalar")
    parser.add_argument("--proj-init-scale", type=float, default=135.0)
    parser.add_argument("--proj-iso-margin", type=float, default=0.15)
    parser.add_argument("--proj-iso-weight", type=float, default=0.1)
    parser.add_argument("--proj-queue-size", type=int, default=128)
    parser.add_argument("--proj-eps", type=float, default=1e-6)
    parser.add_argument("--warmup-docs", type=int, default=128)
    parser.add_argument("--no-warmup-ema", action="store_true")
    parser.add_argument("--num-distractors", type=int, nargs="+", default=[0], metavar="D")
    parser.add_argument("--abstention-prob", type=float, default=0.0)
    parser.add_argument("--system-prompt", choices=SYSTEM_PROMPTS, default="qa")
    parser.add_argument("--max-doc-tokens", type=int, default=1024)
    add_training_arguments(parser, learning_rate=1e-4)
    args = parser.parse_args()
    validate_training_args(parser, args)
    if args.warmup_docs < 1:
        parser.error("--warmup-docs must be positive")
    return args


def add_training_arguments(parser, learning_rate):
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1, help="Questions per device")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=learning_rate)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr-warmup-steps", type=int, default=50)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument(
        "--max-dev-samples", type=int, help="Cap dev QA count via deterministic in-memory sampling"
    )
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--swanlab-mode", choices=("disabled", "offline", "online"), default="disabled"
    )
    parser.add_argument("--swanlab-project", default=DEFAULT_SWANLAB_PROJECT)
    parser.add_argument("--swanlab-group")
    parser.add_argument("--swanlab-tag", action="append", default=[])
    parser.add_argument("--swanlab-run-id")


def validate_training_args(parser, args):
    if len(args.num_distractors) not in (1, 2):
        parser.error("--num-distractors takes one fixed count or two endpoints")
    if (
        min(
            args.batch_size,
            args.gradient_accumulation_steps,
            args.max_steps,
            args.logging_steps,
            args.eval_steps,
            args.save_steps,
            args.max_grad_norm,
        )
        <= 0
    ):
        parser.error("batch, step intervals, training steps and max-grad-norm must be positive")
    if args.lr_warmup_steps < 0:
        parser.error("--lr-warmup-steps must be nonnegative")
    if args.max_dev_samples is not None and args.max_dev_samples < 1:
        parser.error("--max-dev-samples must be positive")
    if args.swanlab_mode != "disabled" and not (
        args.swanlab_project.strip() and (args.swanlab_group or "").strip()
    ):
        parser.error("SwanLab tracking requires non-empty --swanlab-project and --swanlab-group")
    if args.run_name is not None:
        try:
            validate_name(args.run_name)
        except ValueError as error:
            parser.error(f"--run-name: {error}")


def _select_dev_subset(dataset, max_samples, seed):
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    indices = sorted(random.Random(seed).sample(range(len(dataset)), max_samples))
    return Subset(dataset, indices)


def _batches(loader, sampler):
    epoch = 0
    while True:
        loader.dataset.epoch = epoch
        if sampler is not None:
            sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


@torch.no_grad()
def _warmup(model, dataset, count, batch_size, device):
    indices = random.Random(dataset.seed).sample(
        range(len(dataset.documents)), min(count, len(dataset.documents))
    )

    def samples():
        for start in range(0, len(indices), batch_size):
            docs = [dataset.encode_document(index) for index in indices[start : start + batch_size]]
            tokens = torch.tensor([token for doc in docs for token in doc], device=device)
            yield model.encode_segments(tokens, [len(doc) for doc in docs])

    started = perf_counter()
    model.eval()
    model.projector.warmup_from_samples(samples())
    print(
        f"EMA warmup | {len(indices)} train documents | {perf_counter() - started:.1f}s", flush=True
    )


def _forward(model, batch, device):
    inputs = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
        if key != "document_tokens"
    }
    result = model(**inputs)
    metrics = {**result, **result["stats"]}
    return result["loss"], torch.stack([metrics[key].detach().float() for key in METRICS])


@torch.no_grad()
def _evaluate(model, loader, device):
    model.eval()
    totals = torch.zeros(len(METRICS), device=device)
    for batch in loader:
        _, values = _forward(model, batch, device)
        totals += values * len(batch["labels"])
    model.train()
    return dict(zip(METRICS, (totals / len(loader.dataset)).tolist(), strict=True))


def _save_checkpoint(model, output, step):
    destination = output / "checkpoints" / f"step-{step:06d}"
    destination.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        staged = Path(scratch) / "checkpoint"
        model.save_checkpoint(staged)
        staged.rename(destination)
    print(f"Checkpoint | step {step} | {destination}", flush=True)


def train(args, device, rank, world_size):
    args.model_path = args.model_path.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.train_file = args.train_file.expanduser().resolve()
    args.validation_file = args.validation_file.expanduser().resolve()
    if args.output_dir is not None:
        args.output_dir = args.output_dir.expanduser().resolve()
    if args.run_name is None:
        timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M")
        args.run_name = (
            args.output_dir.name
            if args.output_dir is not None
            else f"{args.proj_mode}_{args.train_mode}_{timestamp}"
        )
    validate_name(args.run_name)
    AntiBiasICAE = import_module(f"{__package__}.model").AntiBiasICAE

    output = (args.output_dir or EXPERIMENT_ARTIFACT_ROOT / "runs" / args.run_name).resolve()
    set_seed(args.seed)
    model = AntiBiasICAE.from_pretrained(
        args.model_path,
        args.checkpoint,
        device=device,
        train_mode=args.train_mode,
        reader_lora_r=args.reader_lora_r,
        reader_lora_alpha=args.reader_lora_alpha,
        **{key: value for key, value in vars(args).items() if key.startswith("proj_")},
    )
    icae = model.icae
    distractors = args.num_distractors
    data_options = dict(
        tokenizer=icae.tokenizer,
        first_mem_id=icae.vocab_size,
        ft_token_id=icae.ft_token_id,
        mem_size=icae.mem_size,
        compression_rate=icae.mean_compression_rate,
        num_distractors=distractors[0] if len(distractors) == 1 else tuple(distractors),
        abstention_prob=args.abstention_prob,
        system_prompt=args.system_prompt,
        max_doc_tokens=args.max_doc_tokens,
        seed=args.seed,
    )
    dataset = AntiBiasQADataset(args.train_file, **data_options)
    collator = AntiBiasCollator(icae.pad_token_id)
    distributed = world_size > 1
    sampler = DistributedSampler(dataset, seed=args.seed) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        collate_fn=collator,
        generator=torch.Generator().manual_seed(args.seed),
    )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("This projector and train mode have no trainable parameters")
    tracking = nullcontext()
    if rank == 0:
        dev = AntiBiasQADataset(args.validation_file, **data_options)
        dev_eval = _select_dev_subset(dev, args.max_dev_samples, args.seed)
        dev_loader = DataLoader(dev_eval, batch_size=args.batch_size, collate_fn=collator)
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError(f"Training output directory is not empty: {output}")
        config = {
            **vars(args),
            "output_dir": output,
            "world_size": world_size,
            "compression_rate": icae.mean_compression_rate,
            "dev_samples": len(dev_eval),
            "projector": asdict(model.projector.config),
        }
        (output / "config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
        tracking = Exp5SwanLabTracker(
            output,
            config,
            mode=args.swanlab_mode,
            project=args.swanlab_project,
            group=args.swanlab_group,
            tags=args.swanlab_tag,
            run_id=args.swanlab_run_id,
        )
        dev_label = f"{len(dev_eval)}/{len(dev)}" if len(dev_eval) < len(dev) else str(len(dev))
        print(
            f"Train | {args.run_name} | {len(dataset)} QA / {len(dataset.documents)} docs | "
            f"dev {dev_label} QA | {sum(param.numel() for param in parameters):,} trainable | {output}",
            flush=True,
        )
        if args.proj_mode != "plain_mlp" and not args.no_warmup_ema:
            _warmup(model, dataset, args.warmup_docs, args.batch_size, device)

    if distributed:
        for buffer in model.projector.buffers():
            dist.broadcast(buffer, src=0)
        training_model = DistributedDataParallel(
            model,
            device_ids=[device.index],
            broadcast_buffers=False,
        )
    else:
        training_model = model
    torch.manual_seed(args.seed + rank)
    training_model.train()
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.lr_warmup_steps, args.max_steps)
    batches = _batches(loader, sampler)
    totals = torch.zeros(len(METRICS), device=device)
    counts = torch.zeros(1 + len(TOKEN_COUNTS), dtype=torch.long, device=device)
    seen_tokens = dict.fromkeys(TOKEN_COUNTS, 0)
    logged_step = 0
    seconds = 0.0
    torch.cuda.reset_peak_memory_stats(device)
    peak_bytes = 0

    with tracking as tracker:
        for step in range(1, args.max_steps + 1):
            started = perf_counter()
            microbatches = [next(batches) for _ in range(args.gradient_accumulation_steps)]
            questions = sum(len(batch["labels"]) for batch in microbatches)
            optimizer.zero_grad(set_to_none=True)
            doc_tokens = 0
            memory_tokens = 0
            reader_tokens = 0
            for index, batch in enumerate(microbatches, 1):
                size = len(batch["labels"])
                sync = (
                    training_model.no_sync()
                    if distributed and index < len(microbatches)
                    else nullcontext()
                )
                with sync:
                    loss, values = _forward(training_model, batch, device)
                    (loss * (size / questions)).backward()
                totals += values * size
                doc_tokens += batch["document_tokens"]
                memory_tokens += batch["segment_doc_ids"].numel() * icae.mem_size
                reader_tokens += batch["prompt_answer_ids"].ne(icae.pad_token_id).sum().item()
            counts[0] += questions
            counts[1] += doc_tokens
            counts[2] += doc_tokens + memory_tokens
            counts[3] += reader_tokens
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            final = step == args.max_steps
            report = step == 1 or step % args.logging_steps == 0 or final
            evaluate = step % args.eval_steps == 0 or final
            save = step % args.save_steps == 0 or final
            if report or evaluate or save:
                torch.cuda.synchronize(device)
            seconds += perf_counter() - started
            if report:
                peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated(device))
                peak = counts.new_tensor(peak_bytes)
                if distributed:
                    dist.all_reduce(totals)
                    dist.all_reduce(counts)
                    dist.reduce(peak, dst=0, op=dist.ReduceOp.MAX)
                if rank == 0:
                    for name, count in zip(TOKEN_COUNTS, counts[1:].tolist(), strict=True):
                        seen_tokens[name] += count
                    metrics = dict(zip(METRICS, (totals / counts[0]).tolist(), strict=True))
                    metrics.update(
                        **seen_tokens,
                        step=step,
                        split="train",
                        lr=scheduler.get_last_lr()[0],
                        grad_norm=grad_norm.item(),
                        seconds_per_step=seconds / (step - logged_step),
                        peak_allocated_gib=peak.item() / 2**30,
                    )
                    _log(output, metrics, tracker)
                totals.zero_()
                counts.zero_()
                seconds = 0.0
                logged_step = step
            if rank == 0:
                if evaluate:
                    peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated(device))
                    _log(
                        output,
                        {"step": step, "split": "dev", **_evaluate(model, dev_loader, device)},
                        tracker,
                    )
                    torch.cuda.reset_peak_memory_stats(device)
                if save:
                    _save_checkpoint(model, output, step)
            if distributed and (evaluate or save):
                dist.barrier()


def _log(output, metrics, tracker):
    with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(metrics) + "\n")
    tracker.log_row(metrics)
    print(
        f"{metrics['split']} | step {metrics['step']} | loss {metrics['loss']:.4f} | "
        f"task {metrics['task_loss']:.4f} | iso {metrics['iso_loss']:.4f}",
        flush=True,
    )


def run_distributed(args, train_fn):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        train_fn(args, device, rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    run_distributed(parse_args(), train)


if __name__ == "__main__":
    main()
