"""在 Qwen3-ICAE 上训练 Virtual Distractor Scaling。"""

import argparse
import json
import math
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import get_cosine_schedule_with_warmup, set_seed

from benchmarks.io import write_json

from .. import validate_name
from ..exp5_antibias_projector.train import (
    TOKEN_COUNTS, _batches, _save_checkpoint, _select_dev_subset,
    add_training_arguments, run_distributed, validate_training_args,
)
from . import EXPERIMENT_ARTIFACT_ROOT
from .data import SYSTEM_PROMPTS, VDSCollator, VDSQADataset
from .mask import vds_alpha_max_for_step
from .model import VDSICAE
from .tracking import Exp6SwanLabTracker


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Initial Qwen3-ICAE adapter")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--validation-file", type=Path, required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--train-mode", choices=("encoder_only", "joint_unfreeze"), default="joint_unfreeze"
    )
    parser.add_argument("--reader-lora-r", type=int, default=16)
    parser.add_argument("--reader-lora-alpha", type=int, default=32)
    parser.add_argument("--num-distractors", type=int, nargs="+", default=[3], metavar="D")
    parser.add_argument("--abstention-prob", type=float, default=0.15)
    parser.add_argument("--system-prompt", choices=SYSTEM_PROMPTS, default="qa")
    parser.add_argument("--max-doc-tokens", type=int, default=1024)
    parser.add_argument("--vds-alpha-max", type=float, default=64.0)
    parser.add_argument("--vds-alpha-warmup", type=float, default=4.0)
    parser.add_argument("--vds-warmup-frac", type=float, default=0.1)
    parser.add_argument("--vds-ramp-frac", type=float, default=0.4)
    parser.add_argument("--vds-mask-mode", choices=("cross_doc", "qa_only"), default="cross_doc")
    parser.add_argument("--vds-d0-prob", type=float, default=0.2)
    add_training_arguments(parser, learning_rate=5e-5)
    args = parser.parse_args(argv)
    validate_training_args(parser, args)
    try:
        vds_alpha_max_for_step(1, args.max_steps, args.vds_alpha_max, args.vds_alpha_warmup,
                               args.vds_warmup_frac, args.vds_ramp_frac)
    except ValueError as error:
        parser.error(str(error))
    return args


def _model_inputs(batch, device):
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items() if key not in {"has_distractors", "document_tokens"}
    }


@torch.no_grad()
def _evaluate(model, loader, device, vds_alpha_max, vds_mask_mode):
    model.eval()
    scales = {"loss": 0.0}
    if vds_alpha_max > 1:
        scales["vds_loss"] = math.log(vds_alpha_max)
    totals = {key: torch.zeros((), device=device) for key in scales}
    for batch in loader:
        inputs = _model_inputs(batch, device)
        has_distractors = batch["has_distractors"].to(device, torch.float32)
        for key, scale in scales.items():
            result = model(**inputs, log_alpha=has_distractors * scale, vds_mask_mode=vds_mask_mode)
            totals[key] += result["loss"] * len(has_distractors)
    model.train()
    return {key: total.item() / len(loader.dataset) for key, total in totals.items()}


def _log(output, row, tracker):
    with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
    tracker.log_row(row)
    print(f"{row['split']} | step {row['step']} | loss {row['loss']:.4f}", flush=True)


def train(args, device, rank, world_size):
    for name in ("model_path", "checkpoint", "train_file", "validation_file", "output_dir"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser().resolve())
    if args.run_name is None:
        timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M")
        args.run_name = (
            args.output_dir.name if args.output_dir else
            f"{args.train_mode}_{args.vds_mask_mode}_a{args.vds_alpha_max:g}_{timestamp}"
        )
    validate_name(args.run_name)
    output = (args.output_dir or EXPERIMENT_ARTIFACT_ROOT / "runs" / args.run_name).resolve()
    set_seed(args.seed)
    model = VDSICAE.from_pretrained(
        args.model_path, args.checkpoint, device=device, train_mode=args.train_mode,
        reader_lora_r=args.reader_lora_r, reader_lora_alpha=args.reader_lora_alpha,
    )
    icae = model.icae
    bounds = args.num_distractors
    options = dict(
        tokenizer=icae.tokenizer, first_mem_id=icae.vocab_size, ft_token_id=icae.ft_token_id,
        mem_size=icae.mem_size, compression_rate=icae.mean_compression_rate,
        num_distractors=bounds[0] if len(bounds) == 1 else tuple(bounds),
        abstention_prob=args.abstention_prob, vds_d0_prob=args.vds_d0_prob,
        system_prompt=args.system_prompt, max_doc_tokens=args.max_doc_tokens, seed=args.seed,
    )
    dataset = VDSQADataset(args.train_file, **options)
    collate = VDSCollator(icae.pad_token_id)
    distributed = world_size > 1
    sampler = DistributedSampler(dataset, seed=args.seed) if distributed else None
    loader = DataLoader(
        dataset, batch_size=args.batch_size, collate_fn=collate, sampler=sampler,
        shuffle=sampler is None, generator=torch.Generator().manual_seed(args.seed),
    )
    parameters = [p for p in model.parameters() if p.requires_grad]
    tracking = nullcontext()
    if rank == 0:
        dev = VDSQADataset(args.validation_file, **options)
        subset = _select_dev_subset(dev, args.max_dev_samples, args.seed)
        dev_loader = DataLoader(subset, batch_size=args.batch_size, collate_fn=collate)
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError(f"Training output directory is not empty: {output}")
        config = {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "output_dir": str(output), "world_size": world_size, "mem_size": icae.mem_size,
            "compression_rate": icae.mean_compression_rate, "dev_samples": len(subset),
        }
        write_json(output / "config.json", config)
        tracking = Exp6SwanLabTracker(
            output, config, mode=args.swanlab_mode, project=args.swanlab_project,
            group=args.swanlab_group, tags=args.swanlab_tag, run_id=args.swanlab_run_id,
        )
        print(
            f"Train | {args.run_name} | {len(dataset)} QA / {len(dataset.documents)} docs | "
            f"dev {len(subset)}/{len(dev)} QA | "
            f"{sum(p.numel() for p in parameters):,} trainable | {output}",
            flush=True,
        )
    cuda = device.type == "cuda"
    training_model = model
    if distributed:
        training_model = DistributedDataParallel(
            model, device_ids=[device.index] if cuda else None, broadcast_buffers=False,
        )
    torch.manual_seed(args.seed + rank)
    alpha_rng = torch.Generator(device=device).manual_seed(args.seed + rank)
    training_model.train()
    optimizer = torch.optim.AdamW(
        parameters, lr=args.learning_rate, weight_decay=args.weight_decay, fused=cuda
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.lr_warmup_steps, args.max_steps)
    batches = _batches(loader, sampler)
    totals = torch.zeros(3, device=device)  # 题目等权的 loss、log_alpha 和 D=0 计数
    counts = torch.zeros(1 + len(TOKEN_COUNTS), dtype=torch.long, device=device)
    seen_tokens = dict.fromkeys(TOKEN_COUNTS, 0)
    elapsed, logged_step, peak_bytes = 0.0, 0, 0
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    with tracking as tracker:
        for step in range(1, args.max_steps + 1):
            started = perf_counter()
            cur_alpha_max = vds_alpha_max_for_step(
                step, args.max_steps, args.vds_alpha_max, args.vds_alpha_warmup,
                args.vds_warmup_frac, args.vds_ramp_frac,
            )
            microbatches = [next(batches) for _ in range(args.gradient_accumulation_steps)]
            questions = sum(len(batch["labels"]) for batch in microbatches)
            optimizer.zero_grad(set_to_none=True)
            for index, batch in enumerate(microbatches, 1):
                present = batch["has_distractors"].to(device)
                log_alpha = torch.rand(present.shape, device=device, generator=alpha_rng)
                log_alpha.mul_(math.log(cur_alpha_max)).masked_fill_(~present, 0)
                sync = (
                    training_model.no_sync()
                    if distributed and index < len(microbatches)
                    else nullcontext()
                )
                with sync:
                    result = training_model(
                        **_model_inputs(batch, device),
                        log_alpha=log_alpha, vds_mask_mode=args.vds_mask_mode,
                    )
                    loss = result["loss"]
                    (loss * (len(present) / questions)).backward()
                totals[0] += loss.detach() * len(present)
                totals[1] += log_alpha.sum()
                totals[2] += (~present).sum()
                counts[1] += batch["document_tokens"]
                counts[2] += result["writer_tokens"]
                counts[3] += result["reader_tokens"]
            counts[0] += questions
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()

            final = step == args.max_steps
            report = step == 1 or step % args.logging_steps == 0 or final
            evaluate = step % args.eval_steps == 0 or final
            save = step % args.save_steps == 0 or final
            if cuda and (report or evaluate or save):
                torch.cuda.synchronize(device)
                peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated(device))
            elapsed += perf_counter() - started
            if report:
                peak = counts.new_tensor(peak_bytes)
                if distributed:
                    dist.reduce(totals, dst=0)
                    dist.reduce(counts, dst=0)
                    dist.reduce(peak, dst=0, op=dist.ReduceOp.MAX)
                if rank == 0:
                    loss_mean, log_alpha_mean, d0_frac = (totals / counts[0]).tolist()
                    for key, count in zip(TOKEN_COUNTS, counts[1:].tolist(), strict=True):
                        seen_tokens[key] += count
                    _log(output, {
                        "step": step, "split": "train", "loss": loss_mean, "lr": lr,
                        "grad_norm": grad_norm.item(), "vds_alpha_max": cur_alpha_max,
                        "vds_log_alpha_mean": log_alpha_mean, "vds_d0_frac": d0_frac,
                        "seconds_per_step": elapsed / (step - logged_step),
                        "peak_allocated_gib": peak.item() / 2**30, **seen_tokens,
                    }, tracker)
                totals.zero_()
                counts.zero_()
                elapsed, logged_step = 0.0, step
            if rank == 0:
                if evaluate:
                    scores = _evaluate(model, dev_loader, device, args.vds_alpha_max, args.vds_mask_mode)
                    _log(output, {"step": step, "split": "dev", **scores}, tracker)
                    if cuda:
                        torch.cuda.reset_peak_memory_stats(device)
                if save:
                    _save_checkpoint(model, output, step)
            if distributed and (evaluate or save):
                dist.barrier()


def main(argv=None):
    run_distributed(parse_args(argv), train)


if __name__ == "__main__":
    main()
