"""在短窗 QA 数据上训练带浅层 K/V 矩匹配正则的 ICAE。"""

import argparse
import json
import math
import random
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
from ..exp5_antibias_projector.data import SYSTEM_PROMPTS, AntiBiasCollator, AntiBiasQADataset
from ..exp5_antibias_projector.model import _load_icae
from ..exp5_antibias_projector.tracking import SwanLabTracker, format_metric_values
from ..exp5_antibias_projector.train import (
    _batches,
    _save_checkpoint,
    _select_dev_subset,
    add_training_arguments,
    run_distributed,
    validate_training_args,
)
from . import EXPERIMENT_ARTIFACT_ROOT
from .model import TRAIN_MODES, ShallowKVRegICAE
from .regularizer import REG_MODES, ShallowKVRegularizer

LOSSES = ("loss", "task_loss", "kv_mean_loss", "k_top4_loss")
DIAGNOSTICS = ("k_mean_rel_err", "v_mean_rel_err", "k_top4_share")
SWANLAB_METRICS = {
    **{k: f"train/{k}" for k in (*LOSSES, *DIAGNOSTICS, "grad_norm", "lr")},
    **{k: f"resources/{k}" for k in ("elapsed_seconds", "step_seconds", "peak_memory_gib")},
    "dev/loss": "dev/loss",
    "dev/task_loss": "dev/task_loss",
}


class Exp11SwanLabTracker(SwanLabTracker):
    """复用独立 worker，训练和验证指标按同一优化步记录。"""

    @staticmethod
    def build_metadata(config, project, group, tags):
        return {
            "project": project,
            "group": group,
            "job_type": "train",
            "tags": sorted({
                "scope:exploration", "exp:exp11", "method:icae",
                f"train_mode:{config['train_mode']}", f"reg_mode:{config['reg_mode']}", *tags,
            }),
        }

    @staticmethod
    def defined_metrics(config):
        return list(SWANLAB_METRICS.values())

    @staticmethod
    def format_values(row, config):
        return format_metric_values(row, SWANLAB_METRICS)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model-path", "checkpoint", "train-file", "validation-file", "target-stats"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--train-mode", choices=TRAIN_MODES, default="encoder_only")
    parser.add_argument("--reader-lora-r", type=int, default=16)
    parser.add_argument("--reader-lora-alpha", type=int, default=32)
    parser.add_argument("--reg-mode", choices=REG_MODES, default="kv_mean_top4")
    parser.add_argument("--reg-layers", default="0-6")
    parser.add_argument("--lambda-mean", type=float, default=1.0)
    parser.add_argument("--lambda-top4", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--basis-update-steps", type=int, default=10)
    parser.add_argument("--warmup-docs", type=int, default=64)
    parser.add_argument("--num-distractors", type=int, nargs="+", default=[0], metavar="D")
    parser.add_argument("--abstention-prob", type=float, default=0.0)
    parser.add_argument("--system-prompt", choices=SYSTEM_PROMPTS, default="qa")
    parser.add_argument("--max-doc-tokens", type=int, default=1024)
    add_training_arguments(parser, learning_rate=5e-5)
    args = parser.parse_args(argv)
    validate_training_args(parser, args)
    if args.warmup_docs < 1:
        parser.error("--warmup-docs must be positive")
    if any(x < 0 or not math.isfinite(x) for x in (args.lambda_mean, args.lambda_top4)):
        parser.error("--lambda-mean and --lambda-top4 must be finite and nonnegative")
    return args


def _model_inputs(batch, device):
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items() if key not in ("document_tokens", "segment_doc_ids")
    }


@torch.no_grad()
def _evaluate(
    model: ShallowKVRegICAE, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    """冻结训练集 EMA，按题目等权统计验证集总损失和纯任务损失。"""
    model.eval()
    totals = torch.zeros(2, device=device)
    for batch in loader:
        result = model(**_model_inputs(batch, device))
        totals += torch.stack([result["loss"], result["task_loss"]]) * len(batch["labels"])
    model.train()
    loss, task_loss = (totals / len(loader.dataset)).tolist()
    return {"dev/loss": loss, "dev/task_loss": task_loss}


@torch.autocast("cuda", enabled=False)
def train(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:
    """单卡或 DDP 训练。只由主进程预热、验证和写出适配器。"""
    for name, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, name, path.expanduser().resolve())
    if args.run_name is None:
        timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
        args.run_name = (
            args.output_dir.name if args.output_dir
            else f"{args.train_mode}_{args.reg_mode}_{timestamp}"
        )
    validate_name(args.run_name)
    output = (args.output_dir or EXPERIMENT_ARTIFACT_ROOT / "runs" / args.run_name).resolve()
    set_seed(args.seed)
    regularizer = ShallowKVRegularizer(
        target_stats=torch.load(args.target_stats, map_location="cpu", weights_only=True),
        reg_mode=args.reg_mode, reg_layers=args.reg_layers, ema_decay=args.ema_decay,
        basis_update_steps=args.basis_update_steps,
    )
    icae = _load_icae(args.model_path, args.checkpoint, device)
    model = ShallowKVRegICAE(
        icae, regularizer, train_mode=args.train_mode,
        lambda_mean=args.lambda_mean, lambda_top4=args.lambda_top4,
        reader_lora_r=args.reader_lora_r, reader_lora_alpha=args.reader_lora_alpha,
    )
    bounds = args.num_distractors
    options = dict(
        tokenizer=icae.tokenizer, first_mem_id=icae.vocab_size, ft_token_id=icae.ft_token_id,
        mem_size=icae.mem_size, compression_rate=icae.mean_compression_rate,
        num_distractors=bounds[0] if len(bounds) == 1 else tuple(bounds),
        abstention_prob=args.abstention_prob, system_prompt=args.system_prompt,
        max_doc_tokens=args.max_doc_tokens, seed=args.seed,
    )
    dataset = AntiBiasQADataset(args.train_file, **options)
    collate = AntiBiasCollator(icae.pad_token_id)
    distributed = world_size > 1
    sampler = DistributedSampler(dataset, seed=args.seed) if distributed else None
    loader = DataLoader(
        dataset, batch_size=args.batch_size, collate_fn=collate, sampler=sampler,
        shuffle=sampler is None, generator=torch.Generator().manual_seed(args.seed),
    )
    parameters = [p for p in model.parameters() if p.requires_grad]
    tracking = nullcontext()
    if rank == 0:
        dev = AntiBiasQADataset(args.validation_file, **options)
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
        tracking = Exp11SwanLabTracker(
            output, config, mode=args.swanlab_mode, project=args.swanlab_project,
            group=args.swanlab_group, tags=args.swanlab_tag, run_id=args.swanlab_run_id,
        )
        print(
            f"{args.run_name} | 训练 {len(dataset)} 题 / {len(dataset.documents)} 篇 | "
            f"验证 {len(subset)}/{len(dev)} 题 | 可训练参数 {sum(p.numel() for p in parameters):,} "
            f"| {output}", flush=True,
        )
        count = min(args.warmup_docs, len(dataset.documents))
        indices = random.Random(args.seed).sample(range(len(dataset.documents)), count)
        model.eval()
        model.warmup_ema(
            [dataset.encode_document(i) for i in indices],
            args.batch_size,
            dataset.template["reader_prefix_ids"],
        )
        print(f"EMA 预热完成 | {count} 篇训练文档", flush=True)

    cuda = device.type == "cuda"
    training_model = model
    if distributed:
        for buffer in regularizer.buffers():
            dist.broadcast(buffer, src=0)
        training_model = DistributedDataParallel(
            model, device_ids=[device.index] if cuda else None, broadcast_buffers=False,
        )
    torch.manual_seed(args.seed + rank)
    training_model.train()
    optimizer = torch.optim.AdamW(
        parameters, lr=args.learning_rate, weight_decay=args.weight_decay, fused=cuda,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.lr_warmup_steps, args.max_steps)
    batches = _batches(loader, sampler)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    with tracking as tracker:
        start = perf_counter()
        for step in range(1, args.max_steps + 1):
            started = perf_counter()
            microbatches = [next(batches) for _ in range(args.gradient_accumulation_steps)]
            questions = sum(len(batch["labels"]) for batch in microbatches)
            totals = torch.zeros(len(LOSSES) + len(DIAGNOSTICS), device=device)
            optimizer.zero_grad(set_to_none=True)
            for index, batch in enumerate(microbatches, 1):
                weight = len(batch["labels"]) / questions
                sync = (
                    training_model.no_sync()
                    if distributed and index < len(microbatches)
                    else nullcontext()
                )
                with sync:
                    result = training_model(**_model_inputs(batch, device), step=step)
                    (result["loss"] * weight).backward()
                totals[:len(LOSSES)] += torch.stack([result[k].detach() for k in LOSSES]) * weight
                totals[len(LOSSES):] += totals.new_tensor([result[k] for k in DIAGNOSTICS]) * weight
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()

            peak = totals.new_tensor(torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0)
            if distributed:
                # DistributedSampler 让各进程每步题数一致。
                dist.reduce(totals, dst=0)
                dist.reduce(peak, dst=0, op=dist.ReduceOp.MAX)
            final = step == args.max_steps
            evaluate = step % args.eval_steps == 0 or final
            save = step % args.save_steps == 0 or final
            if rank == 0:
                averages = (totals / world_size).tolist()
                metrics = dict(zip((*LOSSES, *DIAGNOSTICS), averages, strict=True))
                now = perf_counter()
                metrics.update(
                    step=step, lr=lr, grad_norm=grad_norm.item(), peak_memory_gib=peak.item(),
                    elapsed_seconds=now - start, step_seconds=now - started,
                )
                if evaluate:
                    metrics.update(_evaluate(model, dev_loader, device))
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    print(json.dumps(metrics, allow_nan=False), file=stream)
                tracker.log_row(metrics)
                if step == 1 or step % args.logging_steps == 0 or evaluate:
                    dev_text = f" | dev {metrics['dev/loss']:.4f}" if evaluate else ""
                    print(
                        f"step {step} | loss {metrics['loss']:.4f} | task {metrics['task_loss']:.4f} "
                        f"| mean {metrics['kv_mean_loss']:.4f} | top4 {metrics['k_top4_loss']:.4f}"
                        f"{dev_text}", flush=True,
                    )
                if save:
                    _save_checkpoint(model, output, step)
            if distributed and (evaluate or save):
                dist.barrier()


def main(argv=None):
    run_distributed(parse_args(argv), train)


if __name__ == "__main__":
    main()
