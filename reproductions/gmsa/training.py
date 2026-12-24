"""单卡 GMSA 自编码预训练与指令微调。"""

import argparse
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from transformers import AutoTokenizer

from benchmarks.io import write_json
from reproductions.tracking import (
    add_swanlab_args, default_swanlab_run_name, format_train_metrics, step_peak_memory_gib,
    swanlab_run, validate_swanlab_credentials,
)
from .modeling import DEFAULT_LORA_ALPHA, STAGES, GMSAModel, load_gmsa_checkpoint, validate_window
from .source.gmsa.training_utils import AutoEncodingTokenizeFunction, InstructFTTokenizeFunction


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, required=True, help="本地 JSONL 文件")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, help="从已有权重和对应结构初始化")
    parser.add_argument("--encoder-layers", type=int, default=8)
    parser.add_argument("--fusion-layers", type=int, default=1)
    parser.add_argument("--lora-r", type=int, default=128)
    parser.add_argument("--lora-alpha", type=float, help="默认 32，自训 checkpoint 沿用所存值")
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-targets", default="all-linear", help="all-linear 或逗号分隔的投影名")
    parser.add_argument("--merge-sizes", default="16", help="逗号分隔的正整数，每条样本随机选一个")
    parser.add_argument("--enc-window", type=int, default=0)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--logging-steps", type=int, default=100)
    parser.add_argument("--max-samples", type=int)
    add_swanlab_args(parser, "gmsa")
    args = parser.parse_args(argv)
    for key in ("encoder_layers", "fusion_layers", "lora_r", "lora_alpha", "max_len", "steps",
                "grad_accum", "lr", "max_grad_norm", "logging_steps", "max_samples"):
        value = getattr(args, key)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    if args.save_steps < 0:
        parser.error("--save-steps must be nonnegative")
    if args.weight_decay < 0 or not math.isfinite(args.weight_decay):
        parser.error("--weight-decay must be nonnegative and finite")
    if not 0 <= args.lora_dropout < 1:
        parser.error("--lora-dropout must be in [0, 1)")
    if args.lora_targets != "all-linear":
        targets = [s.strip() for s in args.lora_targets.split(",")]
        if any(not s.isidentifier() for s in targets) or len(set(targets)) != len(targets):
            parser.error("--lora-targets requires all-linear or unique projection names")
        args.lora_targets = sorted(targets)
    try:
        args.merge_sizes = [int(s) for s in args.merge_sizes.split(",")]
        for size in args.merge_sizes:
            validate_window(args.enc_window, size)
    except ValueError as exc:
        parser.error(f"--merge-sizes requires positive integers compatible with --enc-window: {exc}")
    args.model_path = args.model_path.expanduser().resolve(strict=True)
    args.train_file = args.train_file.expanduser().resolve(strict=True)
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.init_checkpoint:
        args.init_checkpoint = args.init_checkpoint.expanduser().absolute()
    return args


def load_examples(path, tokenizer, stage, max_len, max_samples=None):
    """沿用上游的提示优先截断、首个有效答案和 EOS 规则，每次前向使用一条无填充样本。"""
    if tokenizer.eos_token_id is None:
        raise ValueError("GMSA training requires a tokenizer EOS token")
    ae = stage == "autoencoding"
    tokenize = (AutoEncodingTokenizeFunction if ae else InstructFTTokenizeFunction)(tokenizer, max_len)
    examples = []
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{index}: expected a JSON object")
            if not ae:
                answer = row.get("answer")
                if not (isinstance(answer, str) or
                        isinstance(answer, list) and all(isinstance(a, str) for a in answer)):
                    raise ValueError(f"{path}:{index}: answer must be a string or a list of strings")
            try:
                batch = tokenize({key: [value] for key, value in row.items()})
            except ValueError as exc:
                raise ValueError(f"{path}:{index}: {exc}") from exc
            ids, prompt = batch["input_ids"][0], batch["prompt_mask"][0].bool()
            if prompt.all():
                raise ValueError(f"{path}:{index}: no context tokens left after truncation")
            examples.append((ids[~prompt], ids[prompt], batch["labels"][0]))
            if len(examples) == max_samples:
                break
    if not examples:
        raise ValueError(f"{path}: no training examples")
    return examples


@torch.autocast("cuda", enabled=False)
def main(argv=None):
    args = parse_args(argv)
    validate_swanlab_credentials(args.swanlab_mode)
    started = perf_counter()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"GMSA {args.stage} | model={args.model_path} | device={device}")
    print(f"train={args.train_file} | init={args.init_checkpoint} | output={args.output_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    examples = load_examples(args.train_file, tokenizer, args.stage, args.max_len, args.max_samples)
    if args.init_checkpoint:
        model = load_gmsa_checkpoint(args.model_path, args.init_checkpoint, device, args.lora_alpha)
    else:
        model = GMSAModel(
            args.model_path, device, args.encoder_layers, args.fusion_layers, args.lora_r,
            DEFAULT_LORA_ALPHA if args.lora_alpha is None else args.lora_alpha,
            args.lora_dropout, args.lora_targets,
        )
    model.set_stage(args.stage)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    settings = {
        "model_path": str(args.model_path), "train_file": str(args.train_file),
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "stage": args.stage, "steps": args.steps, "grad_accum": args.grad_accum,
        "lr": args.lr, "weight_decay": args.weight_decay, "max_grad_norm": args.max_grad_norm,
        "seed": args.seed, "max_len": args.max_len, "num_samples": len(examples),
        "enc_window": args.enc_window, "merge_sizes": args.merge_sizes,
        "trainable_parameters": sum(p.numel() for p in trainable),
    }
    print(f"samples={len(examples)} | steps={args.steps} | grad_accum={args.grad_accum} "
          f"| trainable={settings['trainable_parameters']}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    remaining = []
    with (
        swanlab_run(
            args.output_dir, mode=args.swanlab_mode, project=args.swanlab_project,
            run_name=args.swanlab_run_name or default_swanlab_run_name(args.output_dir),
            group=args.swanlab_group or f"gmsa_{args.stage}",
            tags=("scope:reproduction", "method:gmsa", f"stage:{args.stage}", *args.swanlab_tags),
            config=settings.copy(), device=device, resume=False,
        ) as log_swanlab,
        (args.output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics,
    ):
        for step in range(1, args.steps + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            step_started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for _ in range(args.grad_accum):
                if not remaining:
                    remaining = examples.copy()
                    rng.shuffle(remaining)
                inputs = [ids.unsqueeze(0).to(device) for ids in remaining.pop()]
                loss = model(*inputs, rng.choice(args.merge_sizes), args.enc_window) / args.grad_accum
                loss.backward()
                loss_sum += loss.detach().item()
            norm = torch.nn.utils.clip_grad_norm_(
                trainable, args.max_grad_norm, error_if_nonfinite=True,
            ).item()
            optimizer.step()
            peak_memory_gib = step_peak_memory_gib(device, 1)
            now = perf_counter()
            record = {
                "step": step, "loss": loss_sum, "grad_norm": norm, "lr": args.lr,
                "elapsed_seconds": now - started, "step_seconds": now - step_started,
            }
            if peak_memory_gib is not None:
                record["peak_memory_gib"] = peak_memory_gib
            metrics.write(json.dumps(record, allow_nan=False) + "\n")
            metrics.flush()
            log_swanlab(step, format_train_metrics(record))
            if step == 1 or step % args.logging_steps == 0 or step == args.steps:
                print(f"step={step}/{args.steps} | loss={loss_sum:.4f} | grad_norm={norm:.4f} "
                      f"| elapsed={record['elapsed_seconds']:.1f}s")
            if args.save_steps and step % args.save_steps == 0 and step < args.steps:
                model.save_checkpoint(args.output_dir / f"checkpoint-{step}", args.stage, args.merge_sizes)

    model.save_checkpoint(args.output_dir, args.stage, args.merge_sizes)
    elapsed = perf_counter() - started
    write_json(args.output_dir / "training_summary.json", {**settings, "elapsed_seconds": elapsed})
    print(f"saved={args.output_dir} | elapsed={elapsed:.1f}s")


if __name__ == "__main__":
    main()
