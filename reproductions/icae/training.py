"""使用官方 ICAE v2 模型和 Trainer 进行预训练或指令微调。"""

import argparse
import json
import os
from functools import partial
from pathlib import Path

import torch
from datasets import IterableDataset, load_dataset
from transformers import set_seed

from latent_working_memory.prompts import qa_input_format
from reproductions.icae.collator import ICAECollator
from reproductions.icae.source.icae.code.icae_v2.modeling_icae_multi_span import (
    ModelArguments,
    TrainingArguments,
    adapter_config,
)
from reproductions.icae.source.icae.code.icae_v2.training_utils import (
    ICAEForTraining,
    ICAETrainingInputs,
    train_model,
)
from reproductions.icae.tracking import TrainingMetrics


def parse_args(stage, argv):
    parser = argparse.ArgumentParser(description=f"ICAE v2 {stage}", allow_abbrev=False)
    parser.add_argument("--model-path", type=Path, required=True, help="本地基座与 tokenizer 目录")
    parser.add_argument("--train-file", type=Path, required=True, help="本地训练集 JSON/JSONL")
    parser.add_argument("--validation-file", type=Path, help="本地验证集 JSON/JSONL")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fixed-mem-size", type=int, default=128)
    parser.add_argument("--mean-compression-rate", type=int, default=4)
    parser.add_argument("--model-max-length", type=int, default=5120, help="Writer 正文 token 上限")
    parser.add_argument("--num-train-epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=200000 if stage == "pretrained" else 30000)
    parser.add_argument(
        "--learning-rate", type=float, default=1e-4 if stage == "pretrained" else 5e-5
    )
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--max-grad-norm", type=float, default=2.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, help="默认按全局 batch 256 计算")
    parser.add_argument("--optim", choices=["adamw_torch", "adamw_torch_fused"])
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--writer-gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--streaming", action="store_true", help="流式读取本地训练 JSONL")
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument(
        "--eval-steps", type=int, default=0, help="周期验证间隔，0 表示仅在结束时验证"
    )
    parser.add_argument(
        "--swanlab-mode", choices=["disabled", "offline", "online"], default="online"
    )
    parser.add_argument("--swanlab-project", default="icae-reproduction")
    parser.add_argument("--swanlab-group", default=f"icae_{stage}")
    parser.add_argument("--swanlab-tag", action="append", default=[])
    parser.add_argument("--swanlab-run-id")
    parser.add_argument("--seed", type=int, default=42)
    if stage == "pretrained":
        parser.add_argument("--lm-ratio", type=float, default=0.0, help="尝试后文续写的概率")
    else:
        parser.add_argument("--checkpoint", type=Path, required=True, help="预训练 ICAE 权重文件")
    args = parser.parse_args(argv)
    args.world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if min(args.world_size, args.per_device_train_batch_size, args.per_device_eval_batch_size) < 1:
        parser.error("WORLD_SIZE 与每卡训练、验证 batch size 均须为正整数")
    batch = args.world_size * args.per_device_train_batch_size
    if args.gradient_accumulation_steps is None:
        if 256 % batch:
            parser.error(
                f"默认全局 batch 256 无法被 WORLD_SIZE × per_device_train_batch_size "
                f"({args.world_size} × {args.per_device_train_batch_size} = {batch}) 整除，"
                "请调整每卡 batch 或显式指定 --gradient-accumulation-steps"
            )
        args.gradient_accumulation_steps = 256 // batch
    args.global_batch_size = batch * args.gradient_accumulation_steps
    if args.fixed_mem_size <= 0 or args.fixed_mem_size & (args.fixed_mem_size - 1):
        parser.error("--fixed-mem-size 须为正整数且是 2 的幂")
    if (
        min(
            args.model_max_length,
            args.mean_compression_rate,
            args.gradient_accumulation_steps,
            args.save_steps,
            args.logging_steps,
        )
        < 1
    ):
        parser.error("正文长度、压缩率、梯度累积、保存和日志间隔均须为正")
    if (
        args.learning_rate <= 0
        or args.num_train_epochs <= 0
        or args.max_steps < -1
        or args.max_steps == 0
    ):
        parser.error("学习率和轮数须为正，--max-steps 须为正数或 -1")
    if min(args.eval_steps, args.warmup_steps, args.max_grad_norm, args.dataloader_num_workers) < 0:
        parser.error("验证间隔、预热步数、梯度裁剪和数据加载进程数均须非负")
    if args.streaming and args.max_steps < 1:
        parser.error("--streaming 须设置正数 --max-steps")
    if args.swanlab_mode != "disabled" and not (
        (args.swanlab_project or "").strip() and (args.swanlab_group or "").strip()
    ):
        parser.error("启用 SwanLab 时 --swanlab-project 和 --swanlab-group 均不能为空")
    if stage == "pretrained" and not 0 <= args.lm_ratio <= 1:
        parser.error("--lm-ratio 须在 [0, 1] 范围内")
    return args


def repeat_jsonl(path):
    while True:
        has_rows = False
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if line.isspace():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{number}: {error.msg}") from error
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number}: expected a JSON object")
                has_rows = True
                yield row
        if not has_rows:
            raise ValueError(f"{path} contains no JSONL samples")


def read_split(path, columns, streaming=False):
    if streaming:
        # 3.6.0 的 IterableDataset.repeat() 缺少 Accelerate 分片所需的 num_shards。
        dataset = IterableDataset.from_generator(repeat_jsonl, gen_kwargs={"path": path})
        keys = next(iter(dataset)).keys()
    else:
        dataset = load_dataset("json", data_files=str(path), split="train")
        keys = dataset.column_names if len(dataset) else ()
    if not columns.issubset(keys):
        raise ValueError(f"{path} requires nonempty data with columns {sorted(columns)}")
    return dataset


def run_training(stage, argv=None):
    args = parse_args(stage, argv)
    base = args.model_path.expanduser().resolve(strict=True)
    train_file = args.train_file.expanduser().resolve(strict=True)
    validation = (
        args.validation_file.expanduser().resolve(strict=True) if args.validation_file else None
    )
    checkpoint = (
        str(args.checkpoint.expanduser().resolve(strict=True)) if stage == "finetuned" else ""
    )
    cuda = torch.cuda.is_available()
    periodic_eval = validation is not None and args.eval_steps > 0
    training_args = TrainingArguments(
        output_dir=str(args.output_dir.expanduser().resolve()),
        restore_from=checkpoint,
        fixed_mem_size=args.fixed_mem_size,
        mean_compression_rate=args.mean_compression_rate,
        lm_ratio=getattr(args, "lm_ratio", 0.0),
        model_max_length=args.model_max_length,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        save_steps=args.save_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        logging_steps=args.logging_steps,
        eval_strategy="steps" if periodic_eval else "no",
        eval_steps=args.eval_steps if periodic_eval else None,
        optim=args.optim or ("adamw_torch_fused" if cuda else "adamw_torch"),
        tf32=cuda and torch.cuda.get_device_capability()[0] >= 8,
        writer_gradient_checkpointing=args.writer_gradient_checkpointing,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=args.pin_memory and cuda,
        accelerator_config={"dispatch_batches": False},
        average_tokens_across_devices=False,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        prediction_loss_only=True,
        bf16=True,
        report_to=[],
    )
    if training_args.n_gpu > 1:
        raise ValueError("多卡微批训练需要每卡一个 DDP 进程，请使用 ICAE 训练脚本或 torchrun")
    columns = {"text"} if stage == "pretrained" else {"input", "prompt", "answer"}
    train = read_split(train_file, columns, args.streaming)
    dev = read_split(validation, columns) if validation else None

    set_seed(args.seed)
    lora = adapter_config()
    model = ICAEForTraining(
        ModelArguments(model_name_or_path=str(base), lora_r=lora.r, train=True),
        training_args,
        lora,
        mean_resizing=False,
    )
    qa_input_format(model.tokenizer)
    inputs = ICAETrainingInputs(model, stage)
    if stage == "pretrained":
        train_transform = partial(inputs.pretrain, lm_ratio=training_args.lm_ratio)
        dev_transform = partial(inputs.pretrain, validation=True)
    else:
        train_transform = dev_transform = inputs.finetune
    if args.streaming:
        # 无限流由 max_steps 截止，短文件也能跨文件末尾凑齐梯度累积窗口。
        train = train.shuffle(seed=args.seed, buffer_size=1000)
        train = train.map(
            train_transform,
            batched=True,
            batch_size=args.per_device_train_batch_size,
            remove_columns=sorted(columns),
        )
    else:
        train = train.with_transform(train_transform)
    if dev is not None:
        dev = dev.with_transform(dev_transform)
    config = {
        **{
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "stage": stage,
        "model_path": str(base),
        "train_file": str(train_file),
        "validation_file": str(validation) if validation else None,
        "output_dir": training_args.output_dir,
        "lm_ratio": training_args.lm_ratio,
        "min_tokens_for_lm": training_args.min_tokens_for_lm,
        "leave_tokens_for_lm": training_args.leave_tokens_for_lm,
        "add_special_token_for_lm": training_args.add_special_token_for_lm,
        "lora_r": lora.r,
        "lora_alpha": lora.lora_alpha,
        "lora_dropout": lora.lora_dropout,
        "optim": training_args.optim.value,
        "lr_scheduler_type": training_args.lr_scheduler_type.value,
        "weight_decay": training_args.weight_decay,
        "adam_beta1": training_args.adam_beta1,
        "adam_beta2": training_args.adam_beta2,
        "adam_epsilon": training_args.adam_epsilon,
        "bf16": training_args.bf16,
        "tf32": training_args.tf32,
        "pin_memory": training_args.dataloader_pin_memory,
    }
    train_model(
        model, train, dev, training_args, ICAECollator(model.pad_token_id), TrainingMetrics(config)
    )
