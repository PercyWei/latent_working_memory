"""单卡训练 COCOM，共用一套 LoRA 完成自编码、续写和问答微调。"""

import argparse
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch

from benchmarks.io import write_json
from latent_working_memory.prompts import QA_SYSTEM_PROMPT, QAInputBuilder, qa_input_format
from .modeling import COCOMModel, load_cocom_checkpoint, validate_window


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
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--logging-steps", type=int, default=100)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--ae-ratio", type=float, default=0.5, help="预训练选择自编码的概率")
    args = parser.parse_args(argv)
    if args.stage == "finetune" and args.init_checkpoint is None:
        parser.error("--stage finetune requires --init-checkpoint")
    for key in ("compr_rate", "enc_window", "lora_r", "steps", "grad_accum", "lr",
                "max_grad_norm", "logging_steps", "max_samples"):
        value = getattr(args, key)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    if args.save_steps < 0:
        parser.error("--save-steps must be nonnegative")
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


def load_examples(path, tokenizer, stage, max_samples=None):
    """预训练保留每篇正文，在每次抽取时选窗。微调按评估模板分别编码记忆前后两段。"""
    if stage == "finetune":
        parts = QAInputBuilder(tokenizer, qa_input_format(tokenizer), QA_SYSTEM_PROMPT).parts()
        prefix = tokenizer.encode(parts.prefix, add_special_tokens=False)
    examples = []
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{index}: expected a JSON object")
            if stage == "pretrain":
                text = row.get("text", row.get("input"))
            else:
                text = row.get("input", row.get("context", row.get("docs")))
                if isinstance(text, list) and all(isinstance(doc, str) for doc in text):
                    text = "\n\n".join(text)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{index}: expected nonempty text or context")
            context = tokenizer.encode(text, add_special_tokens=False)
            if not context:
                raise ValueError(f"{path}:{index}: no context tokens")
            if stage == "pretrain":
                examples.append(context)
            else:
                question = row.get("prompt", row.get("question", row.get("query")))
                answer = row.get("answer", row.get("mistral_label"))
                if isinstance(answer, list) and all(isinstance(a, str) for a in answer):
                    answer = next((a for a in answer if a.strip()), None)
                if not all(isinstance(s, str) and s.strip() for s in (question, answer)):
                    raise ValueError(f"{path}:{index}: expected a nonempty question and answer")
                suffix = tokenizer.encode("\n\n" + question + parts.suffix, add_special_tokens=False)
                target = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
                examples.append((context, prefix, suffix, target))
            if len(examples) == max_samples:
                break
    if not examples:
        raise ValueError(f"{path}: no training examples")
    return examples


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


def training_loss(model, context, prefix, suffix, target, enc_window):
    device = model.decoder.device
    slots = model.encode_windowed(torch.tensor([context], device=device), enc_window)
    text = torch.tensor([prefix + suffix + target], device=device)
    embeddings = model.decoder.get_input_embeddings()(text)
    inputs = torch.cat((embeddings[:, :len(prefix)], slots, embeddings[:, len(prefix):]), dim=1)
    if inputs.size(1) > model.decoder.config.max_position_embeddings:
        raise ValueError("memory, prompt and target exceed decoder max_position_embeddings")
    labels = text.new_full(inputs.shape[:2], -100)
    labels[:, -len(target):] = text[:, -len(target):]
    return model.decoder(inputs_embeds=inputs, labels=labels, use_cache=False).loss


@torch.autocast("cuda", enabled=False)
def main(argv=None):
    args = parse_args(argv)
    started = perf_counter()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"COCOM {args.stage} | model={args.model_path} | device={device}")
    print(f"train={args.train_file} | init={args.init_checkpoint} | output={args.output_dir}")
    if args.init_checkpoint:
        model = load_cocom_checkpoint(args.model_path, args.init_checkpoint, device, args.lora_dropout)
    else:
        model = COCOMModel(
            args.model_path, device, args.compr_rate, args.lora_r, args.lora_dropout, args.sep,
        )
    validate_window(args.enc_window, model.compr_rate)
    examples = load_examples(args.train_file, model.tokenizer, args.stage, args.max_samples)
    if args.stage == "pretrain" and args.ae_ratio < 1 and any(len(ids) < 2 for ids in examples):
        raise ValueError("LM continuation requires at least two tokens per training example")
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    print(f"samples={len(examples)} | steps={args.steps} | grad_accum={args.grad_accum} "
          f"| trainable={sum(p.numel() for p in trainable)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    remaining = []
    with (args.output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for _ in range(args.grad_accum):
                if not remaining:
                    remaining = examples.copy()
                    rng.shuffle(remaining)
                example = remaining.pop()
                if args.stage == "pretrain":
                    example = pretrain_example(
                        example, model.tokenizer, args.enc_window, args.ae_ratio, rng,
                    )
                loss = training_loss(model, *example, args.enc_window) / args.grad_accum
                loss.backward()
                loss_sum += loss.detach().item()
            norm = torch.nn.utils.clip_grad_norm_(
                trainable, args.max_grad_norm, error_if_nonfinite=True,
            ).item()
            optimizer.step()
            record = {"step": step, "loss": loss_sum, "grad_norm": norm,
                      "elapsed_seconds": perf_counter() - started}
            metrics.write(json.dumps(record, allow_nan=False) + "\n")
            metrics.flush()
            if step == 1 or step % args.logging_steps == 0 or step == args.steps:
                print(f"step={step}/{args.steps} | loss={loss_sum:.4f} | grad_norm={norm:.4f} "
                      f"| elapsed={record['elapsed_seconds']:.1f}s")
            if args.save_steps and step % args.save_steps == 0 and step < args.steps:
                model.save_checkpoint(args.output_dir / f"checkpoint-{step}")
    model.save_checkpoint(args.output_dir)
    elapsed = perf_counter() - started
    write_json(args.output_dir / "training_summary.json", {
        "model_path": str(args.model_path), "train_file": str(args.train_file),
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "stage": args.stage, "steps": args.steps, "grad_accum": args.grad_accum,
        "lr": args.lr, "weight_decay": args.weight_decay, "max_grad_norm": args.max_grad_norm,
        "seed": args.seed, "num_samples": len(examples), "lora_dropout": args.lora_dropout,
        "enc_window": args.enc_window, "compr_rate": model.compr_rate, "sep": model.sep,
        "ae_ratio": args.ae_ratio if args.stage == "pretrain" else None, "elapsed_seconds": elapsed,
    })
    print(f"saved={args.output_dir} | elapsed={elapsed:.1f}s")


if __name__ == "__main__":
    main()
