"""单卡 sourceqa 训练，冻结解码器，仅用答案和 EOS 的交叉熵训练 adapter 与 gate。"""

import argparse
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from benchmarks.io import write_json
from .modeling import LatentPressCompressor, load_decoder
from .source.latentpress.softtoken.prompting import SOFT_CONTEXT_MARKER, split_chat_prompt

TRAIN_FILE = Path("data/reproductions/latentpress/longbench_sourceqa_train_balanced.json")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-path", type=Path, required=True, help="本地解码器和 tokenizer 目录")
    parser.add_argument("--train-file", type=Path, default=TRAIN_FILE, help="sourceqa JSON，默认 %(default)s")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=8)
    parser.add_argument("--enc-layers", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--qa-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    answers = parser.add_mutually_exclusive_group()
    answers.add_argument("--no-abstain", action="store_true", default=True, help="要求简短回答（默认）")
    answers.add_argument("--abstain", dest="no_abstain", action="store_false", help="缺失时回答 NOT MENTIONED")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=0, help="中间 checkpoint 间隔，0 表示只保存最终权重")
    parser.add_argument("--max-samples", type=int, help="只使用展平后的前 N 个问答三元组")
    args = parser.parse_args(argv)
    for key in ("factor", "enc_layers", "max_len", "steps", "qa_accum", "logging_steps",
                "max_samples", "lr", "max_grad_norm"):
        value = getattr(args, key)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    if args.save_steps < 0:
        parser.error("--save-steps must be nonnegative")
    args.model_path = args.model_path.expanduser().resolve(strict=True)
    args.train_file = args.train_file.expanduser().resolve(strict=True)
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def load_qa_items(path, max_samples=None):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path} must contain a list of sourceqa passages")
    items = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("qas"), list):
            raise ValueError(f"{path}[{index}] requires a qas list")
        passage = row.get("passage")
        for qa in row["qas"]:
            if not isinstance(qa, dict):
                raise ValueError(f"{path}[{index}]: expected a QA object")
            triple = passage, qa.get("q"), qa.get("a")
            if not all(isinstance(text, str) and text.strip() for text in triple):
                raise ValueError(f"{path}[{index}]: passage, q and a must be nonempty strings")
            items.append(triple)
            if len(items) == max_samples:
                return items
    if not items:
        raise ValueError(f"{path} contains no sourceqa triples")
    return items


def answer_loss(compressor, tokenizer, passage, question, answer, max_len, no_abstain):
    decoder = compressor.decoder
    passage_ids = tokenizer(
        passage, truncation=True, max_length=max_len, return_tensors="pt",
    ).input_ids.to(decoder.device)
    instruction = "Give a short answer." if no_abstain else "If not present, reply: NOT MENTIONED."
    left, right = split_chat_prompt(
        tokenizer,
        f"{SOFT_CONTEXT_MARKER}\n\nAnswer the question using only the conversation above. "
        f"{instruction}\nQuestion: {question}",
    )
    left_ids = tokenizer.encode(left, add_special_tokens=False)
    right_ids = tokenizer.encode(right, add_special_tokens=False)
    answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    # 先分别分词，避免在模板、软槽和答案边界产生跨段 token。
    text = torch.tensor([left_ids + right_ids + answer_ids], device=decoder.device)
    embeddings = compressor.embed_tokens(text)
    slots = compressor.encode(passage_ids)
    prefix, suffix = embeddings.split([len(left_ids), len(right_ids) + len(answer_ids)], dim=1)
    inputs = torch.cat((prefix, slots, suffix), dim=1)
    size = len(answer_ids)
    logits = decoder(inputs_embeds=inputs, use_cache=False).logits
    return F.cross_entropy(logits[0, -size - 1:-1].float(), text[0, -size:])


def main(argv=None):
    args = parse_args(argv)
    started = perf_counter()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    items = load_qa_items(args.train_file, args.max_samples)
    print(f"LatentPress sourceqa | model={args.model_path} | device={device}")
    print(f"train={args.train_file} | triples={len(items)} | output={args.output_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("sourceqa requires a tokenizer EOS token")
    decoder = load_decoder(args.model_path, device)
    compressor = LatentPressCompressor(decoder, args.factor, args.enc_layers)
    trainable = [param for param in compressor.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    print(f"factor={args.factor} | enc_layers={args.enc_layers} | steps={args.steps} "
          f"| qa_accum={args.qa_accum} | trainable={sum(p.numel() for p in trainable)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "objective": "sourceqa",
        "model_path": str(args.model_path),
        "train_file": str(args.train_file),
        "num_samples": len(items),
        "max_len": args.max_len,
        "qa_accum": args.qa_accum,
        "lr": args.lr,
        "max_grad_norm": args.max_grad_norm,
        "seed": args.seed,
        "no_abstain": args.no_abstain,
    }
    ema = None
    skipped_steps = 0
    with (args.output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for _ in range(args.qa_accum):
                loss = answer_loss(
                    compressor, tokenizer, *rng.choice(items), args.max_len, args.no_abstain,
                ) / args.qa_accum
                loss_sum += loss.detach().item()
                if not math.isfinite(loss_sum):
                    break
                loss.backward()

            grad_norm = None
            if math.isfinite(loss_sum):
                norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm).item()
                if math.isfinite(norm):
                    grad_norm = norm
            skipped = grad_norm is None
            if skipped:
                skipped_steps += 1
                print(f"step={step} | skipped non-finite loss or gradient | skipped_steps={skipped_steps}")
            else:
                optimizer.step()
                ema = loss_sum if ema is None else 0.9 * ema + 0.1 * loss_sum

            peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
            record = {
                "step": step, "loss": loss_sum if math.isfinite(loss_sum) else None, "ema": ema,
                "grad_norm": grad_norm, "skipped": skipped, "peak_memory_mb": peak,
                "elapsed_seconds": perf_counter() - started,
            }
            metrics.write(json.dumps(record, allow_nan=False) + "\n")
            metrics.flush()
            if not skipped and (step == 1 or step % args.logging_steps == 0 or step == args.steps):
                print(f"step={step}/{args.steps} | loss={loss_sum:.4f} | ema={ema:.4f} "
                      f"| grad_norm={grad_norm:.4f} | peak={peak:.0f} MiB")
            if args.save_steps and step % args.save_steps == 0 and step < args.steps:
                compressor.save_checkpoint(args.output_dir / f"checkpoint-{step}", {**settings, "step": step})

    compressor.save_checkpoint(args.output_dir, {**settings, "step": args.steps})
    elapsed = perf_counter() - started
    write_json(args.output_dir / "training_summary.json", {
        **settings, "factor": args.factor, "enc_layers": args.enc_layers, "steps": args.steps,
        "optimizer_steps": args.steps - skipped_steps, "skipped_steps": skipped_steps,
        "ema": ema, "peak_memory_mb": peak, "elapsed_seconds": elapsed,
    })
    print(f"saved={args.output_dir} | skipped_steps={skipped_steps} | elapsed={elapsed:.1f}s")


if __name__ == "__main__":
    main()
