"""单卡 LatentPress 训练，冻结解码器，用问答监督或重构与前向 KL 蒸馏训练 adapter 和 gate。"""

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
from reproductions.tracking import (
    add_swanlab_args, default_swanlab_run_name, format_train_metrics, step_peak_memory_gib,
    swanlab_run, validate_swanlab_credentials,
)
from .modeling import LatentPressCompressor, load_decoder
from .source.latentpress.softtoken.prompting import SOFT_CONTEXT_MARKER, split_chat_prompt

TRAIN_FILE = Path("data/reproductions/latentpress/longbench_sourceqa_train_balanced.json")
ULTRACHAT_TRAIN_FILE = Path("data/reproductions/latentpress/ultrachat_train.json")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-path", type=Path, required=True, help="本地解码器和 tokenizer 目录")
    parser.add_argument("--objective", choices=("sourceqa", "uniform_fkl"), default="sourceqa")
    parser.add_argument("--train-file", type=Path, help="训练 JSON，默认按目标选择 sourceqa 或 UltraChat")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=8)
    parser.add_argument("--enc-layers", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--qa-accum", type=int, default=8)
    parser.add_argument("--n-chunks", type=int, default=400, help="uniform_fkl 训练块数上限")
    parser.add_argument("--batch-size", type=int, default=1, help="uniform_fkl 每批块数")
    parser.add_argument("--grad-accum", type=int, default=1, help="uniform_fkl 每步累积批数")
    parser.add_argument("--fkl-weight", type=float, default=1.0, help="前向 KL 权重，0 表示仅重构")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    answers = parser.add_mutually_exclusive_group()
    answers.add_argument("--no-abstain", action="store_true", default=True, help="要求简短回答（默认）")
    answers.add_argument("--abstain", dest="no_abstain", action="store_false", help="缺失时回答 NOT MENTIONED")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=0, help="中间 checkpoint 间隔，0 表示只保存最终权重")
    parser.add_argument("--max-samples", type=int, help="取展平后的前 N 条问答或分块前的前 N 条对话")
    add_swanlab_args(parser, "latentpress")
    args = parser.parse_args(argv)
    for key in ("factor", "enc_layers", "max_len", "steps", "qa_accum", "logging_steps",
                "n_chunks", "batch_size", "grad_accum", "max_samples", "lr", "max_grad_norm"):
        value = getattr(args, key)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    if args.fkl_weight < 0 or not math.isfinite(args.fkl_weight):
        parser.error("--fkl-weight must be nonnegative and finite")
    if args.save_steps < 0:
        parser.error("--save-steps must be nonnegative")
    if args.train_file is None:
        args.train_file = TRAIN_FILE if args.objective == "sourceqa" else ULTRACHAT_TRAIN_FILE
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


def load_ultrachat_chunks(path, tokenizer, max_len, n_chunks, max_samples=None):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path} must contain a list of UltraChat conversations")
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0
    chunks, masks = [], []
    for index, row in enumerate(rows[:max_samples]):
        if not isinstance(row, dict):
            raise ValueError(f"{path}[{index}]: expected a conversation object")
        turns = row.get("turns") or row.get("messages") or []
        if not isinstance(turns, list) or not all(isinstance(t, dict) for t in turns):
            raise ValueError(f"{path}[{index}]: turns or messages must be a list of objects")
        conv_text = "\n".join(f"{t.get('role', 'user')}: {t.get('content', '')}" for t in turns)
        ids = tokenizer(conv_text, return_tensors="pt")["input_ids"][0]
        if len(ids) == 0:
            continue
        if len(ids) <= max_len:
            padding = (0, max_len - len(ids))
            chunks.append(F.pad(ids, padding, value=pad_id))
            masks.append(F.pad(torch.ones_like(ids), padding))
        else:
            # 长对话只保留完整的非重叠块，舍弃不足一块的尾部。
            for i in range(0, len(ids) - max_len + 1, max_len):
                chunks.append(ids[i:i + max_len])
                masks.append(torch.ones(max_len, dtype=torch.long))
                if len(chunks) >= n_chunks:
                    return chunks, masks
        if len(chunks) >= n_chunks:
            break
    if not chunks:
        raise ValueError(f"{path} contains no UltraChat chunks")
    return chunks, masks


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


def uniform_fkl_loss(compressor, batch, mask, fkl_weight):
    soft = compressor.encode(batch, mask)
    batch_size, num_slots, _ = soft.shape
    inp = torch.cat([soft, compressor.embed_tokens(batch)], dim=1)
    slot_mask = torch.ones((batch_size, num_slots), device=batch.device, dtype=mask.dtype)
    attn_mask = torch.cat([slot_mask, mask], dim=1)
    logits = compressor.decoder(
        inputs_embeds=inp, attention_mask=attn_mask, use_cache=False,
    ).logits[:, num_slots:, :]

    tgt = batch[:, 1:].clone()
    tgt[mask[:, 1:] == 0] = -100
    recon = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), ignore_index=-100,
    )
    if fkl_weight > 0:
        with torch.no_grad():
            full = compressor.decoder(input_ids=batch, attention_mask=mask, use_cache=False).logits
        p_full = F.log_softmax(full[:, :-1].float(), dim=-1)
        p_comp = F.log_softmax(logits[:, :-1].float(), dim=-1)
        kl = F.kl_div(p_comp, p_full, log_target=True, reduction="none").sum(-1)
        valid = mask[:, 1:].float()
        fkl = (kl * valid).sum() / valid.sum().clamp(min=1.0)
        loss = recon + fkl_weight * fkl
    else:
        fkl = recon.new_zeros(())
        loss = recon
    return loss, recon, fkl


@torch.autocast("cuda", enabled=False)
def main(argv=None):
    args = parse_args(argv)
    validate_swanlab_credentials(args.swanlab_mode)
    started = perf_counter()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"LatentPress {args.objective} | model={args.model_path} | device={device}")
    print(f"train={args.train_file} | output={args.output_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    sourceqa = args.objective == "sourceqa"
    if sourceqa:
        if tokenizer.eos_token_id is None:
            raise ValueError("sourceqa requires a tokenizer EOS token")
        items = load_qa_items(args.train_file, args.max_samples)
        accum = args.qa_accum
        objective_settings = {"qa_accum": args.qa_accum, "no_abstain": args.no_abstain}
        print(f"triples={len(items)} | qa_accum={accum}")
    else:
        items, masks = load_ultrachat_chunks(
            args.train_file, tokenizer, args.max_len, args.n_chunks, args.max_samples,
        )
        accum = args.grad_accum
        objective_settings = {
            "n_chunks": args.n_chunks, "batch_size": args.batch_size,
            "grad_accum": args.grad_accum, "fkl_weight": args.fkl_weight,
        }
        print(f"chunks={len(items)} | batch_size={args.batch_size} | grad_accum={accum} "
              f"| fkl_weight={args.fkl_weight}")
    decoder = load_decoder(args.model_path, device)
    compressor = LatentPressCompressor(decoder, args.factor, args.enc_layers)
    trainable = [param for param in compressor.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "objective": args.objective,
        "model_path": str(args.model_path),
        "train_file": str(args.train_file),
        "num_samples": len(items),
        "max_len": args.max_len,
        **objective_settings,
        "lr": args.lr,
        "max_grad_norm": args.max_grad_norm,
        "seed": args.seed,
    }
    swanlab_config = {
        **settings, "factor": args.factor, "enc_layers": args.enc_layers, "steps": args.steps,
        "trainable_parameters": sum(p.numel() for p in trainable),
    }
    print(f"factor={args.factor} | enc_layers={args.enc_layers} | steps={args.steps} "
          f"| trainable={swanlab_config['trainable_parameters']}")
    ema = None
    skipped_steps = 0
    max_peak_mb = 0.0
    with (
        swanlab_run(
            args.output_dir, mode=args.swanlab_mode, project=args.swanlab_project,
            run_name=args.swanlab_run_name or default_swanlab_run_name(args.output_dir),
            group=args.swanlab_group or f"latentpress_{args.objective}",
            tags=("scope:reproduction", "method:latentpress", f"stage:{args.objective}", *args.swanlab_tags),
            config=swanlab_config, device=device, resume=False,
        ) as log_swanlab,
        (args.output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics,
    ):
        for step in range(1, args.steps + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            step_started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            recon_sum = fkl_sum = 0.0
            for _ in range(accum):
                if sourceqa:
                    loss = answer_loss(
                        compressor, tokenizer, *rng.choice(items), args.max_len, args.no_abstain,
                    )
                else:
                    idxs = [rng.randrange(len(items)) for _ in range(args.batch_size)]
                    batch = torch.stack([items[i] for i in idxs]).to(device)
                    mask = torch.stack([masks[i] for i in idxs]).to(device)
                    loss, recon, fkl = uniform_fkl_loss(compressor, batch, mask, args.fkl_weight)
                    recon_sum += recon.item() / accum
                    fkl_sum += fkl.item() / accum
                loss = loss / accum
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

            peak_memory_gib = step_peak_memory_gib(device, 1)
            peak = peak_memory_gib * 1024 if peak_memory_gib is not None else 0
            max_peak_mb = max(max_peak_mb, peak)
            now = perf_counter()
            record = {
                "step": step, "loss": loss_sum if math.isfinite(loss_sum) else None, "ema": ema,
                "grad_norm": grad_norm, "skipped": skipped, "peak_memory_mb": peak,
                "lr": args.lr, "elapsed_seconds": now - started, "step_seconds": now - step_started,
            }
            if peak_memory_gib is not None:
                record["peak_memory_gib"] = peak_memory_gib
            if not sourceqa:
                record["recon_loss"] = recon_sum if math.isfinite(recon_sum) else None
                record["fkl_loss"] = fkl_sum if math.isfinite(fkl_sum) else None
            metrics.write(json.dumps(record, allow_nan=False) + "\n")
            metrics.flush()
            log_swanlab(step, format_train_metrics(record))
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
        "ema": ema, "peak_memory_mb": max_peak_mb, "elapsed_seconds": elapsed,
    })
    print(f"saved={args.output_dir} | skipped_steps={skipped_steps} | elapsed={elapsed:.1f}s")


if __name__ == "__main__":
    main()
