"""用原生 ICAE 和 FlashAttention 2 评估浅层正则训练后的适配器。"""

import argparse
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch

from benchmarks.io import write_json
from benchmarks.qa_extension import normalized
from benchmarks.vendor.musique import score_answer

from .. import add_longmemeval_pool_args, checkpoint_name, model_name, pool_path, validate_name
from ..exp1p_behavior_eval.benchmarks import BehaviorItem, PreparedItem, get_benchmark
from ..exp1p_behavior_eval.decode import greedy_decode
from ..exp5_antibias_projector.eval_bridge import (
    PHASE_DISTRACTORS,
    TrainedICAEBackend,
    _latest_checkpoint,
)
from ..results import RunOutput, generation_metrics
from ..runtime import backend_info
from . import EXPERIMENT_ARTIFACT_ROOT


def _load_backend(config: dict, checkpoint: Path, squad: bool) -> TrainedICAEBackend:
    """复用 exp5 的原生加载器，避免缺少训练权重时误评初始 ICAE。"""
    required = {"writer_adapter.safetensors"}
    if config["train_mode"] == "joint_unfreeze":
        required.add("reader_adapter.safetensors")
    if {p.name for p in checkpoint.glob("*_adapter.safetensors") if p.is_file()} != required:
        raise ValueError(f"{checkpoint}: expected adapter files {sorted(required)}")
    adapter = TrainedICAEBackend._load_adapter(config, checkpoint, config["mem_size"])
    # LongMemEval 按会话编码，SQuAD-Ext 沿用 exp9 的整篇分段方式。
    return TrainedICAEBackend(adapter, whole_document=squad)


def _decode(
    backend: TrainedICAEBackend, item: BehaviorItem, sample: PreparedItem, args: argparse.Namespace
) -> dict:
    """只在生成期间切换 Reader 适配器，直接从 Writer 输出读取 L0 槽模长。"""
    history = backend.encode(sample.texts, sample.order, sample.core, {})
    prefix, suffix, _ = backend.prepare(history, sample.question_prompt, args.max_new_tokens)
    soft_norm = history.slots.norm(dim=-1, dtype=torch.float32).mean().item()
    del history
    with backend.read_mode():
        result = greedy_decode(
            backend.decoder, prefix, suffix, backend.eos_id, args.max_new_tokens,
            backend.vocab_size, args.chunk_size,
        )
    answer = backend.tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
    row = {
        "question_id": item.question_id,
        "question_type": item.data["question_type"],
        "cohort": item.cohort,
        "hypothesis": answer,
        "reference": item.reference,
        "session_order": sample.order,
        "reader_tokens": len(prefix) + len(suffix),
        "token_ids": result.token_ids,
        "delta_eos": result.delta_eos,
        "l0_soft_norm": soft_norm,
        **sample.metadata,
        **generation_metrics(result.token_ids, result.stop_reason, answer, item.reference),
    }
    if args.benchmark == "squad_ext":
        references = item.data["references"]
        row["squad_f1"], row["squad_em"] = score_answer(answer, references)
        row["contains_answer"] = None
        if item.cohort == "answerable":
            text = f" {normalized(answer)} "
            row["contains_answer"] = any(
                f" {phrase} " in text for phrase in map(normalized, references) if phrase
            )
    return row


def _summary(rows: list[dict]) -> dict:
    """逐题等权统计，异常指首步 EOS 或耗尽预算复读，长度含实际生成的 EOS。"""
    return {
        "n": len(rows),
        "abn": fmean(r["first_eos"] or r["budget_repetition"] for r in rows),
        "first_eos": fmean(r["first_eos"] for r in rows),
        "rep": fmean(r["budget_repetition"] for r in rows),
        "toks": fmean(r["generated_tokens"] for r in rows),
        "l0_soft_norm": fmean(r["l0_soft_norm"] for r in rows),
    }


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def run(args: argparse.Namespace) -> Path:
    """独立加载最新 checkpoint，按 exp9 目录约定发布原生解码条件 B。"""
    started = perf_counter()
    run_dir = args.run_dir.expanduser().resolve()
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    checkpoint = _latest_checkpoint(run_dir)
    benchmark = get_benchmark(args.benchmark)
    args.benchmark_data = (args.benchmark_data or benchmark.default_data_dir).expanduser().resolve()
    squad = args.benchmark == "squad_ext"
    name = validate_name(config["run_name"])
    settings = {
        "benchmark": args.benchmark,
        "method": "icae",
        "model": model_name(config["model_path"]),
        "model_path": config["model_path"],
        "checkpoint": checkpoint_name("icae", config["checkpoint"]),
        "adapter_checkpoint": str(checkpoint),
        "compression": f"cr{config['compression_rate']}",
        "train_mode": config["train_mode"],
        "reg_mode": config["reg_mode"],
        "system_prompt": config["system_prompt"],
        "benchmark_data": str(args.benchmark_data),
        "position": args.position,
        "include_guards": args.include_guards,
        "max_new_tokens": args.max_new_tokens,
        "chunk_size": args.chunk_size,
    }
    if squad:
        label = f"t{args.target_tokens // 1000}k" if args.target_tokens else "t0"
        settings.update(source=label, target_tokens=args.target_tokens, distractors="all")
    else:
        label = f"{args.source}_{args.phase}"
        settings.update(
            source=args.source, phase=args.phase, distractors=PHASE_DISTRACTORS[args.phase],
            alignment=str(args.alignment.expanduser().resolve()), pool=args.pool,
            pool_path=str(pool_path(args.pools_dir, args.pool).resolve()),
        )
    items, pool = benchmark.plan_items(args, settings)
    if not items:
        raise ValueError("no questions selected")
    load = benchmark.build_loader({"args": vars(args), "items": items})
    backend = _load_backend(config, checkpoint, squad)
    condition = {**settings, **pool, "condition": "B"}
    plan = {
        **condition, **backend_info(backend), "autocast": False,
        "question_ids": [item.question_id for item in items], "conditions": {"B": condition},
    }
    directory = (
        args.output_root.expanduser() / "eval" / name / checkpoint.name
        / args.benchmark / pool["pool"] / label
    )
    output = RunOutput(directory, plan)
    print(f"{args.benchmark} | {len(items)} 题 | {checkpoint} | {directory}", flush=True)
    rows = []
    for index, item in enumerate(items, 1):
        row = _decode(backend, item, load(item, settings["distractors"]), args)
        output.record("B", condition, row)
        rows.append(row)
        print(f"[{index}/{len(items)}] {item.question_id} | {perf_counter() - started:.1f}s",
              flush=True)
    output.finish()
    summary = _summary(rows)
    for cohort in ("answerable", "guard"):
        if group := [r for r in rows if r["cohort"] == cohort]:
            summary[cohort] = _summary(group)
    write_json(directory / "xray_summary.json", summary)
    return directory


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("longmemeval", "squad_ext"), default="longmemeval")
    parser.add_argument("--benchmark-data", type=Path)
    parser.add_argument("--phase", choices=PHASE_DISTRACTORS)
    parser.add_argument("--source", choices=("s", "oracle"), default="s")
    add_longmemeval_pool_args(parser)
    parser.set_defaults(pool="common-a120-g30", position="chronological")
    parser.add_argument("--include-guards", action="store_true")
    parser.add_argument("--target-tokens", type=int, choices=(0, 16000, 32000, 64000, 100000))
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    args = parser.parse_args(argv)
    if args.benchmark == "longmemeval":
        if args.phase is None or args.target_tokens is not None:
            parser.error("LongMemEval requires --phase d0|dall and does not use --target-tokens")
    else:
        if args.phase is not None:
            parser.error("--phase only applies to LongMemEval")
        if args.target_tokens is None:
            args.target_tokens = 100000
        if args.target_tokens == 0 and args.include_guards:
            parser.error("SQuAD-Ext guards require a nonzero token budget")
    args.max_guards = None if args.include_guards else 0
    if min(args.chunk_size, args.max_new_tokens) < 1:
        parser.error("--chunk-size and --max-new-tokens must be positive")
    return args


def main(argv=None) -> Path:
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
