"""三步实验的输入、对照与逐题解码调度。"""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import torch

from benchmarks.data import load_samples, locomo_history, locomo_question_prompt
from benchmarks.locomo.engine import conversations
from benchmarks.longmemeval.data import format_history, format_question, load_longmemeval
from benchmarks.scoring import score_sample

from . import EXPERIMENT_ARTIFACT_ROOT
from .. import checkpoint_name, model_name
from ..backends import load_backend
from ..build_subset import DEFAULT_SUBSET, SINGLE_SESSION_TYPES, assemble_sessions
from ..probe import decode, prefill
from ..results import RunOutput, generation_metrics
from ..soft_inputs import compare_evidence, isolate_evidence


def common_parser(description, step, levels):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.set_defaults(
        step=step,
        benchmark="longmemeval",
        gamma=[0.0],
        m0=None,
        demean_soft_values=False,
        unclamped_ratio=False,
    )
    parser.add_argument("--method", required=True, choices=["icae", "sdcc"])
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--benchmark-data", type=Path, help="所选 benchmark 的数据目录")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SUBSET)
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    parser.add_argument("--ratio", type=float, help="SDCC 固定保留比例，默认 scale=0 动态预测")
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=["0", "2", "4", "8", "16", "32", "all"],
        default=levels,
        help="LongMemEval 的干扰会话数",
    )
    parser.add_argument(
        "--position", choices=["chronological", "front", "middle", "back"], default="chronological"
    )
    parser.add_argument(
        "--source", choices=["oracle", "s"], default="s", help="主扫描的核心会话与提问日期的数据来源"
    )
    parser.add_argument("--max-new-tokens", type=int, help="LongMemEval 默认 128，LoCoMo 默认 50")
    parser.add_argument("--start-layer", type=int, default=8, help="从零编号的首个校准及汇总层")
    return parser


def _run_settings(args):
    if (
        any(not math.isfinite(g) or g < 0 for g in args.gamma)
        or len(set(args.gamma)) != len(args.gamma)
        or len(set(args.levels)) != len(args.levels)
    ):
        raise ValueError("gamma must be finite and nonnegative; scan values must be distinct")
    if args.start_layer < 0 or (args.m0 is not None and args.m0 < 1):
        raise ValueError("start_layer must be nonnegative and m0 positive")
    if args.ratio is not None and (args.method != "sdcc" or not 0 < args.ratio <= 1):
        raise ValueError("ratio must be a positive SDCC retention fraction at most one")
    budget = args.max_new_tokens
    if budget is None:
        budget = 50 if args.benchmark == "locomo" else 128
    if budget < 1:
        raise ValueError("max_new_tokens must be positive")
    compression = "cr4" if args.method == "icae" else "dynamic"
    if args.ratio is not None:
        compression = f"ratio{args.ratio:g}"
    return {
        "benchmark": args.benchmark,
        "method": args.method,
        "checkpoint": checkpoint_name(args.method, args.checkpoint),
        "model": model_name(args.model_path),
        "step": args.step,
        "compression": compression,
        "ratio": args.ratio,
        "start_layer": args.start_layer,
        "clamp_ratio": not args.unclamped_ratio,
        "demean": args.demean_soft_values,
        "max_new_tokens": budget,
        "m0_setting": args.m0,
    }


def _output(args, settings, data_dir, ids):
    run = args.output_root / f"step{args.step}" / args.benchmark / args.method
    name = settings["compression"]
    if args.benchmark == "longmemeval":
        name += f"_{args.position}_{args.source}"
    if args.step == 3:
        name += "_demean" if args.demean_soft_values else "_calibration"
    plan = {
        **settings,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "data_dir": str(data_dir.resolve()),
        "question_ids": ids,
        "dtype": "bfloat16",
        "prefix_attention": "flash_attention_2",
        "autocast": False,
    }
    return RunOutput(run / settings["checkpoint"] / name, plan)


def _generate(backend, prepared, cache, condition, m0, reference):
    prefix, suffix, regions = prepared
    result = decode(
        backend.decoder,
        prefix,
        suffix,
        regions,
        backend.eos_id,
        condition["max_new_tokens"],
        vocab_size=backend.vocab_size,
        gamma=condition["gamma"],
        m0=m0,
        start_layer=condition["start_layer"],
        clamp_ratio=condition["clamp_ratio"],
        demean_soft_values=condition["demean"],
        collect_metrics=condition["step"] >= 2,
        text_control=condition["variant"] == "text",
        prefix_cache=cache,
    )
    answer = backend.tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
    window = backend.decoder.config.max_position_embeddings
    reader_tokens = len(prefix) + len(suffix)
    row = {
        "hypothesis": answer,
        **generation_metrics(result.token_ids, result.stop_reason, answer, reference),
        "delta_eos": result.delta_eos,
        "regions": regions,
        "reader_tokens": reader_tokens,
        "reader_window": window,
        "budget_exceeds_window": reader_tokens + condition["max_new_tokens"] > window,
        "m0": m0,
        "layers": result.layers,
    }
    if condition["step"] == 2:
        row["hidden_state"] = result.hidden_state.tolist()
    return row


def _long_condition(args, backend, output, settings, sample, item, order, distractors, source,
                    baseline_history, history):
    modes = ["full"]
    if args.step == 1 and args.ratio is not None and distractors != 0:
        modes.append("slice")
    if args.step == 2 and distractors != 0:
        modes.append("text")
    m0 = args.m0 or (128 if args.method == "icae" else len(baseline_history.slots))
    for mode in modes:
        view = isolate_evidence(history) if mode == "slice" else history
        fidelity = compare_evidence(history, baseline_history) if mode == "slice" else None
        prepared = backend.prepare(
            view, format_question(item), settings["max_new_tokens"], control=mode == "text"
        )
        with backend.read_mode():
            cache = prefill(backend.decoder, prepared[0])
            for gamma in args.gamma:
                condition = {
                    **settings,
                    "distractors": distractors,
                    "source": source,
                    "position": args.position,
                    "variant": mode,
                    "gamma": gamma,
                }
                row = _generate(backend, prepared, cache, condition, m0, sample.answer)
                row.update(
                    question_id=sample.id,
                    reference=sample.answer,
                    metadata={"question_type": sample.question_type, "question": item.question,
                              "question_date": item.question_date},
                    session_order=order,
                    context=view.metadata,
                )
                if fidelity is not None:
                    row["slice_fidelity"] = fidelity
                name = f"{source}_d{distractors}_{mode}_g{gamma:g}"
                output.record(name, condition, row)
        del cache


@torch.inference_mode()
def run_longmemeval(args):
    settings = _run_settings(args)
    data = args.benchmark_data or Path("data/benchmarks/longmemeval")
    subset = json.loads(args.manifest.read_text(encoding="utf-8"))
    checkpoint = settings["checkpoint"]
    pools = subset["answerable"]
    if checkpoint not in pools:
        raise ValueError(
            f"{args.manifest}: no answerable pool for checkpoint {checkpoint!r}. "
            f"Available checkpoints: {sorted(pools)}"
        )
    ids = list(pools[checkpoint])
    if args.step != 2:
        ids += subset["guards"]
    oracle, full = (
        {s.id: s for s in load_longmemeval(split, data)}
        for split in ("longmemeval_oracle", "longmemeval_s_cleaned")
    )
    if args.position != "chronological":
        ids = [
            qid
            for qid in ids
            if "_abs" not in qid
            and oracle[qid].question_type in SINGLE_SESSION_TYPES
            and len(subset["questions"][qid]["core"]) == 1
        ]
    if not ids:
        raise ValueError("no questions match this position condition")
    levels = [level if level == "all" else int(level) for level in args.levels]
    source_levels = [(args.source, levels)]
    if args.source == "s" and 0 in levels and args.position == "chronological":
        source_levels.insert(0, ("oracle", [0]))
    elif args.source == "oracle" and "all" in levels and args.position == "chronological":
        source_levels.append(("s", ["all"]))
    output = _output(args, settings, data, ids)
    backend = load_backend(args.method, args.model_path, args.checkpoint)
    with torch.autocast("cuda", enabled=False):
        for n, qid in enumerate(ids, 1):
            entry = subset["questions"][qid]
            blocks = {}

            def assemble(distractors, source):
                item, order = assemble_sessions(
                    oracle[qid], full[qid], entry, distractors, args.position, source
                )
                texts = {
                    idx: format_history(replace(item, sessions=(session,)))
                    for idx, session in zip(order, item.sessions, strict=True)
                }
                history = backend.encode(texts, order, set(entry["core"]), blocks, args.ratio)
                return item, order, history

            previous_source = None
            for source, distractor_counts in source_levels:
                sample = oracle[qid] if source == "oracle" else full[qid]
                if previous_source is not None and source != previous_source:
                    # 干扰会话均来自 S，切换数据来源时仅重算核心会话块。
                    for index in entry["core"]:
                        blocks.pop(index, None)
                previous_source = source
                # M0 和切片保真度采用同一数据来源、同倍率的零干扰基线。
                baseline = assemble(0, source)
                for distractors in distractor_counts:
                    item, order, history = (
                        baseline if distractors == 0 else assemble(distractors, source)
                    )
                    _long_condition(args, backend, output, settings, sample, item, order,
                                    distractors, source, baseline[2], history)
                    if distractors != 0:
                        del history
                del baseline
            blocks.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"{n}/{len(ids)} | {qid}", flush=True)
    output.finish()


@torch.inference_mode()
def run_locomo(args):
    settings = _run_settings(args)
    if args.position != "chronological" or args.levels != ["all"]:
        raise ValueError("LoCoMo uses its complete conversation and original chronology")
    data = args.benchmark_data or Path("data/benchmarks/locomo")
    samples = load_samples("locomo", data)
    output = _output(args, settings, data, [s.id for s in samples])
    backend = load_backend(args.method, args.model_path, args.checkpoint)
    m0 = args.m0 or (128 if args.method == "icae" else 256)
    with torch.autocast("cuda", enabled=False):
        for group in conversations(samples):
            history = backend.encode({0: locomo_history(group[0])}, [0], set(), {}, args.ratio)
            cache = None
            with backend.read_mode():
                for sample in group:
                    meta = sample.metadata
                    question = locomo_question_prompt(meta["question"], meta["category"])
                    prepared = backend.prepare(history, question, settings["max_new_tokens"])
                    if cache is None:
                        cache = prefill(backend.decoder, prepared[0])
                    for gamma in args.gamma:
                        condition = {
                            **settings,
                            "gamma": gamma,
                            "variant": "full",
                            "position": "chronological",
                            "source": "locomo",
                            "distractors": "all",
                        }
                        row = _generate(
                            backend, prepared, cache, condition, m0, sample.references[0]
                        )
                        row.update(
                            question_id=sample.id,
                            reference=sample.references[0],
                            metadata=meta,
                            context=history.metadata,
                            score=score_sample("locomo", sample, row["hypothesis"]),
                        )
                        output.record(f"locomo_dall_full_g{gamma:g}", condition, row)
            del cache
            print(f"{group[0].metadata['conversation_id']} | {len(group)} QA", flush=True)
    output.finish()
