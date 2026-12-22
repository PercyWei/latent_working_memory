"""拟合跨折静态基并运行 LongMemEval 在线因果干预。"""

import argparse
from dataclasses import asdict, replace
from hashlib import file_digest
from itertools import product
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.longmemeval.data import load_longmemeval

from .. import (
    add_longmemeval_pool_args,
    checkpoint_name,
    load_question_pool,
    longmemeval_run_dir,
    model_name,
    pool_path,
    validate_name,
)
from ..backends import load_backend
from ..build_subset import assemble_sessions
from ..results import generation_metrics
from . import EXPERIMENT_ARTIFACT_ROOT
from .basis import (
    basis_for_question,
    basis_metadata,
    basis_split,
    fit_basis,
    load_basis,
    prepare_question,
    save_basis,
    validate_basis_bundle,
)
from .interventions import PRESETS, default_groups
from .probe import decode_with_diagnostics


PHASE_DISTRACTORS = {"basis": (), "d0": (0,), "dall": ("all",)}


def _conditions(args, settings):
    levels = PHASE_DISTRACTORS[args.phase]
    if not levels:
        return {}, {}
    (distractors,) = levels
    groups = args.groups
    if groups is None:
        groups = default_groups(distractors, args.method)
    specs = {}
    for name in groups:
        base = replace(PRESETS[name].resolve_for_method(args.method), distractors=distractors)
        lambdas_v = args.lambda_v if base.v_mode != "none" else [1.0]
        lambdas_k = args.lambda_k if base.k_mode != "none" else [1.0]
        target = args.norm_target if base.l0_mode == "norm_scale" else None
        for lv, lk in product(lambdas_v, lambdas_k):
            spec = replace(base, lambda_v=lv, lambda_k=lk, norm_target=target)
            condition_name = spec.condition_name()
            if condition_name in specs:
                raise ValueError(f"duplicate condition name: {condition_name}")
            specs[condition_name] = spec
    metadata = {
        name: {**settings, **asdict(spec), "condition_name": name}
        for name, spec in specs.items()
    }
    return specs, metadata


def _load_or_fit_basis(args, path, backend, alignment, answerable_ids, guard_ids, assemble, settings):
    phase_fits = args.phase == "basis"
    if not phase_fits and not path.is_file():
        raise FileNotFoundError(f"{path}: run --phase basis first")
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ("method", "model", "checkpoint", "compression", "source")
    identity = {key: settings[key] for key in keys}
    with run_lock(path.parent):
        if phase_fits and (args.overwrite_basis or not path.exists()):
            bundle = fit_basis(
                backend, alignment, answerable_ids, guard_ids, assemble, **identity, ratio=args.ratio,
                basis_max_questions=args.basis_max_questions, chunk_size=args.chunk_size,
            )
            save_basis(path, bundle)
        else:
            bundle = load_basis(path)
            validate_basis_bundle(bundle, **basis_metadata(backend, **identity))
            cap = bundle["summary"]["basis_max_questions"]
            if args.basis_max_questions is not None and args.basis_max_questions != cap:
                raise ValueError("basis_max_questions differs from the saved basis")
            split, question_to_fold, _ = basis_split(alignment, answerable_ids, guard_ids, assemble, cap)
            if (
                any(bundle["summary"][key] != value for key, value in split.items())
                or bundle["question_to_fold"] != question_to_fold
            ):
                raise ValueError("saved basis differs from the current LongMemEval fold inputs")
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
    return bundle, digest


def _recorded_predictions(path, ids):
    if not path.exists():
        return {}
    predictions = {}
    with path.open("r+b") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                # An interrupted append can leave an uncommitted final row.
                stream.truncate(stream.tell() - len(line))
                break
            row = json.loads(line)
            qid = row["question_id"]
            if qid not in ids or qid in predictions or not isinstance(row["hypothesis"], str):
                raise ValueError(f"{path}: invalid or duplicate prediction for {qid!r}")
            predictions[qid] = row["hypothesis"]
    return predictions


def _open_conditions(directory, plan, resume):
    path = directory / "plan.json"
    if path.exists():
        if not resume:
            raise FileExistsError(f"{directory}: run already exists; use --resume")
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"{path}: run settings differ")
    else:
        if any(child.name not in {".lock", "plan.json.tmp"} for child in directory.iterdir()):
            raise FileExistsError(f"{directory}: missing plan for existing run files")
        write_json(path, plan)
    predictions = {}
    ids = set(plan["question_ids"])
    for name, condition in plan["conditions"].items():
        folder = directory / name
        folder.mkdir(exist_ok=True)
        path = folder / "condition.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != condition:
                raise ValueError(f"{path}: condition settings differ")
        else:
            write_json(path, condition)
        predictions[name] = _recorded_predictions(folder / "records.jsonl", ids)
    return predictions


def _run_question(args, backend, bundle, alignment, assemble, qid, specs, reference):
    fold_basis = basis_for_question(bundle, qid)
    core = set(alignment["questions"][qid]["core"])
    blocks = {}
    baseline_q_hidden = None

    def read(prefix, suffix, regions, spec, budget, capture=False):
        with backend.read_mode():
            return decode_with_diagnostics(
                backend.decoder, prefix, suffix, regions, backend.eos_id, budget,
                spec=spec, fold_basis=fold_basis, vocab_mean_norm=bundle["vocab_mean_norm"],
                slot_period=bundle["slot_period"], vocab_size=backend.vocab_size,
                baseline_q_hidden=baseline_q_hidden, capture_q_hidden=capture,
                chunk_size=args.chunk_size,
            )

    needs_dall = any(spec.distractors == "all" for spec in specs.values())
    for distractors in (0, "all"):
        groups = {name: spec for name, spec in specs.items() if spec.distractors == distractors}
        if not groups and not (distractors == 0 and needs_dall):
            continue
        item, order = assemble(qid, distractors)
        history, prefix, suffix, regions = prepare_question(
            backend, item, order, core, blocks, args.ratio, args.max_new_tokens,
        )
        context = history.metadata
        del history
        if distractors == "all" or not needs_dall:
            blocks.clear()
        for name, spec in groups.items():
            result = read(prefix, suffix, regions, spec, args.max_new_tokens)
            hypothesis = backend.tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
            yield name, {
                "question_id": qid, "hypothesis": hypothesis, "reference": reference,
                "fold": bundle["question_to_fold"][qid],
                "session_order": order, "context": context, "regions": regions,
                **generation_metrics(result.token_ids, result.stop_reason, hypothesis, reference),
                "token_ids": result.token_ids, "delta_eos": result.delta_eos,
                "layers": result.layers, "l0_metadata": result.l0_metadata,
            }
        if distractors == 0 and needs_dall:
            baseline_q_hidden = read(
                prefix, suffix, regions, PRESETS["baseline"], 0, True,
            ).q_hidden_states
        del prefix, suffix


def _run_conditions(args, backend, bundle, alignment, assemble, samples, directory, plan, specs, started):
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        completed = _open_conditions(directory, plan, args.resume)
        ids = plan["question_ids"]
        for index, qid in enumerate(ids, 1):
            pending = {name: spec for name, spec in specs.items() if qid not in completed[name]}
            if not pending:
                continue
            for name, row in _run_question(
                args, backend, bundle, alignment, assemble, qid, pending, samples[qid].answer,
            ):
                path = directory / name / "records.jsonl"
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                completed[name][qid] = row["hypothesis"]
            print(f"[{index}/{len(ids)}] {qid} | {len(pending)} 条 | {perf_counter() - started:.1f}s",
                  flush=True)
        for name, predictions in completed.items():
            write_jsonl(directory / name / "predictions.jsonl", (
                {"question_id": qid, "hypothesis": predictions[qid]} for qid in ids
            ))
        elapsed = perf_counter() - started
        count = len(ids) * len(specs)
        write_json(directory / "done.json", {
            "questions": len(ids), "conditions": len(specs), "records": count,
            "elapsed_seconds": elapsed,
        })
        print(f"完成 | {count} 条 | {elapsed:.1f}s | {directory}", flush=True)


@torch.inference_mode()
def run(args):
    started = perf_counter()
    checkpoint = checkpoint_name(args.method, args.checkpoint)
    compression = "cr4" if args.method == "icae" else "dynamic"
    if args.ratio is not None:
        compression = f"ratio{str(args.ratio).removesuffix('.0')}"
    settings = {
        "benchmark": "longmemeval", "method": args.method, "checkpoint": checkpoint,
        "model": model_name(args.model_path), "compression": compression,
        "ratio": args.ratio, "source": args.source,
        "pool": args.pool if args.pool is not None else checkpoint,
    }
    alignment, answerable_ids, guard_ids, pool = load_question_pool(args.alignment, args.pools_dir, settings)
    settings.update(pool=pool["pool_name"], pool_kind=pool["pool_kind"])
    specs, conditions = _conditions(args, settings)
    pool_file = pool_path(args.pools_dir, settings["pool"])
    ids = answerable_ids[:args.max_questions]
    if args.include_guard:
        ids.extend(guard_ids)
    oracle, full = (
        {sample.id: sample for sample in load_longmemeval(split, args.benchmark_data)}
        for split in ("longmemeval_oracle", "longmemeval_s_cleaned")
    )

    def assemble(qid, distractors):
        return assemble_sessions(
            oracle[qid], full[qid], alignment["questions"][qid], distractors, source=args.source,
        )

    root = longmemeval_run_dir(args.output_root, settings, f"{compression}_{args.source}")
    basis_path = (args.basis_path or root / "basis" / "basis.pt").expanduser().resolve()
    directory = root / (args.run_tag or args.phase)
    print(f"LongMemEval {args.source} | {args.method}/{checkpoint}/{compression} | {args.phase}", flush=True)
    print(f"对齐文件 {args.alignment} | 题池 {pool_file}", flush=True)
    print(f"数据 {args.benchmark_data} | 静态基 {basis_path}", flush=True)
    if specs:
        print(f"输出 {directory} | {len(ids)} 题 × {len(specs)} 条件", flush=True)
    backend = load_backend(args.method, args.model_path, args.checkpoint)
    with torch.autocast("cuda", enabled=False):
        bundle, digest = _load_or_fit_basis(
            args, basis_path, backend, alignment, answerable_ids, guard_ids, assemble, settings,
        )
        if not specs:
            print(f"完成 | {len(bundle['question_to_fold'])} 题分折 | "
                  f"{perf_counter() - started:.1f}s | {basis_path}", flush=True)
            return basis_path
        plan = {
            **settings, "phase": args.phase, "conditions": conditions, "question_ids": ids,
            "model_path": str(args.model_path.expanduser().resolve()),
            "checkpoint_path": str(args.checkpoint.expanduser().resolve()),
            "alignment": str(args.alignment.expanduser().resolve()),
            "pool_path": str(pool_file.resolve()), "data_dir": str(args.benchmark_data.resolve()),
            "basis_path": str(basis_path), "basis_sha256": digest,
            "chunk_size": args.chunk_size, "max_new_tokens": args.max_new_tokens,
            "dtype": str(backend.decoder.get_input_embeddings().weight.dtype).removeprefix("torch."),
            "prefix_attention": backend.decoder.config._attn_implementation, "autocast": False,
        }
        samples = full if args.source == "s" else oracle
        _run_conditions(args, backend, bundle, alignment, assemble, samples, directory, plan, specs, started)
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--phase", required=True, choices=PHASE_DISTRACTORS)
    parser.add_argument("--method", required=True, choices=("icae", "sdcc"))
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--ratio", type=float)
    add_longmemeval_pool_args(parser)
    parser.add_argument("--benchmark-data", type=Path, default=Path("data/benchmarks/longmemeval"))
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    parser.add_argument("--source", choices=("s", "oracle"), default="s")
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--basis-path", type=Path)
    parser.add_argument("--basis-max-questions", type=int)
    parser.add_argument("--overwrite-basis", action="store_true")
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--lambda-v", nargs="+", type=float, default=[1.0])
    parser.add_argument("--lambda-k", nargs="+", type=float, default=[1.0])
    parser.add_argument("--norm-target", type=float)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--include-guard", action="store_true", help="纳入所选题池中的应拒答题")
    parser.add_argument("--run-tag")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.ratio is not None and (args.method != "sdcc" or not 0 < args.ratio <= 1):
        parser.error("--ratio requires SDCC and a fraction in (0, 1]")
    for option in ("chunk_size", "max_new_tokens", "max_questions", "basis_max_questions"):
        value = getattr(args, option)
        if value is not None and value < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    for option in ("lambda_v", "lambda_k"):
        values = getattr(args, option)
        if len(set(values)) != len(values) or any(not 0 < value <= 1 for value in values):
            parser.error(f"--{option.replace('_', '-')} must contain distinct values in (0, 1]")
    if args.norm_target is not None and (not math.isfinite(args.norm_target) or args.norm_target <= 0):
        parser.error("--norm-target must be finite and positive")
    if args.overwrite_basis and (args.phase != "basis" or args.resume):
        parser.error("--overwrite-basis requires basis and cannot be combined with --resume")
    if args.run_tag is not None:
        try:
            validate_name(args.run_tag)
        except ValueError as exc:
            parser.error(str(exc))
        if args.run_tag == "basis":
            parser.error("--run-tag basis is reserved for the static basis")
    if args.groups and (args.phase == "basis" or any(group not in PRESETS for group in args.groups)):
        parser.error("--groups requires d0 or dall and valid intervention names")
    if args.groups and len(set(args.groups)) != len(args.groups):
        parser.error("--groups must be distinct")
    return run(args)


if __name__ == "__main__":
    main()
