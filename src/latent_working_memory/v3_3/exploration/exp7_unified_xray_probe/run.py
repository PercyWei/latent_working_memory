"""逐题采集 LongMemEval 统一诊断指标，并用对侧折的干扰 K/V 均值离线回填。"""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import perf_counter, sleep

import torch

from benchmarks.io import write_json, write_jsonl
from benchmarks.longmemeval.data import format_history, format_question, load_longmemeval

from .. import DiagnosticParser, diagnostic_settings, diagnostic_variants, load_question_pool, pool_path
from ..backends import backend_kwargs, load_backend
from ..build_subset import assemble_sessions
from ..exp3_soft_token_geometry.probe import (
    assign_disjoint_session_spans,
    prepare_session_aligned_text_control,
)
from ..exp3_soft_token_geometry.run import _session_hash
from ..probe import _lm
from . import EXPERIMENT_ARTIFACT_ROOT
from .probe import (
    GeometryAccumulator,
    OOSAccumulator,
    analyze_single_step,
    backfill_oos,
    distractor_phase_indices,
    vocab_baseline,
)


def resolve_devices() -> list[str]:
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or "LOCAL_RANK" in os.environ:
        raise ValueError("launch directly with CUDA_VISIBLE_DEVICES, without torchrun")
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        visible = os.environ["CUDA_VISIBLE_DEVICES"].strip()
        if not visible:
            return []
        devices = [device.strip() for device in visible.split(",")]
        if not all(devices) or len(set(devices)) != len(devices):
            raise ValueError("CUDA_VISIBLE_DEVICES must contain distinct nonempty devices")
        return devices
    return [str(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []


def shard_questions(question_ids: list[str], workers: int) -> list[list[str]]:
    if workers < 1:
        raise ValueError("workers must be positive")
    return [question_ids[rank::workers] for rank in range(min(workers, len(question_ids)))]


def split_folds(answerable_ids, guard_ids, session_hashes_by_id):
    """同源题先按题干交替入折，再按各自题群的原顺序补齐两折。"""
    groups = {}
    for qid in [*answerable_ids, *guard_ids]:
        groups.setdefault(qid.removesuffix("_abs"), []).append(qid)
    pairs = sorted(stem for stem, members in groups.items() if len(members) == 2)
    folds = [[], []]
    for i, stem in enumerate(pairs):
        folds[i % 2].extend((stem, f"{stem}_abs"))
    paired = set(folds[0] + folds[1])
    for group in (answerable_ids, guard_ids):
        counts = [len(set(group).intersection(fold)) for fold in folds]
        for qid in group:
            if qid not in paired:
                fold = 0 if counts[0] <= counts[1] else 1
                folds[fold].append(qid)
                counts[fold] += 1
    hashes = [{digest for qid in fold for digest in session_hashes_by_id[qid]} for fold in folds]
    return folds, hashes[0] & hashes[1]


def _intervals(positions):
    """把裁掉共用边界后的绝对位置压成互不相交的半开区间。"""
    if not len(positions):
        return []
    breaks = (torch.where(positions.diff() != 1)[0] + 1).tolist()
    return [
        (int(positions[start]), int(positions[end - 1]) + 1)
        for start, end in zip([0, *breaks], [*breaks, len(positions)], strict=True)
    ]


def _context(history, variant, region_tokens):
    tokens = len(history.slots)
    soft_tokens = region_tokens["evidence_soft"] if variant == "text" else tokens
    return {
        **history.metadata,
        "history_tokens": tokens,
        "soft_tokens": 0 if history.metadata.get("mode") == "full_context" else soft_tokens,
        "effective_compression_ratio": history.metadata["encoder_tokens"] / tokens,
    }


def _session_assembler(benchmark_data, questions, source):
    oracle, full = (
        {sample.id: sample for sample in load_longmemeval(split, benchmark_data)
         if sample.id in questions}
        for split in ("longmemeval_oracle", "longmemeval_s_cleaned")
    )

    def assemble(qid, distractors):
        return assemble_sessions(oracle[qid], full[qid], questions[qid], distractors, source=source)

    return assemble


def _backend_info(backend):
    return {
        "dtype": str(backend.decoder.get_input_embeddings().weight.dtype).removeprefix("torch."),
        "prefix_attention": _lm(backend.decoder).config._attn_implementation,
    }


def _with_all_geometry(geometry):
    enriched = {}
    for name, groups in geometry.items():
        merged = GeometryAccumulator(None, None)
        for acc in groups.values():
            merged.merge_state_(acc.state_dict())
        enriched[name] = {"all": merged, **groups}
    return enriched


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def run(args):
    started = perf_counter()
    devices = resolve_devices()
    settings = {"benchmark": "longmemeval", **diagnostic_settings(args), "source": args.source}
    checkpoint, compression = settings["checkpoint"], settings["compression"]
    alignment, answerable_ids = load_question_pool(
        args.alignment, args.pools_dir, settings, args.max_questions,
    )
    guard_ids = alignment["guards"] if args.max_guards is None else alignment["guards"][:args.max_guards]
    if not set(answerable_ids).isdisjoint(guard_ids):
        raise ValueError("answerable and guard question IDs must be disjoint")
    question_ids = [*answerable_ids, *guard_ids]
    cohorts = {qid: "answerable" for qid in answerable_ids} | {qid: "guard" for qid in guard_ids}
    questions = {qid: alignment["questions"][qid] for qid in question_ids}
    assemble = _session_assembler(args.benchmark_data, questions, args.source)

    # 交集包含核心会话，避免一个折的干扰与另一个折的证据同源。
    hashes = {}
    for qid in question_ids:
        item, order = assemble(qid, "all")
        hashes[qid] = {
            str(idx): _session_hash(session) for idx, session in zip(order, item.sessions, strict=True)
        }
    folds, overlap = split_folds(
        answerable_ids, guard_ids, {qid: set(row.values()) for qid, row in hashes.items()},
    )
    fold_by_id = {qid: fold for fold, ids in enumerate(folds) for qid in ids}
    levels = [level if level == "all" else int(level) for level in args.levels]
    conditions = {
        (d, variant): f"{args.source}_d{d}_{variant}"
        for d in levels for variant in diagnostic_variants(settings, d)
    }
    metadata = {
        name: {**settings, "distractors": d, "variant": variant}
        for (d, variant), name in conditions.items()
    }
    directory = args.output_root / "longmemeval" / args.method / checkpoint / f"{compression}_{args.source}"
    directory.mkdir(parents=True, exist_ok=False)
    pool = pool_path(args.pools_dir, settings.get("pool_checkpoint", checkpoint))
    print(f"LongMemEval {args.source} | {args.method}/{checkpoint}/{compression} | "
          f"可答题 {len(answerable_ids)} | 不可答题 {len(guard_ids)}", flush=True)
    print(f"对齐文件 {args.alignment} | 题池 {pool} | 数据 {args.benchmark_data} | 输出 {directory}",
          flush=True)
    print(f"Fold 0 / 1 {len(folds[0])} / {len(folds[1])} 题 | 跨折会话 {len(overlap)} | "
          f"每块 {args.chunk_size} token", flush=True)
    plan = {
        **settings,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "data_dir": str(args.benchmark_data.resolve()),
        "question_ids": question_ids, "cohorts": cohorts, "conditions": metadata,
        "folds": folds, "overlap_hashes": sorted(overlap), "session_hash_input": "role_content_pairs",
        "dtype": None, "prefix_attention": None, "autocast": False,
    }
    job = {
        "benchmark_data": str(args.benchmark_data), "method": args.method,
        "model_path": str(args.model_path) if args.model_path else None,
        "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
        "lclm_mode": settings.get("lclm_mode", "compressed"),
        "enc_window": settings.get("enc_window"), "backend_kwargs": backend_kwargs(settings),
        "ratio": args.ratio, "chunk_size": args.chunk_size, "settings": settings,
        "conditions": [(d, variant, name) for (d, variant), name in conditions.items()],
        "metadata": metadata, "questions": questions, "cohorts": cohorts, "fold_by_id": fold_by_id,
        "overlap": plan["overlap_hashes"], "hashes": hashes, "levels": levels,
    }
    parallel = len(devices) >= 2 and len(question_ids) >= 2
    if parallel:
        del assemble
        shards = shard_questions(question_ids, len(devices))
        active_devices = devices[:len(shards)]
        job.update(shards=shards, active_devices=active_devices)
        plan.update(workers=len(active_devices), devices=active_devices)
    else:
        backend = load_backend(args.method, args.model_path, args.checkpoint,
                               job["lclm_mode"], job["enc_window"], **job["backend_kwargs"])
        plan.update(_backend_info(backend))
    write_json(directory / "plan.json", plan)
    for name, condition in metadata.items():
        path = directory / name
        path.mkdir()
        write_json(path / "condition.json", condition)

    if parallel:
        geometry, baseline, vocab = _run_parallel(directory, plan, job)
    else:
        records, oos, geometry = _scan_shard(backend, question_ids, assemble, job, started)
        means = {name: [acc.means() for acc in pair] for name, pair in oos.items()}
        _write_records(directory, backend.decoder, records, means, args.chunk_size)
        print("汇总词表基线与分题群几何", flush=True)
        weight = backend.decoder.get_input_embeddings().weight
        baseline, vocab = vocab_baseline(weight, backend.vocab_size)
    text_by_name = {
        conditions[(d, "full")]: conditions[(d, "text")]
        for d, variant in conditions
        if variant == "full" and (d, "text") in conditions
    }
    enriched = _with_all_geometry(geometry)
    write_json(directory / "geometry.json", {
        "vocab_baseline": baseline,
        "conditions": {
            name: {
                cohort: acc.summary(
                    vocab, text_reference=enriched[ref][cohort] if (ref := text_by_name.get(name)) else None,
                )
                for cohort, acc in groups.items()
            }
            for name, groups in enriched.items()
        },
    })
    if parallel:
        shutil.rmtree(directory / ".shards")
    elapsed = perf_counter() - started
    count = len(question_ids) * len(conditions)
    write_json(directory / "done.json", {
        "questions": len(question_ids), "conditions": len(conditions),
        "records": count, "elapsed_seconds": elapsed,
    })
    print(f"完成 | {count} 条 | {elapsed:.1f}s | {directory}", flush=True)
    return directory


def _scan_shard(backend, question_ids, assemble, job, started, device=None):
    decoder = backend.decoder
    embed = decoder.get_input_embeddings()
    settings, metadata, levels = job["settings"], job["metadata"], job["levels"]
    conditions = {(d, variant): name for d, variant, name in job["conditions"]}
    fold_by_id, cohorts = job["fold_by_id"], job["cohorts"]
    hashes, overlap = job["hashes"], set(job["overlap"])
    label = f"GPU {device} | " if device is not None else ""

    # D=0 始终先行，每题的基准隐态只保留到该题结束。
    run_levels = [0, *(d for d in levels if d != 0)]
    geometry = {name: {} for name in metadata}
    records = {name: [] for name in metadata}
    oos = {name: [OOSAccumulator(), OOSAccumulator()]
           for (d, _), name in conditions.items() if d == "all"}

    def scan(qid):
        fold, cohort = fold_by_id[qid], cohorts[qid]
        core = set(job["questions"][qid]["core"])
        blocks = {}
        baseline = None
        for d in run_levels:
            item, order = assemble(qid, d)
            texts = {
                idx: format_history(replace(item, sessions=(session,)))
                for idx, session in zip(order, item.sessions, strict=True)
            }
            history = backend.encode(texts, order, core, blocks, job["ratio"])
            history = replace(history, slots=history.slots.to(embed.weight))
            prefix, suffix, regions = backend.prepare(history, format_question(item), 0)
            spans = assign_disjoint_session_spans(history, order, core, regions)
            kind, period, phase = distractor_phase_indices(history, spans, regions)
            excluded = [idx for idx in order if d == "all" and idx not in core
                        and hashes[qid][str(idx)] in overlap]
            region_tokens = {key: sum(b - a for a, b in intervals)
                             for key, intervals in regions.items()}
            session_spans = {idx: _intervals(span.positions) for idx, span in spans.items()}
            for variant in diagnostic_variants(settings, d):
                name = conditions.get((d, variant))
                if name is not None and cohort not in geometry[name]:
                    geometry[name][cohort] = GeometryAccumulator(kind, period)
                if variant == "text":
                    prefix, _, _ = prepare_session_aligned_text_control(
                        history, texts, order, core, backend.tokenizer, backend.special_ids,
                        embed, prefix[:regions["sink_or_system"][0][1]], suffix, spans,
                        vocab_size=backend.vocab_size
                        if job["method"] in {"lclm", "gmsa", "cocom", "pisco"} else None,
                    )
                with backend.read_mode():
                    result = analyze_single_step(
                        decoder, prefix, suffix, regions, spans, baseline_q_hidden=baseline,
                        accumulator=geometry[name][cohort] if name is not None else None,
                        oos_accumulator=oos[name][fold] if d == "all" else None,
                        excluded_sessions=excluded, chunk_size=job["chunk_size"], phase_by_pos=phase,
                    )
                if d == 0:
                    baseline = result["q_hidden_states"]
                if name is not None:
                    row = {
                        "question_id": qid, "cohort": cohort, "fold": fold,
                        "session_order": order, "session_spans": session_spans,
                        "core_sessions": [idx for idx in order if idx in core],
                        "oos_excluded_sessions": excluded,
                        "context": _context(history, variant, region_tokens),
                        "regions": regions, "region_tokens": region_tokens, "layers": result["layers"],
                    }
                    records[name].append((row, result["oos_cache"]))

    for n, qid in enumerate(question_ids, 1):
        scan(qid)
        print(f"[{label}{n}/{len(question_ids)}] {qid} | {perf_counter() - started:.1f}s", flush=True)
    return records, oos, geometry


def _write_records(directory, decoder, records, means, chunk_size, rank=None):
    for name, entries in records.items():
        if name in means:
            if rank is None:
                print(f"离线回填 {name} | {len(entries)} 题", flush=True)
            for row, cache in entries:
                backfill_oos(decoder, row, cache, means[name][1 - row["fold"]], chunk_size=chunk_size)
        path = (directory / name / "records.jsonl" if rank is None
                else directory / f"records_{rank}_{name}.jsonl")
        write_jsonl(path, (row for row, _ in entries))
        entries.clear()


def _save_state(path, state):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def _run_worker(directory, rank):
    started = perf_counter()
    shards_dir = directory / ".shards"
    job = json.loads((shards_dir / "job.json").read_text(encoding="utf-8"))
    shard = job["shards"][rank]
    device = job["active_devices"][rank]
    questions = {qid: job["questions"][qid] for qid in shard}
    assemble = _session_assembler(job["benchmark_data"], questions, job["settings"]["source"])
    backend = load_backend(job["method"], job["model_path"], job["checkpoint"],
                           job["lclm_mode"], job["enc_window"], **job["backend_kwargs"])
    records, oos, geometry = _scan_shard(backend, shard, assemble, job, started, device)

    partial = {
        "oos": {name: [acc.state_dict() for acc in pair] for name, pair in oos.items()},
        "geometry": {
            name: {cohort: acc.state_dict() for cohort, acc in groups.items()}
            for name, groups in geometry.items()
        },
    }
    del assemble, oos, geometry
    if rank == 0:
        partial.update(_backend_info(backend))
        weight = backend.decoder.get_input_embeddings().weight
        partial["vocab_baseline"], partial["vocab"] = vocab_baseline(weight, backend.vocab_size)
    _save_state(shards_dir / f"partial_{rank}.pt", partial)
    del partial

    means_path = shards_dir / "oos_means.pt"
    while True:
        if (shards_dir / "abort").exists():
            raise SystemExit(1)
        if means_path.exists():
            break
        sleep(0.2)
    means = torch.load(means_path, map_location="cpu", weights_only=True)
    _write_records(shards_dir, backend.decoder, records, means, job["chunk_size"], rank)


def _wait_workers(workers, partials=None):
    """第一阶段等待各卡原子发布统计量，第二阶段等待全部回填进程正常退出。"""
    while True:
        ready = True
        for rank, worker in enumerate(workers):
            status = worker.poll()
            if status not in (None, 0):
                raise RuntimeError(f"worker {rank} failed with exit code {status}")
            if partials is None:
                if status is None:
                    ready = False
            elif not partials[rank].is_file():
                if status == 0:
                    raise RuntimeError(f"worker {rank} exited without writing {partials[rank]}")
                ready = False
        if ready:
            return
        sleep(0.2)


def _reduce_partials(partials, plan, shards_dir):
    # 按需映射各卡的张量，先发布全局均值，让回填与大型 Gram 矩阵的归并并行。
    states = [torch.load(path, map_location="cpu", weights_only=True, mmap=True)
              for path in partials]
    first = states[0]
    plan.update(dtype=first["dtype"], prefix_attention=first["prefix_attention"])
    oos = {name: [OOSAccumulator(), OOSAccumulator()] for name in first["oos"]}
    for partial in states:
        for name, pair in partial["oos"].items():
            for acc, state in zip(oos[name], pair, strict=True):
                acc.merge_state_(state)
    means = {name: [acc.means() for acc in pair] for name, pair in oos.items()}
    _save_state(shards_dir / "oos_means.pt", means)

    geometry = {name: {} for name in first["geometry"]}
    for partial in states:
        for name, groups in partial["geometry"].items():
            for cohort, state in groups.items():
                if cohort not in geometry[name]:
                    geometry[name][cohort] = GeometryAccumulator(None, None)
                geometry[name][cohort].merge_state_(state)
    return geometry, first["vocab_baseline"], first["vocab"]


def _run_parallel(directory, plan, job):
    shards_dir = directory / ".shards"
    shards_dir.mkdir()
    write_json(shards_dir / "job.json", job)
    partials = [shards_dir / f"partial_{rank}.pt" for rank in range(plan["workers"])]
    workers = []

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        for rank, device in enumerate(job["active_devices"]):
            workers.append(subprocess.Popen(
                [sys.executable, "-u", "-m", f"{__package__}.run",
                 "--worker-dir", str(directory), "--worker-rank", str(rank)],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
            ))
        _wait_workers(workers, partials)
        geometry, baseline, vocab = _reduce_partials(partials, plan, shards_dir)
        _wait_workers(workers)
    except BaseException:
        (shards_dir / "abort").touch()
        raise
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        signal.signal(signal.SIGTERM, previous)

    for name in plan["conditions"]:
        rows = {}
        for rank in range(len(workers)):
            path = shards_dir / f"records_{rank}_{name}.jsonl"
            with path.open(encoding="utf-8") as stream:
                for row in map(json.loads, stream):
                    rows[row["question_id"]] = row
        write_jsonl(directory / name / "records.jsonl", (rows[qid] for qid in plan["question_ids"]))
    write_json(directory / "plan.json", plan)
    return geometry, baseline, vocab


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--worker-dir" in argv:
        parser = argparse.ArgumentParser(allow_abbrev=False)
        parser.add_argument("--worker-dir", type=Path, required=True)
        parser.add_argument("--worker-rank", type=int, required=True)
        args = parser.parse_args(argv)
        return _run_worker(args.worker_dir, args.worker_rank)

    parser = DiagnosticParser(__doc__)
    parser.add_argument("--benchmark-data", type=Path, default=Path("data/benchmarks/longmemeval"))
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    parser.add_argument("--levels", nargs="+", choices=["0", "8", "all"], default=["0", "all"])
    parser.add_argument("--source", choices=["s", "oracle"], default="s")
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--max-questions", type=int, help="仅取题池中的前 N 道可答题")
    parser.add_argument("--max-guards", type=int, help="取前 N 道不可答题，默认全部，0 表示不取")
    args = parser.parse_args(argv)
    if len(set(args.levels)) != len(args.levels):
        parser.error("--levels must be distinct")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if args.max_questions is not None and args.max_questions < 1:
        parser.error("--max-questions must be positive")
    if args.max_guards is not None and args.max_guards < 0:
        parser.error("--max-guards must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
