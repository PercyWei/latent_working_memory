"""按题并行生成各干扰条件的回答，记录外显行为与读端长度。"""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import torch

from benchmarks.io import write_json, write_jsonl

from .. import DiagnosticParser, diagnostic_settings
from ..backends import load_backend
from ..exp3_soft_token_geometry.probe import (
    assign_disjoint_session_spans,
    prepare_session_aligned_text_control,
)
from ..results import generation_metrics
from ..runtime import backend_info, context_metadata, resolve_devices, shard_questions
from ..soft_inputs import compare_evidence, isolate_evidence
from . import EXPERIMENT_ARTIFACT_ROOT
from .benchmarks import BENCHMARKS, BehaviorItem, get_benchmark
from .decode import greedy_decode


def _generate(backend, inputs, item, budget, chunk_size):
    prefix, suffix, regions = inputs
    with backend.read_mode():
        result = greedy_decode(
            backend.decoder, prefix, suffix, backend.eos_id, budget, backend.vocab_size, chunk_size,
        )
    answer = backend.tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
    reader_tokens = len(prefix) + len(suffix)
    window = backend.decoder.config.max_position_embeddings
    return {
        "question_id": item.question_id, "cohort": item.cohort,
        "hypothesis": answer, "reference": item.reference,
        **generation_metrics(result.token_ids, result.stop_reason, answer, item.reference),
        "delta_eos": result.delta_eos, "regions": regions,
        "region_tokens": {k: sum(b - a for a, b in spans) for k, spans in regions.items()},
        "reader_tokens": reader_tokens, "reader_window": window,
        "budget_exceeds_window": reader_tokens + budget > window,
        # 最后一个生成 token 不会再送回模型。
        "actual_exceeds_window": reader_tokens + len(result.token_ids) - 1 > window,
    }


def _question_records(backend, benchmark, load, item, levels, job):
    embed = backend.decoder.get_input_embeddings()
    budget = job["max_new_tokens"]
    blocks = {}

    def encode(d):
        sample = load(item, d)
        history = backend.encode(sample.texts, sample.order, sample.core, blocks, job["ratio"])
        return sample, replace(history, slots=history.slots.to(embed.weight))

    # 仅切片需要额外的零干扰基准，即使未选 D=0 也只编码一次。
    baseline = encode(0) if any("slice" in variants for variants in levels.values()) else None
    rows = {}
    for d, variants in levels.items():
        sample, history = baseline if d == 0 and baseline is not None else encode(d)
        full = backend.prepare(history, sample.question_prompt, budget)
        for variant, name in variants.items():
            view, inputs = history, full
            if variant == "text":
                prefix, suffix, regions = full
                spans = assign_disjoint_session_spans(history, sample.order, sample.core, regions)
                inputs = prepare_session_aligned_text_control(
                    history, sample.texts, sample.order, sample.core, backend.tokenizer,
                    backend.special_ids, embed, prefix[:regions["sink_or_system"][0][1]], suffix,
                    spans, vocab_size=backend.vocab_size if job["method"] == "lclm" else None,
                )
            elif variant == "slice":
                view = isolate_evidence(history)
                inputs = backend.prepare(view, sample.question_prompt, budget)
            row = _generate(backend, inputs, item, budget, job["args"]["chunk_size"])
            row.update(metadata=sample.metadata, session_order=sample.order,
                       context=context_metadata(view, variant, row["region_tokens"]))
            if variant == "slice":
                row["slice_fidelity"] = compare_evidence(history, baseline[1])
            score = benchmark.extra_score(item, row["hypothesis"])
            if score is not None:
                row["extra_score"] = score
            rows[name] = row
    return rows


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def _run_shard(job):
    started = perf_counter()
    args = job["args"]
    benchmark = get_benchmark(job["benchmark"])
    load = benchmark.build_loader(job)
    backend = load_backend(job["method"], args["model_path"], args["checkpoint"],
                           args["lclm_mode"], job.get("enc_window"))
    levels = {}
    for name, condition in job["conditions"].items():
        levels.setdefault(condition["distractors"], {})[condition["variant"]] = name
    rows = {}
    label = f"GPU {os.environ['CUDA_VISIBLE_DEVICES']} | " if job["workers"] > 1 else ""
    for i, item in enumerate(job["items"], 1):
        rows[item.question_id] = _question_records(backend, benchmark, load, item, levels, job)
        print(f"[{label}{i}/{len(job['items'])}] {item.question_id} | "
              f"{perf_counter() - started:.1f}s", flush=True)
    return {"backend": backend_info(backend), "rows": rows}


def _run_worker(shards, rank):
    plan = json.loads((shards.parent / "plan.json").read_text(encoding="utf-8"))
    items = json.loads((shards / f"items_{rank}.json").read_text(encoding="utf-8"))
    job = {**plan, "items": [BehaviorItem(**item) for item in items]}
    write_json(shards / f"results_{rank}.json", _run_shard(job))


def _run_parallel(directory, devices, shards, items):
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    workers = []
    with TemporaryDirectory(dir=directory, prefix=".shards-") as tmp:
        parts = Path(tmp)
        previous = signal.signal(signal.SIGTERM, stop)
        try:
            for rank, (device, ids) in enumerate(zip(devices, shards, strict=True)):
                write_json(parts / f"items_{rank}.json", [asdict(items[qid]) for qid in ids])
                workers.append(subprocess.Popen(
                    [sys.executable, "-u", "-m", f"{__package__}.run",
                     "--worker-dir", str(parts), "--worker-rank", str(rank)],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                ))
            while True:
                statuses = [worker.poll() for worker in workers]
                for rank, status in enumerate(statuses):
                    if status not in (0, None):
                        raise RuntimeError(f"worker {rank} failed with exit code {status}")
                if None not in statuses:
                    break
                sleep(0.2)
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

        results = [json.loads((parts / f"results_{rank}.json").read_text(encoding="utf-8"))
                   for rank in range(len(workers))]
    return {"backend": results[0]["backend"],
            "rows": {qid: row for result in results for qid, row in result["rows"].items()}}


def run(args):
    started = perf_counter()
    devices = resolve_devices()[:2]
    benchmark = get_benchmark(args.benchmark)
    settings = {**diagnostic_settings(args), "benchmark": benchmark.name,
                "max_new_tokens": args.max_new_tokens}
    conditions = benchmark.conditions(args, settings)
    items = {item.question_id: item for item in benchmark.plan_items(args, settings)}
    ids = list(items)
    shards = shard_questions(ids, max(1, len(devices)))
    devices = devices[:len(shards)]
    directory = (args.output_root / benchmark.name / args.method / settings["checkpoint"]
                 / benchmark.run_dirname(args, settings))
    directory.mkdir(parents=True, exist_ok=False)
    plan = {
        **settings,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "data_dir": str(args.benchmark_data.resolve()), "question_ids": ids,
        "cohorts": {qid: item.cohort for qid, item in items.items()},
        "conditions": conditions, "workers": len(shards), "devices": devices, "autocast": False,
    }
    write_json(directory / "plan.json", plan)
    print(f"{benchmark.name} | {args.method}/{settings['checkpoint']}/{settings['compression']} | "
          f"{len(ids)} 题 × {len(conditions)} 个条件 | {len(shards)} 个进程\n"
          f"数据 {args.benchmark_data} | 输出 {directory}", flush=True)
    if len(shards) > 1:
        result = _run_parallel(directory, devices, shards, items)
    else:
        result = _run_shard({**plan, "items": list(items.values())})
    write_json(directory / "plan.json", {**plan, **result["backend"]})
    for name, condition in conditions.items():
        path = directory / name
        path.mkdir()
        rows = [result["rows"][qid][name] for qid in ids]
        write_json(path / "condition.json", condition)
        write_jsonl(path / "records.jsonl", rows)
        write_jsonl(path / "predictions.jsonl", (
            {"question_id": row["question_id"], "hypothesis": row["hypothesis"]} for row in rows
        ))
    elapsed = perf_counter() - started
    count = len(ids) * len(conditions)
    write_json(directory / "done.json", {
        "questions": len(ids), "conditions": len(conditions),
        "records": count, "elapsed_seconds": elapsed,
    })
    print(f"完成 | {count} 条 | {elapsed:.1f}s | {directory}", flush=True)
    return directory


def parse_args(argv=None):
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--benchmark", choices=BENCHMARKS, default="longmemeval")
    selected, _ = selector.parse_known_args(argv)
    benchmark = get_benchmark(selected.benchmark)
    parser = DiagnosticParser(__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS, default=benchmark.name)
    parser.add_argument("--benchmark-data", type=Path, default=benchmark.default_data_dir)
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    parser.add_argument("--max-new-tokens", type=int, default=benchmark.default_max_new_tokens)
    parser.add_argument("--chunk-size", type=int, default=8192)
    benchmark.add_arguments(parser)
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1 or args.chunk_size < 1:
        parser.error("--max-new-tokens and --chunk-size must be positive")
    return args


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--worker-dir" in argv:
        parser = argparse.ArgumentParser(allow_abbrev=False)
        parser.add_argument("--worker-dir", type=Path, required=True)
        parser.add_argument("--worker-rank", type=int, required=True)
        args = parser.parse_args(argv)
        return _run_worker(args.worker_dir, args.worker_rank)
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
