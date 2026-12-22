"""按档位批量生成各干扰条件的回答，记录外显行为与读端长度。"""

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
from ..backends import backend_kwargs, load_backend
from ..exp3_soft_token_geometry.probe import (
    assign_disjoint_session_spans,
    prepare_session_aligned_text_control,
)
from ..results import generation_metrics
from ..runtime import backend_info, context_metadata, resolve_devices, shard_questions
from ..soft_inputs import compare_evidence, isolate_evidence
from . import EXPERIMENT_ARTIFACT_ROOT
from .benchmarks import BENCHMARKS, BehaviorItem, get_benchmark
from .decode import greedy_decode_batch


def _token_budget(device):
    if device.type != "cuda":
        return 4096
    gib = torch.cuda.get_device_properties(device).total_memory / (1 << 30)
    if gib >= 70:
        return 131072
    return 49152 if gib >= 35 else 16384


def _stages(job, load, levels):
    """每档就地排序。ICAE 在同一组题内从最大档往下复用会话。"""
    def ordered(d):
        samples = [(item, load(item, d)) for item in job["items"]]
        samples.sort(key=lambda pair: sum(map(len, pair[1].texts.values())))
        return samples

    if job["method"] != "icae":
        for d in levels:
            yield d, ordered(d), None
        return

    largest, *smaller = sorted(
        levels, key=lambda d: float("inf") if d == "all" else d, reverse=True,
    )
    samples = ordered(largest)
    size = job["args"]["max_batch_size"]
    for start in range(0, len(samples), size):
        group = samples[start:start + size]
        caches = {} if smaller else None
        yield largest, group, caches
        for d in smaller:
            yield d, [(item, load(item, d)) for item, _ in group], caches
        if caches is not None:
            caches.clear()


def _encode(backend, job, samples, caches):
    """依次交出题目、输入、倍率序号和编码结果。写端始终在 read_mode 之外运行。"""
    if job.get("lclm_mode") == "compressed":
        # 每篇文档可能拆成许多编码窗，限制同时驻留的文档数。
        size = min(4, job["args"]["max_batch_size"])
        for start in range(0, len(samples), size):
            group = samples[start:start + size]
            histories = backend.encode_batch([
                (s.texts, s.order, s.core, job["ratio"]) for _, s in group
            ])
            for item, sample in group:
                yield item, sample, 0, histories.pop(0)
        return

    for item, sample in samples:
        if job["ratios"] is not None:
            histories = backend.encode_ratios(
                sample.texts, sample.order, sample.core, job["ratios"],
            )
        else:
            blocks = caches.get(item.question_id, {}) if caches is not None else {}
            histories = [
                backend.encode(sample.texts, sample.order, sample.core, blocks, job["ratio"])
            ]
            if caches is not None and item.question_id not in caches:
                # ICAE 最大档一次搬回全部槽，各会话只保留 CPU 视图和分词信息。
                slots = histories[0].slots.cpu()
                for key, (a, b) in histories[0].metadata["session_slot_spans"].items():
                    blocks[key] = slots[a:b], *blocks[key][1:]
                caches[item.question_id] = blocks
            del blocks
        # 交出后不再持有当前编码，允许构造完读端输入就释放显存。
        for index in range(len(histories)):
            yield item, sample, index, histories.pop(0)


def _prepare(backend, job, sample, history, variants, baseline, rows):
    embed = backend.decoder.get_input_embeddings()
    budget = job["max_new_tokens"]
    full = backend.prepare(history, sample.question_prompt, budget)
    requests = []
    for variant, name in variants.items():
        view = history
        prefix, suffix, regions = full
        if variant == "text":
            spans = assign_disjoint_session_spans(history, sample.order, sample.core, regions)
            prefix, suffix, regions = prepare_session_aligned_text_control(
                history, sample.texts, sample.order, sample.core, backend.tokenizer,
                backend.special_ids, embed, prefix[:regions["sink_or_system"][0][1]], suffix,
                spans, vocab_size=backend.vocab_size
                if job["method"] in {"lclm", "gmsa", "cocom", "pisco"} else None,
            )
        elif variant == "slice":
            view = isolate_evidence(history)
            prefix, suffix, regions = backend.prepare(view, sample.question_prompt, budget)
        region_tokens = {k: sum(b - a for a, b in spans) for k, spans in regions.items()}
        row = {
            "metadata": sample.metadata, "session_order": sample.order,
            "context": context_metadata(view, variant, region_tokens),
            "regions": regions, "region_tokens": region_tokens,
            "reader_tokens": len(prefix) + len(suffix),
        }
        if variant == "slice":
            oracle = replace(baseline, slots=baseline.slots.to(history.slots))
            row["slice_fidelity"] = compare_evidence(history, oracle)
        rows[name] = row
        requests.append((variant, (prefix, suffix), row))
    return requests


def _generate(backend, benchmark, batch, budget, chunk_size):
    device = backend.decoder.get_input_embeddings().weight.device
    with backend.read_mode():
        results = greedy_decode_batch(
            backend.decoder,
            [(prefix.to(device), suffix.to(device)) for (prefix, suffix), _, _ in batch],
            backend.eos_id, budget, backend.vocab_size, chunk_size,
        )
    window = backend.decoder.config.max_position_embeddings
    for (_, item, row), result in zip(batch, results, strict=True):
        answer = backend.tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
        reader_tokens = row["reader_tokens"]
        row.update({
            "question_id": item.question_id, "cohort": item.cohort,
            "hypothesis": answer, "reference": item.reference,
            **generation_metrics(result.token_ids, result.stop_reason, answer, item.reference),
            "delta_eos": result.delta_eos, "reader_window": window,
            "budget_exceeds_window": reader_tokens + budget > window,
            # 最后一个生成 token 不会再送回模型。
            "actual_exceeds_window": reader_tokens + len(result.token_ids) - 1 > window,
        })
        score = benchmark.extra_score(item, answer)
        if score is not None:
            row["extra_score"] = score


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def _run_shard(job):
    started = perf_counter()
    args = job["args"]
    benchmark = get_benchmark(job["benchmark"])
    load = benchmark.build_loader(job)
    backend = load_backend(job["method"], args["model_path"], args["checkpoint"],
                           args["lclm_mode"], job.get("enc_window"), **backend_kwargs(job))
    weight = backend.decoder.get_input_embeddings().weight
    max_size = args["max_batch_size"]
    max_tokens = args["max_batch_tokens"] or _token_budget(weight.device)
    levels = {}
    for name, condition in job["conditions"].items():
        levels.setdefault(condition["distractors"], {})[condition["variant"]] = name
    need_baseline = any("slice" in variants for variants in levels.values())
    if need_baseline:
        # 未选 D=0 时只编码，不生成、不写条件。
        levels = {0: {}, **levels}
    baselines = {}
    ratios = job["ratios"] or [job["ratio"]]
    rows = {item.question_id: [{} for _ in ratios] for item in job["items"]}
    label = f"GPU {os.environ['CUDA_VISIBLE_DEVICES']} | " if job["workers"] > 1 else ""
    print(f"{label}解码上限 {max_size} 条 | {max_tokens} token/批", flush=True)
    total = len(rows) * len(job["conditions"]) * len(ratios)
    completed = 0

    def flush(d, queues, key):
        nonlocal completed
        batch, _ = queues.pop(key)
        _generate(backend, benchmark, batch, job["max_new_tokens"], args["chunk_size"])
        completed += len(batch)
        print(f"[{label}D={d} | {completed}/{total}] 批大小 {len(batch)} | "
              f"{perf_counter() - started:.1f}s", flush=True)
        del batch

    for d, samples, caches in _stages(job, load, levels):
        offload = weight.device.type == "cuda" and (len(ratios) > 1 or len(levels[d]) > 1)
        queues = {}
        for item, sample, index, history in _encode(backend, job, samples, caches):
            key = item.question_id, index
            history = replace(history, slots=history.slots.to(weight))
            if need_baseline and d == 0:
                baselines[key] = replace(history, slots=history.slots.cpu())
                if not levels[d]:
                    del history
                    continue
            requests = _prepare(backend, job, sample, history, levels[d], baselines.get(key),
                                rows[item.question_id][index])
            del history
            while requests:
                variant, (prefix, suffix), row = requests.pop(0)
                bucket_key = (index, variant)
                length = row["reader_tokens"]
                bucket = queues.get(bucket_key)
                if bucket is not None and (len(bucket[0]) + 1) * max(bucket[1], length) > max_tokens:
                    flush(d, queues, bucket_key)
                    bucket = None
                if bucket is None:
                    bucket = queues[bucket_key] = [[], 0]
                inputs = (prefix.cpu(), suffix.cpu()) if offload else (prefix, suffix)
                del prefix, suffix
                bucket[0].append((inputs, item, row))
                del inputs
                bucket[1] = max(bucket[1], length)
                # 即使下一条更短也装不下时，先释放本批再编码下一题。
                if len(bucket[0]) == max_size or (len(bucket[0]) + 1) * bucket[1] > max_tokens:
                    flush(d, queues, bucket_key)
        for bucket_key in list(queues):
            flush(d, queues, bucket_key)
        if not levels[d]:
            print(f"[{label}D={d}] 已缓存 {len(baselines)} 份证据基准 | "
                  f"{perf_counter() - started:.1f}s", flush=True)
    return {"backend": backend_info(backend), "rows": rows}


def _run_worker(shards, rank):
    plan = json.loads((shards / "job.json").read_text(encoding="utf-8"))
    items = json.loads((shards / f"items_{rank}.json").read_text(encoding="utf-8"))
    job = {**plan, "items": [BehaviorItem(**item) for item in items]}
    write_json(shards / f"results_{rank}.json", _run_shard(job))


def _run_parallel(directory, devices, shards, items, job):
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    workers = []
    with TemporaryDirectory(dir=directory, prefix=".shards-") as tmp:
        parts = Path(tmp)
        write_json(parts / "job.json", job)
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


def _write_results(directory, plan, result, index, started):
    ids = plan["question_ids"]
    conditions = plan["conditions"]
    write_json(directory / "plan.json", {**plan, **result["backend"]})
    for name, condition in conditions.items():
        path = directory / name
        path.mkdir()
        rows = [result["rows"][qid][index][name] for qid in ids]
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


def run(args) -> Path | list[Path]:
    started = perf_counter()
    benchmark = get_benchmark(args.benchmark)
    plans = {}
    for ratio in args.ratios or [args.ratio]:
        # 每个目录的公开计划与单跑一致，共享编码的倍率列表只传给工作进程。
        single = argparse.Namespace(**vars(args))
        single.ratio, single.ratios = ratio, None
        settings = {**diagnostic_settings(single), "benchmark": benchmark.name,
                    "max_new_tokens": args.max_new_tokens}
        if not plans:
            planned_items, shared_settings = benchmark.plan_items(single, settings)
        settings.update(shared_settings)
        conditions = benchmark.conditions(single, settings)
        directory = benchmark.run_directory(args.output_root, single, settings)
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(directory)
        plans[directory] = {
            **settings,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(single).items()},
            "conditions": conditions,
        }

    first = next(iter(plans.values()))
    items = {item.question_id: item for item in planned_items}
    ids = list(items)
    devices = resolve_devices()[:2]
    shards = shard_questions(ids, max(1, len(devices)))
    devices = devices[:len(shards)]
    for directory, plan in plans.items():
        plan.update({
            "data_dir": str(args.benchmark_data.resolve()), "question_ids": ids,
            "cohorts": {qid: item.cohort for qid, item in items.items()},
            "workers": len(shards), "devices": devices, "autocast": False,
        })
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / "plan.json", plan)
        print(f"{benchmark.name} | {len(ids)} 题 × {len(plan['conditions'])} 个条件 | "
              f"{len(shards)} 个进程\n数据 {args.benchmark_data} | 输出 {directory}", flush=True)

    directories = list(plans)
    job = {**first, "ratios": args.ratios}
    if len(shards) > 1:
        result = _run_parallel(directories[0], devices, shards, items, job)
    else:
        result = _run_shard({**job, "items": list(items.values())})
    for index, (directory, plan) in enumerate(plans.items()):
        _write_results(directory, plan, result, index, started)
    return directories if args.ratios is not None else directories[0]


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
    parser.add_argument("--ratios", nargs="+", type=float, help="共享 SDCC 编码的多个固定保留比例")
    parser.add_argument("--max-batch-size", type=int, default=16, help="解码批大小上限，1 表示逐条")
    parser.add_argument("--max-batch-tokens", type=int, help="每批输入预算，默认按总显存选择")
    benchmark.add_arguments(parser)
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1 or args.chunk_size < 1:
        parser.error("--max-new-tokens and --chunk-size must be positive")
    if args.max_batch_size < 1 or (args.max_batch_tokens is not None and args.max_batch_tokens < 1):
        parser.error("--max-batch-size and --max-batch-tokens must be positive")
    if args.ratios is not None:
        if args.ratio is not None:
            parser.error("--ratios and --ratio are mutually exclusive")
        if args.method != "sdcc" or not all(0 < r <= 1 for r in args.ratios):
            parser.error("--ratios requires SDCC and retention fractions in (0, 1]")
        if len({f"{r:g}" for r in args.ratios}) != len(args.ratios):
            parser.error("--ratios must be distinct and produce distinct output directories")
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
