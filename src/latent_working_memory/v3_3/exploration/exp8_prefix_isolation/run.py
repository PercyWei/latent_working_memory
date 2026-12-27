"""在 LongMemEval 全干扰历史上比较 SDCC 的五种前缀预填条件。"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.io import run_lock, write_json, write_jsonl

from .. import add_longmemeval_pool_args, checkpoint_name, model_name, pool_path
from ..backends import load_backend
from ..exp1p_behavior_eval.benchmarks import get_benchmark
from ..exp3_soft_token_geometry.probe import assign_disjoint_session_spans
from ..exp4_causal_intervention.run import _open_conditions
from ..results import generation_metrics
from ..runtime import backend_info, save_state
from . import CONDITIONS, EXPERIMENT_ARTIFACT_ROOT
from .prefill import prefill_condition
from .probe import VGeometryAccumulator, probe_and_decode


class _Condition:
    """先追加记录，再原子提交几何统计及题号。续跑只保留已提交的行。"""

    def __init__(self, path, predictions, cohorts):
        self.path = path
        self.predictions = predictions
        self.geometry = {name: VGeometryAccumulator() for name in ("answerable", "guard")}
        checkpoint = path / "v_geometry.pt"
        ids = []
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            ids = state["question_ids"]
            for name, acc in self.geometry.items():
                acc.load_state_dict(state["cohorts"][name])
                if acc.question_ids != {qid for qid in ids if cohorts[qid] == name}:
                    raise ValueError(f"{checkpoint}: inconsistent {name} question IDs")
        if list(predictions)[:len(ids)] != ids or len(predictions) > len(ids) + 1:
            raise ValueError(f"{checkpoint}: question IDs disagree with records.jsonl")
        # _open_conditions 已去掉末尾残行，完整写入但尚未提交的也至多一行。
        if len(predictions) > len(ids):
            predictions.popitem()
            with (path / "records.jsonl").open("r+b") as stream:
                for _ in ids:
                    stream.readline()
                stream.truncate()

    def record(self, row):
        qid = row["question_id"]
        with (self.path / "records.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.predictions[qid] = row["hypothesis"]
        self.geometry[row["cohort"]].question_ids.add(qid)
        save_state(self.path / "v_geometry.pt", {
            "question_ids": list(self.predictions),
            "cohorts": {name: acc.state_dict() for name, acc in self.geometry.items()},
        })


def _run_history(args, backend, item, sample, history, pending):
    prefix, suffix, regions = backend.prepare(history, sample.question_prompt, args.max_new_tokens)
    spans = assign_disjoint_session_spans(history, sample.order, sample.core, regions)
    del history
    counts = {name: sum(b - a for a, b in ranges) for name, ranges in regions.items()}
    with backend.read_mode():
        for name, output in pending.items():
            prefill_cache = prefill_condition(
                backend.decoder, prefix, regions, spans, name, args.chunk_size,
                args.sdpa_chunk_size, args.seed, item.question_id,
            )
            result = probe_and_decode(
                backend.decoder, prefix, suffix, regions, backend.eos_id, args.max_new_tokens,
                backend.vocab_size, args.chunk_size, prefill_cache, output.geometry[item.cohort],
            )
            del prefill_cache
            answer = backend.tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
            output.record({
                "question_id": item.question_id, "cohort": item.cohort,
                "hypothesis": answer, "reference": item.reference, "session_order": sample.order,
                "regions": regions, "region_tokens": counts, "reader_tokens": len(prefix) + len(suffix),
                **generation_metrics(result.token_ids, result.stop_reason, answer, item.reference),
                "token_ids": result.token_ids, "delta_eos": result.delta_eos, "layers": result.layers,
            })


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def run(args):
    started = perf_counter()
    benchmark = get_benchmark("longmemeval")
    settings = {
        "benchmark": benchmark.name, "method": args.method, "model": model_name(args.model_path),
        "checkpoint": checkpoint_name(args.method, args.checkpoint), "pool": args.pool,
        "source": args.source, "position": args.position, "distractors": "all",
        "seed": args.seed, "sdpa_chunk_size": args.sdpa_chunk_size,
        "chunk_size": args.chunk_size, "max_new_tokens": args.max_new_tokens,
    }
    items, pool = benchmark.plan_items(args, settings)
    cohorts = {item.question_id: item.cohort for item in items}
    root = args.output_root / benchmark.name / args.pool / args.method / settings["checkpoint"]
    print(f"LongMemEval {args.source} | {args.pool} | {len(items)} 题 × {len(args.ratios)} 倍率"
          f" × {len(args.conditions)} 条件 | 数据 {args.benchmark_data} | 输出 {root}", flush=True)
    directories, outputs = {}, {}
    with ExitStack() as locks:
        for ratio in args.ratios:
            compression = f"ratio{ratio:g}"
            directory = root / f"{compression}_{args.source}"
            directory.mkdir(parents=True, exist_ok=True)
            locks.enter_context(run_lock(directory))
            base = {**settings, **pool, "ratio": ratio, "compression": compression}
            plan = {
                **base, "autocast": False, "question_ids": list(cohorts), "cohorts": cohorts,
                "model_path": str(args.model_path.expanduser().resolve()),
                "checkpoint_path": str(args.checkpoint.expanduser().resolve()),
                "alignment": str(args.alignment.expanduser().resolve()),
                "pool_path": str(pool_path(args.pools_dir, args.pool).resolve()),
                "data_dir": str(args.benchmark_data.resolve()),
                "conditions": {name: {**base, "condition": name} for name in args.conditions},
            }
            predictions = _open_conditions(directory, plan, args.resume)
            directories[ratio] = directory
            outputs[ratio] = {
                name: _Condition(directory / name, rows, cohorts) for name, rows in predictions.items()
            }

        backend = None
        for index, item in enumerate(items, 1):
            qid = item.question_id
            pending = {
                ratio: {name: out for name, out in group.items() if qid not in out.predictions}
                for ratio, group in outputs.items()
            }
            ratios = [ratio for ratio, group in pending.items() if group]
            if not ratios:
                continue
            if backend is None:
                load = benchmark.build_loader({"args": vars(args), "items": items})
                backend = load_backend(args.method, args.model_path, args.checkpoint)
                device = backend.decoder.get_input_embeddings().weight.device
            sample = load(item, "all")
            histories = backend.encode_ratios(sample.texts, sample.order, sample.core, ratios)
            for ratio in ratios:
                _run_history(args, backend, item, sample, histories.pop(0), pending[ratio])
                peak = torch.cuda.max_memory_allocated(device) / (1 << 30) if device.type == "cuda" else 0
                print(f"[{index}/{len(items)}] ratio={ratio:g} qid={qid} | "
                      f"elapsed={perf_counter() - started:.1f}s | peak_mem={peak:.2f}GiB", flush=True)

        for ratio, directory in directories.items():
            for output in outputs[ratio].values():
                write_jsonl(output.path / "predictions.jsonl", (
                    {"question_id": qid, "hypothesis": output.predictions[qid]} for qid in cohorts
                ))
            count = len(items) * len(args.conditions)
            if not (directory / "done.json").exists():
                write_json(directory / "done.json", {
                    "questions": len(items), "conditions": len(args.conditions), "records": count,
                    "elapsed_seconds": perf_counter() - started,
                    **(backend_info(backend) if backend is not None else {}),
                })
            print(f"完成 | {count} 条 | {perf_counter() - started:.1f}s | {directory}", flush=True)
    return list(directories.values())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--method", choices=("sdcc",), default="sdcc")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ratios", type=float, nargs="+", required=True)
    parser.add_argument("--source", choices=("s", "oracle"), default="s")
    add_longmemeval_pool_args(parser)
    parser.set_defaults(pool="common-a120-g30", position="chronological")
    parser.add_argument("--benchmark-data", type=Path, default=Path("data/benchmarks/longmemeval"))
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--max-guards", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--sdpa-chunk-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not all(0 < r <= 1 for r in args.ratios) or len({f"{r:g}" for r in args.ratios}) != len(args.ratios):
        parser.error("--ratios must give distinct output directories and be in (0, 1]")
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("--conditions must be distinct")
    if min(args.chunk_size, args.sdpa_chunk_size, args.max_new_tokens) < 1:
        parser.error("chunk sizes and generation budget must be positive")
    return args


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
