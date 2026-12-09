"""逐题测量 LongMemEval 问题末位的注意力输出几何。"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.io import write_json
from benchmarks.longmemeval.data import format_history, format_question, load_longmemeval

from .. import checkpoint_name, model_name
from ..backends import load_backend
from ..build_subset import DEFAULT_SUBSET, assemble_sessions
from ..probe import _region_map
from . import EXPERIMENT_ARTIFACT_ROOT
from .probe import analyze_single_step, prefill_with_residual_norms


@torch.inference_mode()
def run(args):
    started = perf_counter()
    checkpoint = checkpoint_name(args.method, args.checkpoint)
    model = model_name(args.model_path)
    compression = "cr4" if args.method == "icae" else "dynamic"
    if args.ratio is not None:
        compression = f"ratio{args.ratio:g}"
    settings = {
        "benchmark": "longmemeval", "method": args.method, "checkpoint": checkpoint,
        "model": model, "compression": compression, "ratio": args.ratio, "source": args.source,
    }
    subset = json.loads(args.manifest.read_text(encoding="utf-8"))
    pools = subset["answerable"]
    if checkpoint not in pools:
        raise ValueError(
            f"{args.manifest}: no answerable pool for checkpoint {checkpoint!r}. "
            f"Available checkpoints: {sorted(pools)}"
        )
    ids = pools[checkpoint][:args.max_questions]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"{args.manifest}: expected a nonempty set of unique question IDs")
    oracle, full = (
        {s.id: s for s in load_longmemeval(split, args.benchmark_data)}
        for split in ("longmemeval_oracle", "longmemeval_s_cleaned")
    )
    conditions = {
        (distractors, variant): f"{args.source}_d{distractors}_{variant}"
        for distractors in (level if level == "all" else int(level) for level in args.levels)
        for variant in (("full",) if distractors == 0 else ("full", "text"))
    }
    metadata = {
        name: {**settings, "distractors": distractors, "variant": variant}
        for (distractors, variant), name in conditions.items()
    }
    directory = args.output_root / "longmemeval" / args.method / checkpoint / f"{compression}_{args.source}"
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "plan.json", {
        **settings,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "data_dir": str(args.benchmark_data.resolve()),
        "question_ids": ids,
        "conditions": metadata,
        "dtype": "bfloat16",
        "prefix_attention": "flash_attention_2",
        "autocast": False,
    })
    for name, condition in metadata.items():
        path = directory / name
        path.mkdir()
        write_json(path / "condition.json", condition)

    print(f"LongMemEval {args.source} | {args.method}/{checkpoint}/{compression} | {len(ids)} 题",
          flush=True)
    print(f"清单 {args.manifest} | 数据 {args.benchmark_data} | 输出 {directory}", flush=True)
    backend = load_backend(args.method, args.model_path, args.checkpoint)
    levels = [0, *dict.fromkeys(distractors for distractors, _ in conditions if distractors != 0)]
    with torch.autocast("cuda", enabled=False):
        for n, qid in enumerate(ids, 1):
            entry = subset["questions"][qid]
            blocks = {}
            baseline = None
            for distractors in levels:
                item, order = assemble_sessions(oracle[qid], full[qid], entry, distractors, source=args.source)
                texts = {
                    idx: format_history(replace(item, sessions=(session,)))
                    for idx, session in zip(order, item.sessions, strict=True)
                }
                history = backend.encode(texts, order, set(entry["core"]), blocks, args.ratio)
                for variant in ("full",) if distractors == 0 else ("full", "text"):
                    text_control = variant == "text"
                    prefix, suffix, regions = backend.prepare(
                        history, format_question(item), 0, control=text_control,
                    )
                    region_ids = _region_map(regions, len(prefix), len(suffix))
                    with backend.read_mode():
                        cache, residuals = prefill_with_residual_norms(
                            backend.decoder, prefix, region_ids[:len(prefix)],
                        )
                        result = analyze_single_step(
                            backend.decoder, prefix, suffix, regions, text_control=text_control,
                            baseline_q_hidden=baseline, prefix_cache=cache,
                            prefix_residual_stats=residuals,
                        )
                    del cache, prefix, suffix
                    if distractors == 0:
                        baseline = result["q_hidden_states"]
                        for row in result["layers"]:
                            row.update(q_drift_cosine_mean=1.0, q_drift_cosine_last=1.0,
                                       q_norm_ratio_vs_d0=1.0)
                    name = conditions.get((distractors, variant))
                    if name is not None:
                        row = {
                            "question_id": qid, "session_order": order, "context": history.metadata,
                            "regions": regions, "layers": result["layers"],
                        }
                        with (directory / name / "records.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                del history
            print(f"[{n}/{len(ids)}] {qid} | {perf_counter() - started:.1f}s", flush=True)
    elapsed = perf_counter() - started
    write_json(directory / "done.json", {
        "questions": len(ids), "conditions": len(conditions), "elapsed_seconds": elapsed,
    })
    print(f"完成 | {len(ids) * len(conditions)} 条 | {elapsed:.1f}s | {directory}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--method", required=True, choices=["icae", "sdcc"])
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--ratio", type=float, help="SDCC 固定保留比例，省略时动态预测")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SUBSET)
    parser.add_argument("--benchmark-data", type=Path, default=Path("data/benchmarks/longmemeval"))
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    parser.add_argument("--levels", nargs="+", choices=["0", "2", "4", "8", "16", "32", "all"],
                        default=["0", "8", "all"])
    parser.add_argument("--source", choices=["s", "oracle"], default="s")
    parser.add_argument("--max-questions", type=int, help="仅运行清单中的前 N 题")
    args = parser.parse_args(argv)
    if args.ratio is not None and (args.method != "sdcc" or not 0 < args.ratio <= 1):
        parser.error("--ratio requires SDCC and a retention fraction in (0, 1]")
    if args.max_questions is not None and args.max_questions < 1:
        parser.error("--max-questions must be positive")
    if len(set(args.levels)) != len(args.levels):
        parser.error("--levels must be distinct")
    run(args)


if __name__ == "__main__":
    main()
