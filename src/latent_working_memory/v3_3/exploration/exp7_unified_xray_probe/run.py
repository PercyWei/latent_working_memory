"""逐题采集 LongMemEval 统一诊断指标，并用对侧折的干扰 K/V 均值离线回填。"""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.io import write_json, write_jsonl
from benchmarks.longmemeval.data import format_history, format_question, load_longmemeval

from .. import DiagnosticParser, diagnostic_settings, diagnostic_variants, load_question_pool, pool_path
from ..backends import load_backend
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


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def run(args):
    started = perf_counter()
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
    oracle, full = (
        {sample.id: sample for sample in load_longmemeval(split, args.benchmark_data)}
        for split in ("longmemeval_oracle", "longmemeval_s_cleaned")
    )

    def assemble(qid, distractors):
        return assemble_sessions(
            oracle[qid], full[qid], alignment["questions"][qid], distractors, source=args.source,
        )

    # 交集包含核心会话，避免一个折的干扰与另一个折的证据同源。
    hashes = {}
    for qid in question_ids:
        item, order = assemble(qid, "all")
        hashes[qid] = {
            idx: _session_hash(session) for idx, session in zip(order, item.sessions, strict=True)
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
          f"可答题 {len(answerable_ids)} | 护栏题 {len(guard_ids)}", flush=True)
    print(f"对齐文件 {args.alignment} | 题池 {pool} | 数据 {args.benchmark_data} | 输出 {directory}",
          flush=True)
    print(f"Fold 0 / 1 {len(folds[0])} / {len(folds[1])} 题 | 跨折会话 {len(overlap)} | "
          f"每块 {args.chunk_size} token", flush=True)
    backend = load_backend(args.method, args.model_path, args.checkpoint,
                           settings.get("lclm_mode", "compressed"))
    decoder = backend.decoder
    embed = decoder.get_input_embeddings()
    write_json(directory / "plan.json", {
        **settings,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "data_dir": str(args.benchmark_data.resolve()),
        "question_ids": question_ids, "cohorts": cohorts, "conditions": metadata,
        "folds": folds, "overlap_hashes": sorted(overlap), "session_hash_input": "role_content_pairs",
        "dtype": str(embed.weight.dtype).removeprefix("torch."),
        "prefix_attention": _lm(decoder).config._attn_implementation,
        "autocast": False,
    })
    for name, condition in metadata.items():
        path = directory / name
        path.mkdir()
        write_json(path / "condition.json", condition)

    # D=0 始终先行，每题的基准隐态只保留到该题结束。
    run_levels = [0, *(d for d in levels if d != 0)]
    geometry = {name: {} for name in metadata}
    records = {name: [] for name in metadata}
    oos = {name: [OOSAccumulator(), OOSAccumulator()]
           for (d, _), name in conditions.items() if d == "all"}

    def scan(qid):
        fold, cohort = fold_by_id[qid], cohorts[qid]
        core = set(alignment["questions"][qid]["core"])
        blocks = {}
        baseline = None
        for d in run_levels:
            item, order = assemble(qid, d)
            texts = {
                idx: format_history(replace(item, sessions=(session,)))
                for idx, session in zip(order, item.sessions, strict=True)
            }
            history = backend.encode(texts, order, core, blocks, args.ratio)
            history = replace(history, slots=history.slots.to(embed.weight))
            prefix, suffix, regions = backend.prepare(history, format_question(item), 0)
            spans = assign_disjoint_session_spans(history, order, core, regions)
            kind, period, phase = distractor_phase_indices(history, spans, regions)
            excluded = [idx for idx in order if d == "all" and idx not in core
                        and hashes[qid][idx] in overlap]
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
                        vocab_size=backend.vocab_size if args.method == "lclm" else None,
                    )
                with backend.read_mode():
                    result = analyze_single_step(
                        decoder, prefix, suffix, regions, spans, baseline_q_hidden=baseline,
                        accumulator=geometry[name][cohort] if name is not None else None,
                        oos_accumulator=oos[name][fold] if d == "all" else None,
                        excluded_sessions=excluded, chunk_size=args.chunk_size, phase_by_pos=phase,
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
        print(f"[{n}/{len(question_ids)}] {qid} | {perf_counter() - started:.1f}s", flush=True)

    for name, entries in records.items():
        if name in oos:
            print(f"离线回填 {name} | {len(entries)} 题", flush=True)
            means = [acc.means() for acc in oos[name]]
            for row, cache in entries:
                backfill_oos(decoder, row, cache, means[1 - row["fold"]], chunk_size=args.chunk_size)
        write_jsonl(directory / name / "records.jsonl", (row for row, _ in entries))
        entries.clear()

    print("汇总词表基线与分题群几何", flush=True)
    baseline, vocab = vocab_baseline(embed.weight, backend.vocab_size)
    text_by_name = {
        conditions[(d, "full")]: conditions[(d, "text")]
        for d, variant in conditions
        if variant == "full" and (d, "text") in conditions
    }
    write_json(directory / "geometry.json", {
        "vocab_baseline": baseline,
        "conditions": {
            name: {
                cohort: acc.summary(
                    vocab, text_reference=geometry[ref][cohort] if (ref := text_by_name.get(name)) else None,
                )
                for cohort, acc in groups.items()
            }
            for name, groups in geometry.items()
        },
    })
    elapsed = perf_counter() - started
    count = len(question_ids) * len(conditions)
    write_json(directory / "done.json", {
        "questions": len(question_ids), "conditions": len(conditions),
        "records": count, "elapsed_seconds": elapsed,
    })
    print(f"完成 | {count} 条 | {elapsed:.1f}s | {directory}", flush=True)
    return directory


def main(argv=None):
    parser = DiagnosticParser(__doc__)
    parser.add_argument("--benchmark-data", type=Path, default=Path("data/benchmarks/longmemeval"))
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    parser.add_argument("--levels", nargs="+", choices=["0", "8", "all"], default=["0", "all"])
    parser.add_argument("--source", choices=["s", "oracle"], default="s")
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--max-questions", type=int, help="仅取题池中的前 N 道可答题")
    parser.add_argument("--max-guards", type=int, help="取前 N 道护栏题，默认全部，0 表示不取")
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
