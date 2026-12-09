"""在 LongMemEval 上交叉拟合 soft token 几何和注意力偏置。"""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha1
import json
from math import prod
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.io import write_json
from benchmarks.longmemeval.data import format_history, format_question, load_longmemeval

from .. import checkpoint_name, model_name
from ..backends import load_backend
from ..build_subset import DEFAULT_SUBSET, assemble_sessions
from ..probe import _lm
from . import EXPERIMENT_ARTIFACT_ROOT
from .probe import (
    SOFT_REGIONS,
    SPACES,
    SpaceAccumulator,
    analyze_single_step,
    assign_disjoint_session_spans,
    choose_gram_device,
    extract_oos_basis,
    mean_cosine,
    prepare_session_aligned_text_control,
    vocab_baseline,
)


def split_folds(question_ids, distractor_hashes):
    folds = [question_ids[::2], question_ids[1::2]]
    digests = [
        {digest for qid in fold for digest in distractor_hashes[qid]}
        for fold in folds
    ]
    return folds, digests[0] & digests[1]


def _session_hash(session):
    dialogue = [(turn.role, turn.content) for turn in session.turns]
    return sha1(json.dumps(dialogue, ensure_ascii=False).encode()).hexdigest()


def _assign_gram_devices(primary, requested, measurements, region_bytes):
    needed = region_bytes * sum(1 if distractors == 0 else 2 for distractors, _ in measurements)
    single = choose_gram_device(primary, requested, needed)
    if (
        requested != "auto" or primary.type != "cuda"
        or single.type == "cuda" or torch.cuda.device_count() < 2
    ):
        return dict.fromkeys(measurements, single)
    budgets = {}
    for index in range(torch.cuda.device_count()):
        free, _ = torch.cuda.mem_get_info(index)
        reserve = (14 if index == primary.index else 4) * (1 << 30)
        budgets[index] = max(0, free - reserve)
    order = [i for i in range(torch.cuda.device_count()) if i != primary.index] + [primary.index]
    assigned = {}
    for key in sorted(measurements, key=lambda item: item[0] == 0):
        need = region_bytes * (1 if key[0] == 0 else 2)
        target = next((index for index in order if budgets[index] >= need), None)
        if target is not None:
            budgets[target] -= need
            assigned[key] = torch.device("cuda", target)
        else:
            assigned[key] = torch.device("cpu")
    return assigned


def _new_accumulators(layers, shapes, gram_device, level, positions, work_device="cpu",
                      gram_spaces=SPACES):
    return {
        region: {
            space: SpaceAccumulator(
                layers, shape, device=work_device, positions=positions,
                gram=space in gram_spaces,
                gram_device=work_device if space in ("k_pre_rope", "v") else gram_device,
            )
            for space, shape in zip(SPACES, shapes, strict=True)
        }
        for region in SOFT_REGIONS if level != 0 or region == "evidence_soft"
    }


def _cpu_totals(totals):
    for spaces in totals.values():
        for acc in spaces.values():
            acc.to_cpu()


def _mean_comparison(a, b, layer):
    left, right = a.mean(layer), b.mean(layer)
    return mean_cosine(left, right) if left is not None and right is not None else None


def _merge_geometry(totals, conditions, layers, vocab, fold_bases, eigen_device=None):
    stability = {}
    first, second = totals
    for key, groups in first.items():
        for region, spaces in groups.items():
            for space, acc in spaces.items():
                other = second[key][region][space] if second else None
                if key == ("all", "full"):
                    fold_means = [
                        [entry[0] if entry is not None else None for entry in basis[region][space]]
                        if basis is not None else [None] * layers
                        for basis in fold_bases
                    ]
                    scores = [mean_cosine(a, b) for a, b in zip(*fold_means, strict=True)]
                else:
                    scores = [_mean_comparison(acc, other, layer) for layer in range(layers)] if other else [None] * layers
                stability[key, region, space] = scores
                if other is not None:
                    acc.merge_(other)
    second.clear()

    geometry = {
        name: {space: [] for space in SPACES} for name in conditions.values()
    }
    dall = first["all", "full"]["evidence_soft"]
    d0 = first.get((0, "full"))
    condition_order = sorted(conditions, key=lambda key: key[1] != "text")
    for space in SPACES:
        for layer in range(layers):
            centered_text = {}
            for distractors, variant in condition_order:
                key = distractors, variant
                current = first[key]
                controls = first.get((distractors, "text"), {})
                rows = {}
                for region in SOFT_REGIONS:
                    if region not in current:
                        rows[region] = None
                        continue
                    acc = current[region][space]
                    control = controls.get(region, {}).get(space) if variant == "full" else None
                    if control is not None and control.mean(layer) is not None:
                        reference = (control.mean(layer), centered_text[distractors, region])
                    else:
                        reference = None
                    centered = acc.centered_spectrum(
                        layer, 16, eigen_device=eigen_device,
                    ) if acc.mean(layer) is not None else None
                    if variant == "text" and centered is not None:
                        centered_text[distractors, region] = centered[1]
                    row = acc.summary(
                        layer, reference=reference, centered=centered,
                        vocab=vocab if space == "hidden" and layer == 0 else None,
                        eigen_device=eigen_device,
                    )
                    if row is not None:
                        row["fold_mean_cosine"] = stability[key, region, space][layer]
                        row["d0_vs_dall_mean_cosine"] = (
                            _mean_comparison(d0[region][space], dall[space], layer)
                            if d0 is not None and region == "evidence_soft" and key in (
                                (0, "full"), ("all", "full"),
                            ) else None
                        )
                        if space == "hidden":
                            row.update(zip(
                                ("cos_to_l0", "rel_layer_delta", "residual_norm"),
                                (acc.residual_sums[layer] / acc.count[layer]).tolist(), strict=True,
                            ))
                    rows[region] = row
                evidence = current["evidence_soft"][space]
                distractor = current.get("distractor_soft", {}).get(space)
                cosine = _mean_comparison(evidence, distractor, layer) if distractor else None
                geometry[conditions[key]][space].append({
                    "layer": layer, "regions": rows, "ev_di_mean_cosine": cosine,
                })
    return geometry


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
        {sample.id: sample for sample in load_longmemeval(split, args.benchmark_data)}
        for split in ("longmemeval_oracle", "longmemeval_s_cleaned")
    )
    levels = [level if level == "all" else int(level) for level in args.levels]
    conditions = {
        (distractors, variant): f"{args.source}_d{distractors}_{variant}"
        for distractors in levels for variant in (("full",) if distractors == 0 else ("full", "text"))
    }
    settings_by_condition = {
        name: {**settings, "distractors": distractors, "variant": variant}
        for (distractors, variant), name in conditions.items()
    }
    run_levels = list(dict.fromkeys(["all", *levels]))
    core_by_id = {qid: set(subset["questions"][qid]["core"]) for qid in ids}
    hashes_by_id = {}

    def assemble(qid, distractors):
        return assemble_sessions(
            oracle[qid], full[qid], subset["questions"][qid], distractors, source=args.source,
        )

    for qid in ids:
        item, order = assemble(qid, "all")
        hashes_by_id[qid] = {
            idx: _session_hash(session) for idx, session in zip(order, item.sessions, strict=True)
        }
    folds, overlap = split_folds(ids, {
        qid: {digest for idx, digest in hashes_by_id[qid].items() if idx not in core_by_id[qid]}
        for qid in ids
    })

    directory = args.output_root / "longmemeval" / args.method / checkpoint / f"{compression}_{args.source}"
    directory.mkdir(parents=True, exist_ok=False)
    plan = {
        **settings,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "data_dir": str(args.benchmark_data.resolve()),
        "question_ids": ids, "conditions": settings_by_condition,
        "folds": folds, "overlap_hashes": sorted(overlap),
        "session_hash_input": "role_content_pairs",
        "autocast": False,
    }
    write_json(directory / "plan.json", plan)
    for name, condition in settings_by_condition.items():
        path = directory / name
        path.mkdir()
        write_json(path / "condition.json", condition)

    print(f"LongMemEval {args.source} | {model} | {args.method}/{checkpoint}/{compression} | {len(ids)} 题",
          flush=True)
    print(f"清单 {args.manifest} | 数据 {args.benchmark_data} | 输出 {directory}", flush=True)
    print(f"Fold 0 / 1 {len(folds[0])} / {len(folds[1])} 题 | 跨折会话 {len(overlap)}", flush=True)
    backend = load_backend(args.method, args.model_path, args.checkpoint)
    decoder = backend.decoder
    lm = _lm(decoder)
    embed = decoder.get_input_embeddings()
    config = lm.config
    layers = len(lm.model.layers)
    kv_shape = (config.num_key_value_heads, lm.model.layers[0].self_attn.head_dim)
    shapes = ((config.hidden_size,),) * 2 + (kv_shape,) * 2
    icae = args.method == "icae"
    region_bytes = layers * 8 * sum(prod(shape) * shape[-1] for shape in shapes[:2])
    measurements = list(dict.fromkeys([("all", "full"), *conditions]))
    gram_devices = _assign_gram_devices(embed.weight.device, args.gram_device, measurements, region_bytes)
    unique_devices = set(gram_devices.values())
    gram_label = (
        str(next(iter(unique_devices))) if len(unique_devices) == 1
        else ", ".join(f"{conditions.get(key, key)}={device}" for key, device in gram_devices.items())
    )
    plan.update(dtype=str(embed.weight.dtype).removeprefix("torch."),
                prefix_attention=config._attn_implementation, gram_device=gram_label)
    print(f"FP64 累计 {gram_label} | 每块 {args.chunk_size} token", flush=True)

    unique_inputs = {}
    unique_acc = SpaceAccumulator(1, shapes[0], device=embed.weight.device, positions=True) if icae else None
    cached = {}
    totals = []
    basis_counts = []
    fold_bases = []

    def scan(qid, fold, fold_totals, oos, basis, streams, replay=False):
        core = core_by_id[qid]
        excluded = {idx for idx, digest in hashes_by_id[qid].items() if digest in overlap}
        blocks = {}
        for distractors in run_levels:
            if replay and (distractors, "full") not in conditions:
                continue
            item, order = assemble(qid, distractors)
            texts = {
                idx: format_history(replace(item, sessions=(session,)))
                for idx, session in zip(order, item.sessions, strict=True)
            }
            if replay:
                history = cached[qid].pop(distractors)
            else:
                history = backend.encode(texts, order, core, blocks, args.ratio)
                if fold == 0 and (distractors, "full") in conditions:
                    history = replace(history, slots=history.slots.to("cpu", torch.bfloat16),
                                      distractor_ids=[])
                    cached[qid][distractors] = history
            history = replace(history, slots=history.slots.to(embed.weight))
            prefix, suffix, regions = backend.prepare(history, format_question(item), 0)
            spans = assign_disjoint_session_spans(history, order, core, regions)
            if unique_acc is not None and not replay and distractors == "all":
                offset = regions["sink_or_system"][0][1]
                for idx, span in spans.items():
                    digest = sha1(texts[idx].encode()).hexdigest()
                    if digest in unique_inputs:
                        continue
                    vectors = history.slots.index_select(0, span.positions.to(prefix.device) - offset)
                    unique_inputs[digest] = len(vectors)
                    unique_acc.update(0, vectors)
                    unique_acc.update_session(0, vectors, span.pos_idx)
            for variant in ("full", "text"):
                key = distractors, variant
                if key not in measurements:
                    continue
                name = conditions.get(key)
                collect = name is not None and (fold == 1 or replay)
                control_prefix = prefix
                if variant == "text":
                    control_prefix, _, _ = prepare_session_aligned_text_control(
                        history, texts, order, core, backend.tokenizer, backend.special_ids,
                        embed, prefix[:regions["sink_or_system"][0][1]], suffix, spans,
                    )
                with backend.read_mode():
                    rows = analyze_single_step(
                        decoder, control_prefix, suffix, regions, spans,
                        accumulator=fold_totals[key] if fold_totals is not None else None,
                        oos_accumulator=oos if key == ("all", "full") else None,
                        excluded_sessions=excluded, oos_basis=basis,
                        chunk_size=args.chunk_size, collect=collect,
                    )
                if collect:
                    row = {
                        "question_id": qid, "fold": fold, "session_order": order,
                        "session_token_counts": {idx: len(span.positions) for idx, span in spans.items()},
                        "oos_excluded_sessions": [idx for idx in order if idx in excluded],
                        "context": history.metadata,
                        "regions": {region: intervals or None for region, intervals in regions.items()},
                        "layers": rows,
                    }
                    streams[name].write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if replay:
            del cached[qid]

    with torch.autocast("cuda", enabled=False), ExitStack() as stack:
        streams = {
            name: stack.enter_context((directory / name / "records.jsonl").open("w", encoding="utf-8"))
            for name in conditions.values()
        }
        basis = None
        for fold, qids in enumerate(folds):
            print(f"Pass 1{'A' if fold == 0 else 'B'} | Fold {fold} | {len(qids)} 题", flush=True)
            if not qids:
                totals.append({})
                basis_counts.append(dict.fromkeys(SOFT_REGIONS, 0))
                fold_bases.append(None)
                basis = None
                continue
            fold_totals = {
                key: _new_accumulators(
                    layers, shapes, gram_devices[key], key[0], icae, work_device=embed.weight.device,
                )
                for key in measurements
            }
            oos = _new_accumulators(
                layers, shapes, "cpu", "all", False,
                work_device=embed.weight.device, gram_spaces=("k_pre_rope", "v"),
            ) if overlap else None
            for n, qid in enumerate(qids, 1):
                if fold == 0:
                    cached[qid] = {}
                scan(qid, fold, fold_totals, oos, basis, streams)
                print(f"[{n}/{len(qids)}] {qid} | {perf_counter() - started:.1f}s", flush=True)
            for collection in fold_totals.values():
                _cpu_totals(collection)
            totals.append(fold_totals)
            source = oos if oos is not None else fold_totals["all", "full"]
            _cpu_totals(source)
            basis_counts.append({
                region: int(source[region]["hidden"].count[0]) for region in SOFT_REGIONS
            })
            basis = extract_oos_basis(source)
            fold_bases.append(basis)
            del source, oos
            if embed.weight.device.type == "cuda":
                for index in range(torch.cuda.device_count()):
                    with torch.cuda.device(index):
                        torch.cuda.empty_cache()
        print(f"Pass 2A | Fold 0 | {len(folds[0])} 题 | 复用 CPU BF16 缓存", flush=True)
        for n, qid in enumerate(folds[0], 1):
            scan(qid, 0, None, None, basis, streams, replay=True)
            print(f"[{n}/{len(folds[0])}] {qid} | {perf_counter() - started:.1f}s", flush=True)

    print("汇总全层 FP64 几何与词表基线", flush=True)
    if embed.weight.device.type == "cuda":
        torch.cuda.empty_cache()
    baseline, vocab = vocab_baseline(embed.weight, backend.vocab_size)
    geometry = _merge_geometry(totals, conditions, layers, vocab, fold_bases, eigen_device=embed.weight.device)
    unique = None
    if unique_acc is not None:
        unique = {
            "sessions": len(unique_inputs), "tokens": sum(unique_inputs.values()),
            "hidden": unique_acc.summary(0, vocab=vocab, eigen_device=embed.weight.device),
        }
    write_json(directory / "geometry.json", {
        "conditions": geometry, "vocab_baseline": baseline, "icae_l0_unique_sessions": unique,
    })
    plan["oos_basis_counts"] = basis_counts
    write_json(directory / "plan.json", plan)
    elapsed = perf_counter() - started
    records = len(ids) * len(conditions)
    write_json(directory / "done.json", {
        "questions": len(ids), "conditions": len(conditions), "records": records,
        "elapsed_seconds": elapsed,
    })
    print(f"完成 | {records} 条 | {elapsed:.1f}s | {directory}", flush=True)
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--method", required=True, choices=["icae", "sdcc"])
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--ratio", type=float, help="SDCC 固定保留比例，省略时动态预测")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SUBSET)
    parser.add_argument("--benchmark-data", type=Path, default=Path("data/benchmarks/longmemeval"))
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    parser.add_argument("--levels", nargs="+", choices=["0", "8", "all"], default=["0", "all"])
    parser.add_argument("--source", choices=["s", "oracle"], default="s")
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--gram-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--max-questions", type=int, help="仅运行清单中的前 N 题")
    args = parser.parse_args(argv)
    if args.ratio is not None and (args.method != "sdcc" or not 0 < args.ratio <= 1):
        parser.error("--ratio requires SDCC and a retention fraction in (0, 1]")
    if args.max_questions is not None and args.max_questions < 1:
        parser.error("--max-questions must be positive")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if len(set(args.levels)) != len(args.levels):
        parser.error("--levels must be distinct")
    run(args)


if __name__ == "__main__":
    main()
